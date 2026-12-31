#!/usr/bin/env node
/**
 * dsh-session-trim — compact a DeepSeek Harness (DSH) v4 session log.
 *
 * Two-part trim:
 *   1. PREFIX: a synthetic turn 1 holding the system prompt and the latest
 *      compaction checkpoint that was on the surface at the chosen cut turn.
 *      This is the model's summary of older work. (Other pre-cut surface
 *      messages are older than the kept turns and are not carried.)
 *   2. SUFFIX: the raw events of the most recent --turns turns (turn/start,
 *      steps, assistant messages, tool calls/results, ...). Compaction
 *      checkpoints inside this window are dropped so the recent turns stay
 *      visible in full instead of being hidden by a summary.
 *
 * The original file is never modified unless --apply is given. With --apply
 * the original is copied to ~/.dsh/session-backups/<id>-<timestamp>/ first.
 *
 * Requires Node.js >= 24. Run --help for usage.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import readline from 'node:readline';
import crypto from 'node:crypto';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const VERSION = '2.0.2';
const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh');
const SESSIONS_ROOT = path.join(DSH_HOME, 'sessions');

/** Non-surface configuration events carried across from before the cut. */
const CONFIG_TYPES = [
  'permission/preset',
  'sandbox/mode',
  'approval/policy',
  'team/mode',
  'model/selection',
];

/** Non-surface events dropped from the kept suffix. */
const TAIL_DROP_TYPES = new Set([
  'compaction/start',
  'compaction/summary',
  'compaction/end',
  'compaction/prune',
  'session-log-deepseek/delivery-accepted',
  'session/title-llm-request',
  'session/title', // the latest title is carried in the prefix instead
  'session/end-seed',
]);

const ZSTD_MAGIC = 0xFD2FB528;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return `dsh-session-trim ${VERSION}

Compact a DeepSeek Harness v4 session log while keeping the most recent turns
as raw events. Default is a read-only dry run.

Usage:
  node trim_session.mjs [--session <id> | --session-dir <dir>] [options]

Selection:
  --session <id>       Session id (directory name, e.g. session-6945...)
  --session-dir <dir>  Session directory containing session.v4.jsonl.zstd
  (neither)            Pick the largest session log under %DSH_HOME%\\sessions

Trim amount:
  --turns N            Keep the most recent N turns as raw events (default 20;
                       the user-requested range is 15-30). Older history is
                       represented by the surface at the cut turn, including
                       the compaction checkpoint that was on the surface then.

Output / mutation:
  --out <file>         Write the trimmed log to <file>; leave the original
                       session untouched (validation still runs).
  --apply              Back up the original, then replace it in place.
                       DSH must be completely closed first.
  --force              With --apply: skip the running-DSH check (for tests on
                       copies only; never use on the live session).
  --no-dsh-validate    Skip validation with the installed DSH libraries.

Other:
  -h, --help           Show this help.

What is kept in the prefix (older history):
  * session header, permission/sandbox/approval config, team/mode, latest
    model/selection, latest title;
  * a synthetic turn 1 (turn/start, step/start, system/message, checkpoint,
    step/end, turn/end) carrying the system prompt and the latest compaction
    checkpoint on the cut surface. Older pre-cut messages not covered by that
    checkpoint are not carried (the original log is kept in the backup).

What is kept in the suffix (recent turns):
  * all raw events from the cut turn/start through the end of the snapshot,
    with compaction checkpoints / prune events removed so the recent turns
    remain visible. Turns are renumbered to 2..N+1 after the synthetic prefix
    turn 1; steps keep their numbers; all seq references remapped.

Safety:
  * --apply refuses while a "DeepSeek Harness.exe" process is running.
  * The original log is copied to:
      %DSH_HOME%\\session-backups\\<session-id>-<YYYYMMDD-HHMMSS>\\
    before replacement. The projection cache is also backed up and reset.
  * The trimmed log is validated with DSH's own validateSessionLog before
    the original is replaced. On failure the original is left untouched.
`;
}

function fail(message) {
  console.error(`ERROR: ${message}`);
  process.exit(2);
}

function parseArgs(argv) {
  const a = {
    apply: false, force: false, help: false, out: null, session: null,
    sessionDir: null, noDshValidate: false, turns: 20,
  };
  for (let i = 0; i < argv.length; i++) {
    const s = argv[i];
    if (s === '--apply') a.apply = true;
    else if (s === '--force') a.force = true;
    else if (s === '--help' || s === '-h') a.help = true;
    else if (s === '--no-dsh-validate') a.noDshValidate = true;
    else if (s === '--out') { a.out = argv[++i]; if (!a.out) fail('--out requires a path'); }
    else if (s === '--session') { a.session = argv[++i]; if (!a.session) fail('--session requires an id'); }
    else if (s === '--session-dir') { a.sessionDir = argv[++i]; if (!a.sessionDir) fail('--session-dir requires a path'); }
    else if (s === '--turns') { a.turns = Number(argv[++i]); if (!Number.isInteger(a.turns) || a.turns < 1) fail('--turns requires a positive integer'); }
    else if (s.startsWith('--out=')) a.out = s.slice('--out='.length);
    else if (s.startsWith('--session=')) a.session = s.slice('--session='.length);
    else if (s.startsWith('--session-dir=')) a.sessionDir = s.slice('--session-dir='.length);
    else if (s.startsWith('--turns=')) { a.turns = Number(s.slice('--turns='.length)); if (!Number.isInteger(a.turns) || a.turns < 1) fail('--turns requires a positive integer'); }
    else fail(`unknown option: ${s} (try --help)`);
  }
  if (a.apply && a.out) fail('use either --apply or --out, not both');
  return a;
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

const MB = (n) => `${(n / 1024 / 1024).toFixed(2)} MB`;

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function sha256(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function findLogInDir(dir) {
  let names = [];
  try { names = fs.readdirSync(dir); } catch { return null; }
  const cands = [];
  for (const n of names) {
    const m = /^session\.v(\d+)\.jsonl(\.zstd)?$/.exec(n);
    if (m) cands.push({ name: n, version: Number(m[1]), zstd: Boolean(m[2]) });
  }
  if (!cands.length) return null;
  cands.sort((x, y) => (y.version - x.version) || (Number(y.zstd) - Number(x.zstd)));
  return path.join(dir, cands[0].name);
}

function listSessionLogs() {
  const out = [];
  let projects = [];
  try {
    projects = fs.readdirSync(SESSIONS_ROOT, { withFileTypes: true }).filter((d) => d.isDirectory());
  } catch {
    return out;
  }
  for (const p of projects) {
    const pdir = path.join(SESSIONS_ROOT, p.name);
    let dirs = [];
    try { dirs = fs.readdirSync(pdir, { withFileTypes: true }).filter((d) => d.isDirectory()); } catch { continue; }
    for (const d of dirs) {
      const dir = path.join(pdir, d.name);
      const log = findLogInDir(dir);
      if (!log) continue;
      let size = 0;
      try { size = fs.statSync(log).size; } catch { continue; }
      out.push({ id: d.name, dir, log, size, project: p.name });
    }
  }
  out.sort((a, b) => b.size - a.size);
  return out;
}

function dshProcessesRunning() {
  if (process.platform !== 'win32') return false;
  try {
    const out = execFileSync('tasklist', ['/FI', 'IMAGENAME eq DeepSeek Harness.exe', '/NH'], { encoding: 'utf8' });
    return /DeepSeek Harness\.exe/i.test(out);
  } catch {
    return false;
  }
}

function guessDshExecutable() {
  const cands = [];
  if (process.env.DSH_NODE_EXECUTABLE) cands.push(process.env.DSH_NODE_EXECUTABLE);
  if (process.platform === 'win32') {
    cands.push('D:\\DSH\\DeepSeek Harness.exe');
    if (process.env.LOCALAPPDATA) {
      cands.push(path.join(process.env.LOCALAPPDATA, 'Programs', 'DeepSeek Harness', 'DeepSeek Harness.exe'));
    }
  }
  return cands.find((p) => fs.existsSync(p)) || null;
}

function guessInstallDir(exe) {
  if (process.env.DSH_INSTALL_DIR) return process.env.DSH_INSTALL_DIR;
  if (!exe) return null;
  const dir = path.dirname(exe);
  const cands = [
    path.join(dir, 'resources', 'app.asar', 'dsh', 'node_modules', '@deepseek-ai', 'dsh'),
    path.join(dir, 'app.asar', 'dsh', 'node_modules', '@deepseek-ai', 'dsh'),
  ];
  return cands.find((p) => fs.existsSync(path.join(p, 'lib', 'bin.js'))) || cands[0];
}

// ---------------------------------------------------------------------------
// Zstandard container reader (concatenated frames; Node 25 streams stop early)
// ---------------------------------------------------------------------------

function scanZstdFrames(buffer, maxFrames = Number.POSITIVE_INFINITY) {
  const frames = [];
  let offset = 0;
  while (offset < buffer.length) {
    const start = offset;
    if (buffer.length - offset < 4) return { frames, tornStart: start };
    if (buffer.readUInt32LE(offset) !== ZSTD_MAGIC) {
      throw new Error(`corrupt Zstandard session log: invalid frame magic at byte ${offset}`);
    }
    offset += 4;
    if (offset === buffer.length) return { frames, tornStart: start };
    const descriptor = buffer.readUInt8(offset);
    offset += 1;
    if ((descriptor & 0x18) !== 0) {
      throw new Error(`corrupt Zstandard session log: reserved frame-header bit at byte ${offset - 1}`);
    }
    const contentSizeFlag = descriptor >>> 6;
    const singleSegment = (descriptor & 0x20) !== 0;
    const checksum = (descriptor & 0x04) !== 0;
    const dictionaryFlag = descriptor & 0x03;
    const dictionaryBytes = dictionaryFlag === 3 ? 4 : dictionaryFlag;
    const contentSizeBytes = contentSizeFlag === 0
      ? (singleSegment ? 1 : 0)
      : 1 << contentSizeFlag;
    const remainingHeaderBytes = (singleSegment ? 0 : 1) + dictionaryBytes + contentSizeBytes;
    if (buffer.length - offset < remainingHeaderBytes) return { frames, tornStart: start };
    offset += remainingHeaderBytes;

    for (;;) {
      if (buffer.length - offset < 3) return { frames, tornStart: start };
      const blockHeader = buffer.readUIntLE(offset, 3);
      offset += 3;
      const lastBlock = (blockHeader & 1) !== 0;
      const blockType = (blockHeader >>> 1) & 0x03;
      const blockSize = blockHeader >>> 3;
      if (blockType === 0x03) {
        throw new Error(`corrupt Zstandard session log: reserved block type at byte ${offset - 3}`);
      }
      const payloadBytes = blockType === 0x01 ? 1 : blockSize;
      if (buffer.length - offset < payloadBytes) return { frames, tornStart: start };
      offset += payloadBytes;
      if (lastBlock) break;
    }
    if (checksum) {
      if (buffer.length - offset < 4) return { frames, tornStart: start };
      offset += 4;
    }
    frames.push({ start, end: offset });
    if (frames.length === maxFrames) return { frames };
  }
  return { frames };
}

async function forEachLine(file, fn) {
  if (file.endsWith('.zstd')) {
    const raw = fs.readFileSync(file);
    const { frames, tornStart } = scanZstdFrames(raw);
    if (tornStart !== undefined) {
      console.warn(`WARN: ignoring incomplete final Zstandard frame at byte ${tornStart} of ${file}`);
    }
    if (!frames.length) throw new Error(`no complete Zstandard frames in ${file}`);
    let rest = '';
    let lineNo = 0;
    for (const f of frames) {
      rest += zlib.zstdDecompressSync(raw.subarray(f.start, f.end)).toString('utf8');
      let nl;
      while ((nl = rest.indexOf('\n')) !== -1) {
        const line = rest.slice(0, nl);
        rest = rest.slice(nl + 1);
        if (line) {
          await fn(line, lineNo);
          lineNo++;
        }
      }
    }
    if (rest.trim()) await fn(rest, lineNo);
    return;
  }

  const rl = readline.createInterface({ input: fs.createReadStream(file), crlfDelay: Infinity });
  let n = 0;
  try {
    for await (const line of rl) {
      if (!line) continue;
      await fn(line, n);
      n++;
    }
  } finally {
    rl.close();
  }
}

// ---------------------------------------------------------------------------
// Pass A: count turns and snapshot the surface at every turn/start
// ---------------------------------------------------------------------------

async function analyze(logFile, turnsWanted) {
  let header = null;
  let total = 0;
  let maxSeq = -1;
  const nodes = [];
  const seqType = new Map();
  const turnStarts = [];

  await forEachLine(logFile, async (line, idx) => {
    let j;
    try { j = JSON.parse(line); } catch (e) { throw new Error(`invalid JSON at line ${idx + 1}: ${e.message}`); }
    if (j.type === 'session') {
      if (header) throw new Error('multiple session header lines');
      header = j;
      return;
    }
    if (typeof j.seq !== 'number') throw new Error(`event without numeric seq at line ${idx + 1}`);
    total++;
    maxSeq = Math.max(maxSeq, j.seq);

    if (j.type === 'turn/start') {
      // Snapshot BEFORE the turn/start event: this is the surface the kept
      // suffix continues from.
      turnStarts.push({
        turn: j.data && j.data.turn !== undefined ? j.data.turn : null,
        seq: j.seq,
        surfaceNodes: [...nodes],
      });
    }

    const op = j.surfaceOp;
    if (op === 'append') {
      nodes.push(j.seq);
      seqType.set(j.seq, j.type);
    } else if (op && op.op === 'replace') {
      const si = nodes.indexOf(op.startSeq);
      const ei = nodes.indexOf(op.endSeq);
      if (si === -1 || ei === -1 || si > ei) {
        throw new Error(`surface replay failed at seq ${j.seq}: replace ${op.startSeq}..${op.endSeq} (startIdx=${si}, endIdx=${ei})`);
      }
      nodes.splice(si, ei - si + 1, j.seq);
      seqType.set(j.seq, j.type);
    }
  });

  if (!header) throw new Error('no session header found');
  if (total === 0) throw new Error('session has no events');
  if (maxSeq !== total - 1) {
    throw new Error(`event sequence is not contiguous from 0 (events=${total}, maxSeq=${maxSeq})`);
  }
  if (!turnStarts.length) throw new Error('no turn/start events found; cannot select recent turns');
  if (turnsWanted >= turnStarts.length) {
    throw new Error(`session has only ${turnStarts.length} turn(s); --turns ${turnsWanted} keeps everything (nothing to trim). Use a smaller --turns.`);
  }

  const cutIdx = turnStarts.length - turnsWanted;
  const cut = turnStarts[cutIdx];
  const prefixSurface = cut.surfaceNodes;
  if (!prefixSurface.length) {
    throw new Error('the model-visible surface at the cut turn is empty; cannot build an old-history prefix');
  }
  const headSeq = prefixSurface[0];
  if (seqType.get(headSeq) !== 'system/message') {
    throw new Error(`the first surface node at the cut (seq ${headSeq}) is not a system/message; refusing to trim`);
  }

  return {
    header,
    total,
    maxSeq,
    finalSurfaceNodes: nodes,
    turnStarts,
    cutIndex: cutIdx,
    cut,
    cutSeq: cut.seq,
    cutTurn: cut.turn,
    prefixSurface,
    headSeq,
    turnsWanted,
  };
}

// ---------------------------------------------------------------------------
// Pass B: gather prefix events and suffix events
// ---------------------------------------------------------------------------

async function collect(logFile, a) {
  const prefixSet = new Set(a.prefixSurface);
  const prefixEvents = new Map();
  const prefixMeta = new Map();
  const config = new Map();
  const requestHeaders = new Map();
  const suffixEvents = [];
  let titleEvent = null;
  let prefixCheckpoint = null;
  // Durable agent inbox queues at the cut. The suffix starts in the middle of
  // inbox history (claims/steering removals), so the pre-cut state must be
  // rebuilt with synthetic insertion splices or the DSH inbox projection
  // rejects the trimmed log ("invalid persisted inbox splice at session seq").
  const inboxQueues = { 'next-turn': [], 'next-step': [] };

  await forEachLine(logFile, async (line) => {
    let j;
    try { j = JSON.parse(line); } catch { return; }
    if (j.type === 'session') return;
    const seq = j.seq;
    if (typeof seq !== 'number' || seq > a.maxSeq) return;

    if (j.type === 'request/header') requestHeaders.set(seq, j);
    if (seq < a.cutSeq && j.type === 'agent/inbox/spliced') applyInboxEvent(inboxQueues, j);

    if (prefixSet.has(seq)) {
      prefixEvents.set(seq, j);
      const id = j.data && j.data.id !== undefined
        ? j.data.id
        : (j.data && j.data.message && j.data.message.id !== undefined ? j.data.message.id : null);
      prefixMeta.set(seq, { type: j.type, id });
      if (j.type === 'user/message' && j.data && j.data.source && j.data.source.kind === 'compact-checkpoint') {
        prefixCheckpoint = j;
      }
    }

    if (seq < a.cutSeq && CONFIG_TYPES.includes(j.type)) config.set(j.type, j);
    if (j.type === 'session/title') titleEvent = j;

    if (seq >= a.cutSeq) {
      if (TAIL_DROP_TYPES.has(j.type)) return;
      if (j.type === 'user/message' && j.data && j.data.source && j.data.source.kind === 'compact-checkpoint') return;
      suffixEvents.push(j);
    }
  });

  for (const seq of a.prefixSurface) {
    if (!prefixEvents.has(seq)) throw new Error(`prefix surface node seq ${seq} not found`);
  }

  return { prefixEvents, prefixMeta, config, requestHeaders, suffixEvents, titleEvent, prefixCheckpoint, inboxQueues };
}

/** Apply one inbox splice to the reconstructed queues (range-checked like dsh-agent-loop). */
function applyInboxEvent(queues, ev) {
  const d = ev.data || {};
  const q = queues[d.target];
  if (!Array.isArray(q)) throw new Error(`inbox splice at seq ${ev.seq} has unknown target ${String(d.target)}`);
  const removed = d.removedCount ?? 0;
  if (!Number.isSafeInteger(d.start) || d.start < 0 || d.start > q.length
    || !Number.isSafeInteger(removed) || removed < 0 || d.start + removed > q.length) {
    throw new Error(`inbox splice at seq ${ev.seq} is out of range`);
  }
  q.splice(d.start, removed, ...(Array.isArray(d.inserted) ? d.inserted : []));
}

/** Replay all inbox splices and reject malformed ranges or duplicate pending ids. */
function verifyInbox(events) {
  const queues = { 'next-turn': [], 'next-step': [] };
  for (const e of events) {
    if (e.type !== 'agent/inbox/spliced') continue;
    applyInboxEvent(queues, e);
    const seen = new Set();
    for (const m of [...queues['next-turn'], ...queues['next-step']]) {
      const id = m && m.id;
      if (seen.has(id)) throw new Error(`duplicate pending inbox message id ${id} at seq ${e.seq}`);
      seen.add(id);
    }
  }
  return { nextTurn: queues['next-turn'].length, nextStep: queues['next-step'].length };
}

// ---------------------------------------------------------------------------
// Build the trimmed event stream
// ---------------------------------------------------------------------------

function remapDataRefs(clone, oldToNew, label) {
  const d = clone.data;
  if (!d || typeof d !== 'object') return;
  for (const field of ['headerSeq', 'throughSeq']) {
    if (typeof d[field] === 'number') {
      const mapped = oldToNew.get(d[field]);
      if (mapped === undefined) {
        throw new Error(`cannot trim: ${label} ${field}=${d[field]} is not retained`);
      }
      d[field] = mapped;
    }
  }
  if (Array.isArray(d.messageSeqs)) {
    const mapped = d.messageSeqs.map((x) => oldToNew.get(x));
    if (mapped.some((x) => x === undefined)) {
      throw new Error(`cannot trim: ${label} messageSeqs has a reference to a dropped event`);
    }
    d.messageSeqs = mapped;
  }
}

function buildTrimmed(a, c) {
  // The older-history prefix is a synthetic turn 1 containing only the system
  // prompt and the latest compaction checkpoint on the cut surface. Valid DSH
  // logs require messages with turn/step coordinates to sit inside an open
  // turn and step, hence the small synthetic wrapper.
  const baseTime = a.cut.time !== undefined ? a.cut.time : Date.now();
  const synthetic = {
    turnStart: { type: 'turn/start', time: baseTime - 4, data: { turn: 1 } },
    stepStart: { type: 'step/start', time: baseTime - 3, data: { turn: 1, step: 1 } },
    stepEnd: { type: 'step/end', time: baseTime - 1, data: { turn: 1, step: 1 } },
    turnEnd: { type: 'turn/end', time: baseTime, data: { turn: 1, reason: { kind: 'completed' } } },
  };

  // Suffix turns are renumbered to 2..N+1 after the synthetic prefix turn 1.
  const suffixTurnNumbers = c.suffixEvents.filter((e) => e.type === 'turn/start').map((e) => e.data.turn);
  if (suffixTurnNumbers.length !== a.turnsWanted) {
    throw new Error(`internal error: expected ${a.turnsWanted} suffix turns, got ${suffixTurnNumbers.length}`);
  }
  const turnMap = new Map();
  suffixTurnNumbers.forEach((t, i) => {
    if (turnMap.has(t)) throw new Error(`internal error: duplicate old turn number ${t} in suffix`);
    turnMap.set(t, i + 2);
  });

  // Keep the title only as a plain user title (empty messageSeqs). An LLM
  // title cites human messages that may be dropped; it is safe to rebuild.
  let titleEvent = c.titleEvent;
  if (titleEvent) {
    const ms = titleEvent.data && titleEvent.data.messageSeqs;
    const src = titleEvent.data && titleEvent.data.source;
    if (!(Array.isArray(ms) && ms.length === 0 && src && src.kind === 'user')) titleEvent = null;
  }

  let order = [];
  for (const t of CONFIG_TYPES) {
    if (c.config.has(t)) order.push({ event: c.config.get(t), mode: 'meta', oldSeq: c.config.get(t).seq });
  }
  if (titleEvent) order.push({ event: titleEvent, mode: 'meta', oldSeq: titleEvent.seq });
  order.push({ event: synthetic.turnStart, mode: 'synthetic' });
  order.push({ event: synthetic.stepStart, mode: 'synthetic' });
  order.push({ event: c.prefixEvents.get(a.headSeq), mode: 'prefix-system', oldSeq: a.headSeq });
  if (c.prefixCheckpoint) {
    order.push({ event: c.prefixCheckpoint, mode: 'prefix-checkpoint', oldSeq: c.prefixCheckpoint.seq });
  }
  order.push({ event: synthetic.stepEnd, mode: 'synthetic' });
  order.push({ event: synthetic.turnEnd, mode: 'synthetic' });
  // Re-establish pending inbox messages that were inserted before the cut so
  // the retained suffix's claim/removal splices see the same queue contents.
  for (const target of ['next-step', 'next-turn']) {
    const queued = c.inboxQueues[target];
    if (!queued.length) continue;
    order.push({
      event: { type: 'agent/inbox/spliced', time: baseTime + 1, data: { target, start: 0, inserted: queued } },
      mode: 'synthetic-inbox',
    });
  }
  for (const e of c.suffixEvents) order.push({ event: e, mode: 'tail', oldSeq: e.seq });

  // Drop tail replacements whose target range is not retained. Repeat until
  // stable, since a dropped replacement can be the target of a later one.
  const droppedReplacements = [];
  let changed = true;
  while (changed) {
    changed = false;
    const keptOld = new Set(order.filter((o) => o.oldSeq !== undefined).map((o) => o.oldSeq));
    const next = [];
    for (const o of order) {
      const ev = o.event;
      if (o.mode === 'tail' && ev.surfaceOp && typeof ev.surfaceOp === 'object' && ev.surfaceOp.op === 'replace') {
        if (!keptOld.has(ev.surfaceOp.startSeq) || !keptOld.has(ev.surfaceOp.endSeq)) {
          droppedReplacements.push({ seq: ev.seq, type: ev.type, startSeq: ev.surfaceOp.startSeq, endSeq: ev.surfaceOp.endSeq });
          changed = true;
          continue;
        }
      }
      next.push(o);
    }
    order = next;
  }

  // New sequence numbers and the old -> new map.
  const oldToNew = new Map();
  order.forEach((o, idx) => {
    if (o.oldSeq === undefined) return;
    if (oldToNew.has(o.oldSeq)) throw new Error(`internal error: old seq ${o.oldSeq} included twice`);
    oldToNew.set(o.oldSeq, idx);
  });

  function remapTurn(clone, label) {
    const d = clone.data;
    if (!d || typeof d !== 'object') return;
    if (d.turn === undefined || typeof d.turn !== 'number') return;
    const mapped = turnMap.get(d.turn);
    if (mapped === undefined) {
      throw new Error(`cannot trim: ${label} references turn ${d.turn}, which is outside the kept suffix`);
    }
    d.turn = mapped;
  }

  const out = order.map((o, idx) => {
    const clone = JSON.parse(JSON.stringify(o.event));
    clone.seq = idx;
    if (o.mode === 'synthetic' || o.mode === 'synthetic-inbox') {
      // Synthetic prefix wrapper: already minimal.
    } else if (o.mode === 'meta') {
      delete clone.surfaceOp;
      delete clone.sourceEventSeqs;
      remapDataRefs(clone, oldToNew, `${clone.type} (old seq ${o.oldSeq})`);
    } else if (o.mode === 'prefix-system') {
      clone.surfaceOp = 'append';
      delete clone.sourceEventSeqs;
      if (clone.data && typeof clone.data === 'object') {
        clone.data.turn = 1;
        clone.data.step = 1;
      }
      remapDataRefs(clone, oldToNew, `system/message (old seq ${o.oldSeq})`);
    } else if (o.mode === 'prefix-checkpoint') {
      clone.surfaceOp = 'append';
      delete clone.sourceEventSeqs;
      if (clone.data && typeof clone.data === 'object') {
        delete clone.data.turn;
        delete clone.data.step;
      }
      remapDataRefs(clone, oldToNew, `compact-checkpoint (old seq ${o.oldSeq})`);
    } else if (o.mode === 'tail') {
      const op = clone.surfaceOp;
      if (op !== undefined && op !== 'append') {
        if (!op || op.op !== 'replace') throw new Error(`unknown surfaceOp on retained event old seq ${o.oldSeq}`);
        const startSeq = oldToNew.get(op.startSeq);
        const endSeq = oldToNew.get(op.endSeq);
        if (startSeq === undefined || endSeq === undefined) {
          throw new Error(`cannot trim: retained ${clone.type} (old seq ${o.oldSeq}) replaces a dropped range ${op.startSeq}..${op.endSeq}`);
        }
        clone.surfaceOp = { op: 'replace', startSeq, endSeq };
      }
      if (Array.isArray(clone.sourceEventSeqs)) {
        const remapped = clone.sourceEventSeqs.map((x) => oldToNew.get(x)).filter((x) => x !== undefined);
        if (remapped.length) clone.sourceEventSeqs = remapped;
        else delete clone.sourceEventSeqs;
      }
      remapTurn(clone, `${clone.type} (old seq ${o.oldSeq})`);
      remapDataRefs(clone, oldToNew, `${clone.type} (old seq ${o.oldSeq})`);
    } else {
      throw new Error(`internal error: unknown mode ${o.mode}`);
    }
    return clone;
  });

  const prefixKeys = [surfaceKey(c.prefixEvents.get(a.headSeq))];
  if (c.prefixCheckpoint) prefixKeys.push(surfaceKey(c.prefixCheckpoint));
  return {
    out,
    oldToNew,
    titleKept: Boolean(titleEvent),
    droppedReplacements,
    turnMap,
    prefixKeys,
    droppedPrefixSurfaceNodes: a.prefixSurface.length - prefixKeys.length,
  };
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

function surfaceNodesOf(events) {
  const nodes = [];
  const bySeq = new Map();
  for (const e of events) {
    bySeq.set(e.seq, e);
    const op = e.surfaceOp;
    if (op === 'append') {
      nodes.push(e.seq);
    } else if (op && op.op === 'replace') {
      const si = nodes.indexOf(op.startSeq);
      const ei = nodes.indexOf(op.endSeq);
      if (si === -1 || ei === -1 || si > ei) {
        throw new Error(`surface replay failed at seq ${e.seq}`);
      }
      nodes.splice(si, ei - si + 1, e.seq);
    }
  }
  return { nodes, bySeq };
}

function surfaceKey(e) {
  const id = e.data && e.data.id !== undefined
    ? e.data.id
    : (e.data && e.data.message && e.data.message.id !== undefined ? e.data.message.id : null);
  return `${e.type}:${id}`;
}

function verifyBuiltin(a, c, built) {
  for (let i = 0; i < built.out.length; i++) {
    if (built.out[i].seq !== i) throw new Error(`internal error: output seq gap at ${i}`);
  }

  // Replay only the prefix (everything before the cut turn/start) and compare
  // with the prefix we intended to keep: system head + checkpoint.
  const cutNew = built.oldToNew.get(a.cutSeq);
  if (cutNew === undefined) throw new Error('cut turn/start event was not retained');
  const prefixOut = built.out.slice(0, cutNew);
  const prefixFold = surfaceNodesOf(prefixOut);
  const origPrefixKeys = built.prefixKeys;
  const newPrefixKeys = prefixFold.nodes.map((seq) => surfaceKey(prefixFold.bySeq.get(seq)));
  if (origPrefixKeys.length !== newPrefixKeys.length || origPrefixKeys.some((k, i) => k !== newPrefixKeys[i])) {
    const msg = [`prefix surface mismatch: expected nodes=${origPrefixKeys.length}, trimmed nodes=${newPrefixKeys.length}`];
    for (let i = 0; i < Math.max(origPrefixKeys.length, newPrefixKeys.length); i++) {
      if (origPrefixKeys[i] !== newPrefixKeys[i]) {
        msg.push(`  first difference at node ${i}: original=${origPrefixKeys[i]} trimmed=${newPrefixKeys[i]}`);
        break;
      }
    }
    throw new Error(msg.join('\n'));
  }
  if (!newPrefixKeys.length || !newPrefixKeys[0].startsWith('system/message:')) {
    throw new Error('prefix surface does not start with a system/message');
  }
  const firstTurn = built.out.find((e) => e.type === 'turn/start');
  if (!firstTurn || firstTurn.data.turn !== 1) throw new Error('synthetic prefix turn 1 is missing');

  // Check the kept suffix contains the requested number of turns, renumbered
  // consecutively from 2.
  const suffixOut = built.out.slice(cutNew);
  const suffixTurns = [];
  for (const e of suffixOut) if (e.type === 'turn/start') suffixTurns.push(e.data.turn);
  if (suffixTurns.length !== a.turnsWanted) {
    throw new Error(`expected ${a.turnsWanted} turn/start events in suffix, found ${suffixTurns.length}`);
  }
  const expectedTurns = Array.from({ length: a.turnsWanted }, (_, i) => i + 2);
  if (suffixTurns.some((t, i) => t !== expectedTurns[i])) {
    throw new Error(`suffix turn numbers are not consecutive from 2: ${suffixTurns.slice(0, 8).join(',')}...`);
  }

  const fullFold = surfaceNodesOf(built.out);
  const inbox = verifyInbox(built.out);
  return {
    origPrefixKeys,
    newPrefixKeys,
    suffixTurnStarts: suffixTurns.length,
    suffixTurns,
    finalSurfaceNodes: fullFold.nodes.length,
    inbox,
  };
}

function dshValidate(file, noValidate) {
  if (noValidate) return { skipped: true, reason: 'disabled by --no-dsh-validate' };
  const exe = guessDshExecutable();
  if (!exe) return { skipped: true, reason: 'DSH executable not found' };
  const installDir = guessInstallDir(exe);
  if (!installDir) return { skipped: true, reason: 'DSH install dir not found' };
  const validator = path.join(SCRIPT_DIR, 'validate_trimmed.mjs');
  if (!fs.existsSync(validator)) return { skipped: true, reason: 'validator script missing' };
  const res = spawnSync(exe, [validator, file], {
    env: { ...process.env, ELECTRON_RUN_AS_NODE: '1', DSH_INSTALL_DIR: installDir },
    encoding: 'utf8',
    windowsHide: true,
    timeout: 180000,
    maxBuffer: 16 * 1024 * 1024,
  });
  if (res.error) throw new Error(`DSH validation spawn failed: ${res.error.message}`);
  if (res.status !== 0) {
    throw new Error(`DSH validateSessionLog rejected the trimmed log:\n${res.stderr || ''}${res.stdout || ''}`);
  }
  return { skipped: false, stdout: (res.stdout || '').trim(), exe, installDir };
}

// ---------------------------------------------------------------------------
// Write the physical JSONL (checksummed Zstandard frames, like DSH)
// ---------------------------------------------------------------------------

function zstdFrame(text) {
  return zlib.zstdCompressSync(Buffer.from(text, 'utf8'), {
    params: { [zlib.constants.ZSTD_c_checksumFlag]: 1 },
  });
}

function writeTrimmedLog(outFile, header, events) {
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  const chunks = [zstdFrame(`${JSON.stringify(header)}\n`)];
  let lines = [];
  let bytes = 0;
  for (const ev of events) {
    const line = `${JSON.stringify(ev)}\n`;
    lines.push(line);
    bytes += Buffer.byteLength(line);
    if (bytes >= 256 * 1024) {
      chunks.push(zstdFrame(lines.join('')));
      lines = [];
      bytes = 0;
    }
  }
  if (lines.length) chunks.push(zstdFrame(lines.join('')));
  const tmp = `${outFile}.tmp-${process.pid}`;
  fs.writeFileSync(tmp, Buffer.concat(chunks));
  fs.renameSync(tmp, outFile);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) { process.stdout.write(usage()); return; }

  if (args.apply && !args.force && dshProcessesRunning()) {
    console.error('ERROR: "DeepSeek Harness.exe" is still running. Fully quit DSH, then rerun --apply.');
    console.error('       (--force skips this check for tests on a copy only.)');
    process.exit(3);
  }

  let chosen;
  if (args.sessionDir) {
    const dir = path.resolve(args.sessionDir);
    const log = findLogInDir(dir);
    if (!log) fail(`no session.v*.jsonl(.zstd) found in ${dir}`);
    chosen = { id: path.basename(dir), dir, log, size: fs.statSync(log).size, project: null };
  } else if (args.session) {
    chosen = listSessionLogs().find((x) => x.id === args.session);
    if (!chosen) fail(`session not found: ${args.session}`);
  } else {
    chosen = listSessionLogs()[0];
    if (!chosen) fail(`no session logs under ${SESSIONS_ROOT}`);
  }

  const t0 = Date.now();
  console.log(`dsh-session-trim ${VERSION}`);
  console.log(`session : ${chosen.id}`);
  console.log(`log     : ${chosen.log}`);
  console.log(`original: ${MB(chosen.size)}  sha256=${sha256(chosen.log).slice(0, 16)}…`);

  const a = await analyze(chosen.log, args.turns);
  console.log(`events  : ${a.total} (seq 0..${a.maxSeq}); turns=${a.turnStarts.length}`);
  console.log(`keep    : last ${a.turnsWanted} turns → cut at turn ${a.cutTurn} (seq ${a.cutSeq})`);

  const c = await collect(chosen.log, a);
  if (!c.prefixCheckpoint) {
    fail('the cut surface has no compaction checkpoint; refusing to trim because older history would be lost. Run compaction first (or keep the original log).');
  }
  const built = buildTrimmed(a, c);
  const check = verifyBuiltin(a, c, built);

  console.log(`prefix  : cut surface=${a.prefixSurface.length} nodes; carried system head (old seq ${a.headSeq})`
    + `${c.prefixCheckpoint ? ` + checkpoint (old seq ${c.prefixCheckpoint.seq})` : ' only (no checkpoint on the cut surface)'}`);
  console.log(`          ${built.droppedPrefixSurfaceNodes} other pre-cut surface node(s) are older than the kept turns and are not carried`);
  console.log(`kept    : ${built.out.length} events (removed ${a.total - built.out.length}); title kept=${built.titleKept}`);
  console.log(`turns   : suffix turn ${check.suffixTurns[0]}..${check.suffixTurns[check.suffixTurns.length - 1]} (${check.suffixTurnStarts} raw turns)`);
  console.log(`surface : prefix ${check.newPrefixKeys.length}/${check.origPrefixKeys.length} nodes; final surface=${check.finalSurfaceNodes} nodes`);
  if (built.droppedReplacements.length) {
    console.log(`dropped : ${built.droppedReplacements.length} replacement event(s) whose targets were outside the kept set`);
  }

  const id = chosen.id;
  let candidate;
  let removeCandidateAfter = false;
  if (args.out) {
    candidate = path.resolve(args.out);
  } else if (args.apply) {
    candidate = path.join(chosen.dir, `.${path.basename(chosen.log)}.trim-${stamp()}-${process.pid}`);
  } else {
    candidate = path.join(os.tmpdir(), `dsh-session-trim-${id}-${stamp()}-${process.pid}.zstd`);
    removeCandidateAfter = true;
  }

  writeTrimmedLog(candidate, a.header, built.out);
  const newSize = fs.statSync(candidate).size;
  console.log(`trimmed : ${MB(newSize)}  (${(100 * newSize / chosen.size).toFixed(1)}% of original)`);

  let validation;
  try {
    validation = dshValidate(candidate, args.noDshValidate);
  } catch (e) {
    console.error(`VALIDATION FAILED: ${e.message}`);
    console.error(`Candidate kept for inspection: ${candidate}`);
    process.exit(4);
  }
  if (validation.skipped) {
    console.log(`DSH validation: SKIPPED (${validation.reason}); built-in checks passed.`);
  } else {
    console.log(`DSH validation: OK — ${validation.stdout}`);
  }

  if (!args.apply && !args.out) {
    if (removeCandidateAfter) {
      try { fs.unlinkSync(candidate); } catch { /* ignore */ }
    }
    console.log(`dry-run: no session file was changed. (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    console.log('Use --apply after quitting DSH, or --out <file> to keep a trimmed copy.');
    return;
  }

  if (args.out) {
    console.log(`wrote trimmed copy: ${candidate}`);
    console.log(`original untouched: ${chosen.log}`);
    console.log(`(${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    return;
  }

  // --apply: back up, then replace the original.
  const ts = stamp();
  const backupDir = path.join(DSH_HOME, 'session-backups', `${id}-${ts}`);
  fs.mkdirSync(backupDir, { recursive: true });
  const backupFile = path.join(backupDir, path.basename(chosen.log));
  fs.copyFileSync(chosen.log, backupFile);
  if (fs.statSync(backupFile).size !== chosen.size || sha256(backupFile) !== sha256(chosen.log)) {
    fs.unlinkSync(candidate);
    fail(`backup verification failed; original untouched (backup: ${backupFile})`);
  }

  const cacheFile = path.join(DSH_HOME, 'storages', 'session_projcache', 'sessions', `${id}.json`);
  let cacheBackup = null;
  if (fs.existsSync(cacheFile)) {
    cacheBackup = path.join(backupDir, `projcache-${id}.json`);
    fs.copyFileSync(cacheFile, cacheBackup);
  }

  fs.renameSync(candidate, chosen.log);
  if (cacheFile && fs.existsSync(cacheFile)) {
    try { fs.unlinkSync(cacheFile); } catch (e) { console.warn(`WARN: could not remove projection cache ${cacheFile}: ${e.message}`); }
  }

  const report = {
    tool: 'dsh-session-trim',
    version: VERSION,
    timestamp: new Date().toISOString(),
    sessionId: id,
    original: {
      path: chosen.log,
      size: chosen.size,
      sha256: sha256(backupFile),
      events: a.total,
      turns: a.turnStarts.length,
    },
    trimmed: {
      path: chosen.log,
      size: newSize,
      sha256: sha256(chosen.log),
      events: built.out.length,
      turns: check.suffixTurnStarts,
      prefixSurfaceNodes: check.newPrefixKeys.length,
      finalSurfaceNodes: check.finalSurfaceNodes,
    },
    turnsRequested: a.turnsWanted,
    turnsKept: check.suffixTurnStarts,
    suffixTurns: check.suffixTurns,
    cutTurn: a.cutTurn,
    cutSeq: a.cutSeq,
    systemHeadSeq: a.headSeq,
    prefixCheckpointSeq: c.prefixCheckpoint ? c.prefixCheckpoint.seq : null,
    droppedPrefixSurfaceNodes: built.droppedPrefixSurfaceNodes,
    titleKept: built.titleKept,
    removedEvents: a.total - built.out.length,
    droppedReplacements: built.droppedReplacements,
    dshValidation: validation.skipped ? { skipped: true, reason: validation.reason } : { skipped: false, output: validation.stdout },
    backup: { dir: backupDir, log: backupFile, projcache: cacheBackup },
  };
  fs.writeFileSync(path.join(backupDir, 'trim-report.json'), JSON.stringify(report, null, 2));

  console.log(`backup  : ${backupDir}`);
  console.log(`replaced: ${chosen.log}`);
  console.log(`cache   : ${cacheBackup ? 'backed up and reset' : 'none present'}`);
  console.log(`done in ${((Date.now() - t0) / 1000).toFixed(1)}s. Restart DSH to load the trimmed session.`);
}

main().catch((e) => {
  console.error(`ERROR: ${e && e.stack ? e.stack : e}`);
  process.exit(1);
});
