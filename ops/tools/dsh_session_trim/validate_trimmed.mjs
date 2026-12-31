#!/usr/bin/env node
/**
 * Validate a trimmed DSH session log with the installed DSH libraries.
 * Must be run by the DSH Electron executable with ELECTRON_RUN_AS_NODE=1 so
 * that imports from inside app.asar resolve.
 *
 * Two checks:
 *   1. store.validateSessionLog (headers, envelopes, surface, sources);
 *   2. full JSONL persistence open + read, which also runs the v4 lifecycle
 *      relationships (turn/step order, tool call lifecycle, protected system
 *      head, ...) that a cold DSH load performs.
 *
 * Usage: electron-as-node validate_trimmed.mjs <session.v4.jsonl.zstd>
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';
import readline from 'node:readline';

const file = process.argv[2];
if (!file) {
  console.error('usage: validate_trimmed.mjs <trimmed-session-log>');
  process.exit(2);
}

const installDir = process.env.DSH_INSTALL_DIR;
if (!installDir) {
  console.error('DSH_INSTALL_DIR is not set');
  process.exit(2);
}
const base = path.resolve(installDir, '..');

const store = await import(pathToFileURL(path.join(base, 'dsh-session-store', 'lib', 'index.js')).href);
const catalog = await import(pathToFileURL(path.join(base, 'dsh-session-format-catalog', 'lib', 'types', 'message-projections.js')).href);
const { Context } = await import(pathToFileURL(path.join(base, 'cordis', 'lib', 'index.js')).href);
const { JsonlSessionPersistence } = await import(pathToFileURL(path.join(base, 'dsh-session-persistence-jsonl', 'lib', 'index.js')).href);

async function readLines(logFile) {
  const probe = Buffer.alloc(4);
  const fd = fs.openSync(logFile, 'r');
  try {
    fs.readSync(fd, probe, 0, 4, 0);
  } finally {
    fs.closeSync(fd);
  }
  const zstd = probe.readUInt32LE(0) === 0xFD2FB528;
  const rs = fs.createReadStream(logFile);
  let input = rs;
  if (zstd) {
    const zs = zlib.createZstdDecompress();
    rs.on('error', (e) => zs.destroy(e));
    input = rs.pipe(zs);
  }
  const rl = readline.createInterface({ input, crlfDelay: Infinity });
  const lines = [];
  try {
    for await (const line of rl) if (line) lines.push(line);
  } finally {
    rl.close();
    rs.destroy();
    if (input !== rs) input.destroy();
  }
  return lines;
}

const lines = await readLines(file);
if (!lines.length) throw new Error('empty session log');
const header = JSON.parse(lines[0]);
const events = lines.slice(1).map((l) => JSON.parse(l));

// 0) Replay the durable agent inbox projection (dsh-agent-loop inbox.ts fold).
// validateSessionLog / persistence open do not run projections; a trim that
// drops the insertions behind retained inbox splices passes those checks and
// only fails later with "invalid persisted inbox splice at session seq N".
{
  const queues = { 'next-turn': [], 'next-step': [] };
  for (const ev of events) {
    if (ev.type !== 'agent/inbox/spliced') continue;
    const d = ev.data || {};
    const q = queues[d.target];
    if (!Array.isArray(q)) throw new Error(`inbox splice at seq ${ev.seq} has unknown target ${String(d.target)}`);
    const removed = d.removedCount ?? 0;
    if (!Number.isSafeInteger(d.start) || d.start < 0 || d.start > q.length
      || !Number.isSafeInteger(removed) || removed < 0 || d.start + removed > q.length) {
      throw new Error(`invalid persisted inbox splice at session seq ${ev.seq}: range start=${d.start} removed=${removed} queue=${q.length} target=${d.target}`);
    }
    q.splice(d.start, removed, ...(Array.isArray(d.inserted) ? d.inserted : []));
    const seen = new Set();
    for (const m of [...queues['next-turn'], ...queues['next-step']]) {
      if (seen.has(m.id)) throw new Error(`invalid persisted inbox splice at session seq ${ev.seq}: duplicate pending id ${m.id}`);
      seen.add(m.id);
    }
  }
}

/** Same project-directory key DSH's JSONL backend derives from cwd. */
function projectKey(cwd) {
  if (cwd.length === 0) throw new Error('cannot encode an empty project path');
  let readable = '';
  let separatorRun = false;
  for (let i = 0; i < cwd.length; i++) {
    const code = cwd.charCodeAt(i);
    const ch = String.fromCharCode(code);
    if (ch === '/' || ch === '\\' || ch === ':') {
      if (!separatorRun) readable += '-';
      separatorRun = true;
    } else if (ch !== '~' && /^[A-Za-z0-9._-]$/.test(ch)) {
      readable += ch;
      separatorRun = false;
    } else {
      readable += '~' + code.toString(16).toUpperCase().padStart(4, '0');
      separatorRun = false;
    }
  }
  const slug = readable.replace(/^-+/, '') || 'root';
  return `--${slug.slice(0, 251)}--`;
}

// 1) Event/surface validation.
store.validateSessionLog(header, events, undefined, undefined, catalog.currentSessionMessageProjections);

// 2) Full persistence decode + v4 lifecycle relationships.
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-session-trim-validate-'));
try {
  const dir = path.join(tmpRoot, header.cwd === undefined ? '_no-cwd' : projectKey(header.cwd), header.id);
  fs.mkdirSync(dir, { recursive: true });
  fs.copyFileSync(file, path.join(dir, `session.v${header.version}.jsonl.zstd`));

  const ctx = new Context();
  const backend = new JsonlSessionPersistence(ctx, { root: tmpRoot });
  const handle = await backend.open(header.id, 'read');
  try {
    const result = await handle.read(0, Number.MAX_SAFE_INTEGER);
    if (result.events.length !== events.length) {
      throw new Error(`persistence read returned ${result.events.length} events, expected ${events.length}`);
    }
    const last = result.events[result.events.length - 1];
    if (last.seq !== events.length - 1) throw new Error('persistence read seq mismatch');
  } finally {
    await handle.close();
  }
} finally {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}

console.log(`VALID id=${header.id} version=${header.version} events=${events.length} seq=${events[0]?.seq}..${events[events.length - 1]?.seq} persistence=OK`);
