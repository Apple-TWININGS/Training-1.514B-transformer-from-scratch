/**
 * DSH Host plugin: session log maintenance commands.
 *
 * /trim-sessions [count]              list the largest session logs
 * /trim-session <id> [--turns N]      preview (dry run, validates, changes nothing)
 * /trim-session <id> [--turns N] --apply
 *      back up the original log, validate the candidate, atomically replace,
 *      and reset its projection cache. Refuses sessions that are live in DSH.
 * --session-dir <dir> targets an explicit session directory (useful for a
 * copied session during testing or recovery). It has no live-session guarantee
 * and never touches the project's projection cache.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TRIM_SCRIPT = path.join(HERE, 'trim_session.mjs');
const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh');
const SESSIONS_ROOT = path.join(DSH_HOME, 'sessions');
const PLUGIN_VERSION = '1.0.1';
const MAX_TURNS = 50;

export const name = 'dsh-session-trim';
export const inject = ['commands'];

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function localTime(ms) {
  const d = new Date(ms);
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function sha256File(file) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash('sha256');
    const s = fs.createReadStream(file);
    s.on('error', reject);
    s.on('data', (d) => h.update(d));
    s.on('end', () => resolve(h.digest('hex')));
  });
}

function mb(n) {
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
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
      let stat;
      try { stat = fs.statSync(log); } catch { continue; }
      out.push({ id: d.name, dir, log, size: stat.size, mtime: stat.mtimeMs, project: p.name });
    }
  }
  out.sort((a, b) => b.size - a.size);
  return out;
}

function serviceOf(ctx, key) {
  try {
    if (typeof ctx.get === 'function') return ctx.get(key);
    return ctx[key];
  } catch {
    return undefined;
  }
}

/** Fail-closed live check: unknown service state is reported as `unknown`. */
function liveCheck(ctx, id) {
  const sessions = serviceOf(ctx, 'sessions');
  if (!sessions || typeof sessions.get !== 'function') {
    return { unknown: true, reason: 'sessions service is unavailable' };
  }
  try {
    if (sessions.get(id)) return { live: 'sessions' };
  } catch (e) {
    return { unknown: true, reason: `sessions lookup failed: ${e && e.message ? e.message : e}` };
  }
  const agents = serviceOf(ctx, 'agents');
  if (agents && typeof agents.get === 'function') {
    try {
      if (agents.get(id)) return { live: 'agents' };
    } catch { /* secondary check */ }
  }
  return {};
}

function realResolve(p) {
  try {
    return typeof fs.realpathSync.native === 'function' ? fs.realpathSync.native(p) : fs.realpathSync(p);
  } catch {
    return path.resolve(p);
  }
}

function normCase(p) {
  const r = path.resolve(p);
  return process.platform === 'win32' ? r.toLowerCase() : r;
}

function isInside(root, p) {
  const rel = path.relative(normCase(realResolve(root)), normCase(realResolve(p)));
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

function tokenize(rawInput) {
  const tokens = [];
  const re = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(rawInput || '')) !== null) tokens.push(m[1] ?? m[2] ?? m[3]);
  return tokens;
}

function parseTurns(v) {
  if (!/^\d+$/.test(v)) throw new Error('--turns requires a positive integer between 1 and 50');
  const n = Number(v);
  if (n < 1 || n > MAX_TURNS) throw new Error(`--turns must be between 1 and ${MAX_TURNS} (15–30 recommended)`);
  return n;
}

function parseArgs(rawInput) {
  const opts = { turns: 20, apply: false, session: null, sessionDir: null, help: false };
  const tokens = tokenize(rawInput);
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === '--help' || t === '-h') opts.help = true;
    else if (t === '--apply') opts.apply = true;
    else if (t === '--turns') { const v = tokens[++i]; if (!v) throw new Error('--turns requires a value'); opts.turns = parseTurns(v); }
    else if (t.startsWith('--turns=')) opts.turns = parseTurns(t.slice(8));
    else if (t === '--session-dir') { const v = tokens[++i]; if (!v) throw new Error('--session-dir requires a path'); opts.sessionDir = v; }
    else if (t.startsWith('--session-dir=')) { opts.sessionDir = t.slice(14); if (!opts.sessionDir) throw new Error('--session-dir requires a path'); }
    else if (t === '--session') { const v = tokens[++i]; if (!v) throw new Error('--session requires an id'); opts.session = v; }
    else if (t.startsWith('--session=')) { opts.session = t.slice(10); if (!opts.session) throw new Error('--session requires an id'); }
    else if (t.startsWith('-')) throw new Error(`unknown option: ${t}; run /trim-session --help`);
    else if (opts.session === null) opts.session = t;
    else throw new Error(`unexpected argument: ${t}; run /trim-session --help`);
  }
  if (opts.session && opts.sessionDir) throw new Error('use either a session id or --session-dir, not both');
  return opts;
}

function resolveTarget(opts) {
  if (opts.sessionDir) {
    const dir = path.resolve(opts.sessionDir);
    const log = findLogInDir(dir);
    if (!log) throw new Error(`no session.v*.jsonl(.zstd) found in ${dir}`);
    const id = path.basename(dir);
    return { id, dir, log, native: isInside(SESSIONS_ROOT, dir) };
  }
  if (!opts.session) throw new Error('missing <session-id> (or --session-dir <dir>); try /trim-sessions');
  const found = listSessionLogs().find((x) => x.id === opts.session);
  if (!found) throw new Error(`session not found: ${opts.session} (use /trim-sessions to list logs)`);
  return { ...found, native: true };
}

function runTrimmer(args, signal) {
  return new Promise((resolve) => {
    const env = { ...process.env, DSH_HOME };
    if (!env.DSH_NODE_EXECUTABLE) env.DSH_NODE_EXECUTABLE = process.execPath;
    if (!env.DSH_INSTALL_DIR) env.DSH_INSTALL_DIR = process.env.DSH_INSTALL_DIR || '';
    const child = spawn(process.execPath, [TRIM_SCRIPT, ...args], {
      env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (d) => { stdout += d; });
    child.stderr.on('data', (d) => { stderr += d; });
    let onAbort;
    const cleanup = () => {
      if (signal && onAbort) signal.removeEventListener('abort', onAbort);
    };
    if (signal) {
      onAbort = () => { try { child.kill(); } catch { /* ignore */ } };
      if (signal.aborted) onAbort();
      else signal.addEventListener('abort', onAbort, { once: true });
    }
    child.on('error', (err) => {
      cleanup();
      resolve({ code: -1, stdout, stderr: `${stderr}${err.message}` });
    });
    child.on('close', (code) => {
      cleanup();
      resolve({ code: typeof code === 'number' ? code : -1, stdout, stderr });
    });
  });
}

function tail(text, n = 4000) {
  const s = String(text || '');
  return s.length > n ? s.slice(s.length - n) : s;
}

function validationSkipped(stdout) {
  return /DSH validation: SKIPPED/.test(String(stdout || ''));
}

function previewText(stdout, target, opts) {
  const lines = String(stdout || '').split(/\r?\n/).filter((l) => !/^Use --apply after quitting DSH/.test(l));
  const cmd = target.native
    ? `/trim-session ${target.id} --turns ${opts.turns} --apply`
    : `/trim-session --session-dir "${target.dir}" --turns ${opts.turns} --apply`;
  const notes = [];
  if (!target.native) notes.push('This is an external copy (--session-dir outside DSH_HOME/sessions): no live-session guarantee, and its projection cache is not touched.');
  notes.push(`Preview only — no session file was changed. Next: ${cmd}`);
  return `${lines.join('\n')}\n\n${notes.join('\n')}`;
}

function safeUnlink(file) {
  try { if (file && fs.existsSync(file)) fs.unlinkSync(file); } catch { /* ignore */ }
}

function makeTrimHandler(ctx) {
  return async ({ agent, rawInput, signal }) => {
    let opts;
    try { opts = parseArgs(rawInput); } catch (e) { return { kind: 'error', text: `trim-session: ${e.message}` }; }
    if (opts.help) {
      return {
        kind: 'success',
        text: [
          'Usage: /trim-session <session-id> [--turns N] [--apply]',
          '       /trim-session --session-dir <dir> [--turns N] [--apply]',
          'Default is a validated preview. --apply backs up the original, replaces it atomically and resets its projection cache.',
          '--turns accepts 1–50 (15–30 recommended). The default keeps 20 turns.',
          'Sessions open in DSH are refused; the check fails closed when it cannot be performed. Reopen the trimmed session afterwards.',
          '--session-dir targets a copy: it has no live-session guarantee and does not touch any projection cache.',
        ].join('\n'),
      };
    }
    let target;
    try { target = resolveTarget(opts); } catch (e) { return { kind: 'error', text: `trim-session: ${e.message}` }; }
    const agentId = agent && agent.id;
    const currentId = agent && agent.session && agent.session.id;
    if ((agentId && agentId === target.id) || (currentId && currentId === target.id)) {
      return { kind: 'error', text: `trim-session: refusing to trim the current live session ${target.id}. Run it from a different session.` };
    }
    if (target.native) {
      const chk = liveCheck(ctx, target.id);
      if (chk.unknown) {
        return { kind: 'error', text: `trim-session: refusing to trim ${target.id}: cannot verify whether it is open (${chk.reason}).` };
      }
      if (chk.live) {
        return { kind: 'error', text: `trim-session: refusing to trim ${target.id}: it is open in DSH (${chk.live}). Close it, then run this command from another session.` };
      }
    }
    if (!fs.existsSync(TRIM_SCRIPT)) {
      return { kind: 'error', text: `trim-session: trim_session.mjs is missing from the plugin directory (${HERE})` };
    }

    const beforeSize = fs.statSync(target.log).size;
    if (!opts.apply) {
      const res = await runTrimmer(['--session-dir', target.dir, '--turns', String(opts.turns)], signal);
      if (res.code !== 0) return { kind: 'error', text: `trim-session preview failed (exit ${res.code}); no session file was changed.\n${tail(`${res.stderr}\n${res.stdout}`)}` };
      if (validationSkipped(res.stdout)) {
        return { kind: 'error', text: 'trim-session: the DSH validator was skipped, so this preview was not validated; refusing to present it as ready. Ensure DSH_NODE_EXECUTABLE / DSH_INSTALL_DIR are available (or use the CLI).' };
      }
      return { kind: 'success', text: previewText(res.stdout, target, opts) };
    }

    // Apply path: trim to a sibling candidate (same volume for atomic rename).
    const candidate = path.join(target.dir, `.${path.basename(target.log)}.plugin-trim-${stamp()}-${process.pid}`);
    const res = await runTrimmer(['--session-dir', target.dir, '--turns', String(opts.turns), '--out', candidate], signal);
    if (res.code !== 0) {
      safeUnlink(candidate);
      return { kind: 'error', text: `trim-session failed during trim/validation (exit ${res.code}); original untouched.\n${tail(`${res.stderr}\n${res.stdout}`)}` };
    }
    if (validationSkipped(res.stdout)) {
      safeUnlink(candidate);
      return { kind: 'error', text: 'trim-session: the DSH validator was skipped, so the candidate is not trusted; original untouched. Ensure DSH_NODE_EXECUTABLE / DSH_INSTALL_DIR are available.' };
    }
    let candidateStat;
    try { candidateStat = fs.statSync(candidate); } catch {
      safeUnlink(candidate);
      return { kind: 'error', text: 'trim-session: trimmed candidate was not produced; original untouched.' };
    }
    if (target.native) {
      const chk = liveCheck(ctx, target.id);
      if (chk.unknown || chk.live) {
        safeUnlink(candidate);
        const why = chk.unknown ? `cannot verify whether it is open (${chk.reason})` : `became live in DSH (${chk.live})`;
        return { kind: 'error', text: `trim-session: ${target.id} ${why} during the trim; candidate discarded, original untouched.` };
      }
    }

    let backupDir;
    let replaced = false;
    let oldSha;
    let newSha;
    try {
      oldSha = await sha256File(target.log);
      newSha = await sha256File(candidate);
      const backupBase = target.native ? path.join(DSH_HOME, 'session-backups') : path.join(target.dir, 'session-trim-backups');
      backupDir = path.join(backupBase, `${target.id}-plugin-${stamp()}`);
      fs.mkdirSync(backupDir, { recursive: true });
      const backupFile = path.join(backupDir, path.basename(target.log));
      await fs.promises.copyFile(target.log, backupFile);
      const backupStat = await fs.promises.stat(backupFile);
      if (backupStat.size !== beforeSize || (await sha256File(backupFile)) !== oldSha) {
        throw new Error(`backup verification failed (backup: ${backupFile})`);
      }

      // Final fail-closed live check immediately before the replace.
      if (target.native) {
        const chk = liveCheck(ctx, target.id);
        if (chk.unknown || chk.live) {
          const why = chk.unknown ? `cannot verify whether it is open (${chk.reason})` : `became live in DSH (${chk.live})`;
          throw new Error(`${why} during the backup; original untouched`);
        }
      }
      const cacheFile = target.native ? path.join(DSH_HOME, 'storages', 'session_projcache', 'sessions', `${target.id}.json`) : null;
      let cacheBackup = null;
      if (cacheFile && fs.existsSync(cacheFile)) {
        cacheBackup = path.join(backupDir, `projcache-${target.id}.json`);
        await fs.promises.copyFile(cacheFile, cacheBackup);
      }
      fs.renameSync(candidate, target.log);
      replaced = true;
      if (cacheFile) {
        try { if (fs.existsSync(cacheFile)) fs.unlinkSync(cacheFile); } catch { /* stale cache is discarded by revision checks */ }
      }
      const report = {
        tool: 'dsh-session-trim-plugin',
        pluginVersion: PLUGIN_VERSION,
        timestamp: new Date().toISOString(),
        sessionId: target.id,
        native: target.native,
        original: { path: target.log, size: beforeSize, sha256: oldSha },
        trimmed: { path: target.log, size: candidateStat.size, sha256: newSha },
        turnsRequested: opts.turns,
        backup: { dir: backupDir, log: path.join(backupDir, path.basename(target.log)), projcache: cacheBackup },
        trimmerOutput: res.stdout,
      };
      let warning = '';
      try {
        fs.writeFileSync(path.join(backupDir, 'trim-report.json'), JSON.stringify(report, null, 2));
      } catch (e) {
        warning = `\nWarning: the trimmed log was already replaced, but writing trim-report.json failed: ${e.message}`;
      }
      const summary = res.stdout.trim().split(/\r?\n/).filter((l) => !/^original untouched:|^wrote trimmed copy:/.test(l)).join('\n');
      const externalNote = target.native ? '' : '\nNote: external copy (--session-dir); no projection cache was touched and no live-session guarantee applies.';
      return {
        kind: 'success',
        text: `${summary}\nreplaced: ${target.log}\nbackup  : ${backupDir}\nreport  : ${path.join(backupDir, 'trim-report.json')}${warning}${externalNote}\nReopen the session in DSH to load the trimmed log.`,
      };
    } catch (e) {
      if (!replaced) safeUnlink(candidate);
      if (replaced) {
        return { kind: 'success', text: `The trimmed log was already written to ${target.log}, but a post-replace step failed: ${e.message}\nbackup: ${backupDir}` };
      }
      return { kind: 'error', text: `trim-session apply failed: ${e.message}${backupDir ? `\nbackup dir: ${backupDir}` : ''}` };
    }
  };
}

function makeListHandler(ctx) {
  return async ({ rawInput }) => {
    let count = 10;
    const t = (rawInput || '').trim();
    if (t) {
      if (!/^\d+$/.test(t) || Number(t) < 1) {
        if (t && !t.startsWith('-')) {
          return { kind: 'error', text: `trim-sessions only lists logs; to trim that session run: /trim-session ${t} [--turns 20]` };
        }
        return { kind: 'error', text: 'trim-sessions: optional count must be a positive integer' };
      }
      count = Math.min(Number(t), 50);
    }
    const logs = listSessionLogs();
    if (!logs.length) return { kind: 'success', text: `No session logs found under ${SESSIONS_ROOT}` };
    const lines = [];
    for (const x of logs.slice(0, count)) {
      const chk = liveCheck(ctx, x.id);
      const live = chk.unknown ? 'open state unknown' : chk.live ? 'open in DSH' : 'not open';
      lines.push(`${mb(x.size).padStart(10)}  ${x.id}  [${live}]  ${localTime(x.mtime)} local`);
    }
    const shown = Math.min(count, logs.length);
    return {
      kind: 'success',
      text: [
        `Largest session logs (${SESSIONS_ROOT}): showing ${shown} of ${logs.length}`,
        ...lines,
        '',
        'Preview: /trim-session <session-id> [--turns 20]',
        'Apply:   /trim-session <session-id> [--turns 20] --apply',
        'Only sessions not open in DSH can be trimmed. The original is backed up under session-backups first.',
      ].join('\n'),
    };
  };
}

export function apply(ctx) {
  ctx.effect(() => ctx.commands.register({
    name: 'trim-session',
    description: 'Trim an unopened session log to recent turns (preview by default; --apply writes) / 裁剪未打开的会话日志（默认预览，--apply 才写入）',
    input: { hint: '<session-id> [--turns 20] [--apply]' },
    handler: makeTrimHandler(ctx),
  }));
  ctx.effect(() => ctx.commands.register({
    name: 'trim-sessions',
    description: 'List the largest DSH session logs / 列出最大的会话日志',
    input: { hint: '[count]' },
    handler: makeListHandler(ctx),
  }));
}

export const __test__ = { parseArgs, resolveTarget, makeTrimHandler, makeListHandler, listSessionLogs, liveCheck };
