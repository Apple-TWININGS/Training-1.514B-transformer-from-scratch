# Changelog and verification records

## 2.0.2 / plugin 1.0.1 (2026-12-31)

- CLI refuses to trim when the cut surface has no compaction checkpoint (older history would be lost), matching the documented limitation.
- Plugin security/UX hardening after review: fail-closed live check (a missing/failing `sessions` service refuses instead of treating the session as closed), realpath-based native-path check, third live check after backup and immediately before the atomic replace, async streaming hashing/copy off the host event loop, `--turns` bounded to 1–50, external `--session-dir` copies never touch the real projection cache and write backups under `<copy>/session-trim-backups/`, skipped DSH validation is treated as failure, contradictory CLI preview hint removed from plugin output, post-replace report failures reported as success-with-warning, clearer errors/next steps, localized plugin metadata (en/zh).

## 2.0.1 (2026-12-31): inbox projection fix

- **Symptom:** after a 2.0.0 trim, `validateSessionLog` and `JsonlSessionPersistence.open` both passed, but the GUI failed to open the session with `历史加载失败: failed to project session "...": invalid persisted inbox splice at session seq 13 (gateway/internal)`.
- **Cause:** pending inbox messages had been inserted before the cut (`agent/inbox/spliced` insertions); the retained suffix started with claim/removal splices (e.g. `target: next-step, removedCount: 3`) that referenced that queue state. 2.0.0 dropped the pre-cut insertions, so projection replay saw an empty queue and an out-of-range removal. The session validators do not run projections, so validation did not catch it.
- **Fix:** `collect()` replays `agent/inbox/spliced` events before `cutSeq` to reconstruct queue contents at the cut; `buildTrimmed()` injects one synthetic `agent/inbox/spliced` insertion event per non-empty queue between the synthetic `turn 1` end and the retained suffix; `verifyBuiltin()` and `validate_trimmed.mjs` both replay the inbox queue and reject malformed splices/duplicate ids.
- **Recovery of the affected session:** re-trimmed from the original 13:59:55 backup with 2.0.1 (20 turns; 11,037 events including 2 synthetic insertions). Before writing, DSH validation plus inbox replay passed (0 failures; final queues/claim empty, same as the original log). The original ~172 MB backup and a later intermediate repair copy remain under `%USERPROFILE%\.dsh\session-backups\`; the broken old trimmed copy backup was deleted on user request.

## 2.0.0 (2026-12-31): initial

- Keep a synthetic turn 1 (system prompt + latest compaction checkpoint on the cut surface) and the last N raw turns; renumber turns/seq and remap references.
- Back up the original, validate with DSH libraries, write checksummed Zstandard frames, replace atomically, reset the projection cache, write `trim-report.json`.

## Verification notes

- Original crash report from a real 1.5B project session: `FATAL ERROR: MarkCompactCollector: young object promotion failed Allocation failed - JavaScript heap out of memory` when opening a ~164 MB compressed / ~520 MB decompressed log with ~179.9k events / 2,434 turns.
- Dry-run sizes for that session (2026-12-31 snapshot): `--turns 15` → ~5.10 MB / 4,074 events; `--turns 20` → ~10.50 MB / ~10,970 events; `--turns 30` → ~13.18 MB / 14,365 events; all validated `VALID … persistence=OK`.
- Inbox re-trim of the same session (2.0.1): 11,037 events, `VALID … persistence=OK`, inbox replay 0 failures across 239 splices; final queue/claim empty.
- Plugin 1.0.0 handler test (before review fixes): preview and apply on a **copy** of a different, unrelated inactive session (`session-a1188afa-…`): 12.29 MB / 282 turns / 15,431 events → 3 turns / 159 events / ~0.10 MB; preview left the file unchanged; apply produced a verified backup + report; no live session was touched. Original real session hash unchanged.
- Plugin 1.0.1 handler tests (isolated test DSH_HOME, copied unrelated session): preview + apply succeeded with external-copy backup under `<copy>/session-trim-backups/`; live-open refusal, current-session refusal and fail-closed missing-service refusal all returned errors without modifying files or creating backups; `--turns 51` rejected; list command guidance verified.
- Actual GUI input rendering of `/trim-session` was not exercised against a live window to avoid disturbing the user's active session; the plugin row was installed via `plugin_manager` with `application: applied` and listed with `fiberPhase: active`.
