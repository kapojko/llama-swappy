# Long-prefill waits: server-side progress / liveness + pi timeout

Status: analysis, decisions taken (see "Decisions" at the bottom).
Incident date: 2026-12-22. Workaround applied: `"httpIdleTimeoutMs": 900000`
in `~/.pi/agent/settings.json`.

Order of work: **server side first** (llama-swappy); the client
(`pi-llama-swappy`) follows and depends on what the server ends up exposing.

## Problem

Resuming a long pi session against a cold local model fails with a client-side
timeout, even though the server is healthy and making progress.

Environment: remote node `ykapoyko-srv`, single node, llama-swappy → Strata
engine `strata-nemochonk` (0.1.90), model `nemochonk-nano-95b-a7b-preview`,
`--ctx 262144 --kv q8_0 --mtp 1 --mtp-depth 2`, 50.2 % of experts in VRAM
(7453/14848 slots), 31.05 GiB of experts in host RAM.

Trigger: session at 87.1 % of the 262 144 context ≈ **228 000 prompt tokens**,
model unloaded (cold).

Symptom in pi:

```
Error: Request timed out.: The operation was aborted. (20)
```

`(20)` is a DOMException AbortError code — pi aborting its own fetch. In the
llama-swappy journal the matching lines are `proxying request` followed by
`upstream error ... err="context canceled"`, i.e. the proxy echoing the client
disconnect. No engine error is involved.

### Timeline (MSK, 2026-12-22)

| # | request sent | aborted | duration | what happened |
|---|---|---|---|---|
| 1 | ~17:32:59 | 17:37:59 | 300 s | pi timeout; model load ~135 s (ready 17:35:16) + ~163 s of prefill |
| 2 | 17:38:02 | 17:43:01 | 299 s | pi retry after 3 s (`retry.baseDelayMs` 2000); model warm, pure prefill |
| 3 | 17:43:06 | 17:43:55 | 49 s | user pressed Esc (2nd retry, 5 s backoff) |
| 4 | 17:49:47 | — | — | user re-sent the same message after `/reload`; reply started after ~1–1.5 min |

### Root cause

pi's defaults: `httpIdleTimeoutMs` = `300000` (HTTP header and body idle
timeout) and `retry.provider.timeoutMs`, which defaults to `httpIdleTimeoutMs`
— so 300 s for both. pi's agent-level retry re-issues the whole turn
(`retry.maxRetries` 3, `retry.provider.maxRetries` 0).

Cost of the request before the first token:

- cold model load: 125–135 s (measured, run script header);
- prefill: 478 t/s @222k measured → 228 000 / 478 ≈ **477 s ≈ 8 min**
  (bench numbers in `run_nemochonk-nano-95b-a7b-preview_strata.sh`).

So ~10.5 min cold / ~8 min warm before the first byte, against a 5 min
silence limit. The engine (and the OpenAI-compatible server in general) emits
nothing while prefilling, so pi's "idle HTTP" rule fires on a perfectly
healthy request.

Why the timeout's implied remedy (retry) does not apply here: one node, one
engine, one sequence slot. llama-swappy is either healthy or dead, and a dead
server surfaces immediately as connection refused/reset, not as 5 min of
silence. A retry hits the same process and re-sends the same 228 k-token
prompt; there is nothing to fail over to.

### Related finding: prefix cache retention

The engine keeps the KV of the prompt across aborted requests (single sequence
slot + prefix reuse):

- cancelling stops the work immediately — at 17:45:58, ~2 min after the Esc at
  17:43:55, the engine was at 0 % CPU and both GPUs idle at 26 MHz / 7 W;
- the three aborted attempts were not wasted: 163 + 299 + 49 = 511 s of
  prefill ≈ 244 k tokens at ~478 t/s ≈ the full prompt, which is why the
  resend at 17:49:47 only needed the missing tail and answered quickly.

Consequences: retries accumulate progress **only** while the prompt prefix and
the loaded model stay the same. Any change early in the prompt (system
prompt, tool list, thinking level) or a llama-swappy idle-unload discards the
cache and the whole 8 min is paid again.

### Liveness evidence available today (no engine cooperation)

llama-swappy's own monitor heartbeat (`~/log/llama-swappy/monitor-*.jsonl`,
`GET /llama-swappy/monitor`) separates "working" from "dead/idle" cleanly:

- during prefill: GPU0 88 %, GPU1 24 %, process CPU 2630 %, 26 worker threads
  at 100 %;
- after abort: GPU 1 %, clocks 26 MHz, power 7 W, process CPU 0 %.

## Goal

Make long-prefill waits survivable and honest:

- never abort a request while the server is demonstrably working;
- no blind spinner: show elapsed time and what the server is doing, ideally
  real progress;
- Esc stays the user's way out at any moment;
- keep a timeout only as a safety net for genuinely stuck requests (engine
  wedged, request dropped, half-open socket).

## 1. How do llama.cpp, Strata and Maya reply after prefill starts?

For each engine — `llama-server`, Strata's `strata` / `strata-nemochonk` HTTP
server (`--port`), `~/project-maya`:

- a) Are HTTP response headers sent immediately on request accept, or only
  after prefill completes? (Decides whether pi's "header idle" or "body idle"
  clock fires, and which hook is "first byte".)
- b) Does the SSE stream carry keepalive comments / empty events during
  prefill?
- c) Non-stream mode: nothing at all until the end?
- d) What is logged during prefill (lines, rate, stability of format)?
- e) Any control/status surface that reports busy/prefill while a request is
  in flight (`/health`, `/props`, `/metrics`, `/slots`, anything in
  Strata/Maya)? Check the engines' sources, not guesses.
- f) Cancellation: does the engine abandon prefill on client disconnect, and
  keep KV (already observed: yes for Strata).

Method: reproduce with small (~30–60 k tokens) prompts or a reduced-ctx /
small-model setup (the 8-min version is not needed), `curl -N` while
timestamping headers vs first byte, and read the server handlers in each
engine's source. Keep runs short (AGENTS.md: ≤5 min without approval) and
watch GPU temps via `~/log/llama-swappy/`.

### 1.1 Is prefill status obtainable? (native or dirty)

- Check for a structured progress source (SSE event, metrics endpoint,
  admin/status call). Expectation is "unlikely", verify per engine.
- Fallback: parse engine stdout/stderr for prefill progress lines (output
  already flows through llama-swappy). Dirty: per-engine dialects, formatting
  churn, buffering, progress may be chunk-granular. Value: can turn a blind
  clock into a real ETA.
- Alternative needing no engine cooperation: derive phase and liveness from
  llama-swappy's own observations (request accepted / model ready / upstream
  first byte / bytes relayed / upstream cancel) plus the existing monitor
  heartbeat. Evaluate whether that is "good enough" UX without log parsing.

## 2. Health monitoring on the server side

### 2.1 If 1 yields something solid

Expose per-request state through llama-swappy: phase
(`loading` / `prefilling` / `decoding`), progress (tokens done/total or %),
ETA if derivable, time since last upstream byte, model key. Surface it in a
new endpoint (or extend `GET /llama-swappy/info`). Then pi can show real
progress — a large UX win for local models with long prefill.

### 2.2 Last resort (always available)

Monitor `/llama-swappy/info`: server reachable, expected model loaded, so the
request is supposed to be serviced. Combine with the monitor heartbeat:

- reachable + GPU/CPU busy → alive, keep waiting;
- unreachable, or model swapped/unloaded, or alive-but-idle for N s while a
  request is outstanding → treat as wedged and report precisely;
- hard cap (estimate × 2 or absolute) as backstop even on the alive branch.

What llama-swappy already knows without engine changes: request accepted
time, model load in progress (loads happen inside the proxied request),
upstream first-byte time, bytes relayed, upstream error/cancel. That is
enough to distinguish `loading` / `waiting for first byte` / `streaming`
with no engine cooperation.

## 3. Pi side

### 3.1 Timeout for llama-swappy-provided models

pi has no per-model or per-request timeout (`httpIdleTimeoutMs`,
`retry.provider.timeoutMs` are global settings, read at startup). Candidate
seams (final choice during implementation):

- (a) the extension wraps the provider via the object form of
  `registerProvider` (`stream` / `streamSimple`) and composes its own
  AbortSignal: user Esc ∪ watchdog (dead detected) ∪ hard cap. Requires
  `httpIdleTimeoutMs` to be large or `disabled` so pi's timer never wins;
- (b) global generous setting only, extension-limited to UX (no watchdog);
- (c) per-model budget from model metadata: llama-swappy already parses
  run-script comments (`internal/inspect`, e.g.
  `--llama-swappy-reasoning-effort-levels`) and publishes them through
  `/llama-swappy/info`; hints like `prefill-tps` / `load-seconds` could feed
  the budget/ETA without user configuration.

Desired UX (agreed): nothing for the first 30 s, then a ticking elapsed clock
plus progress when available; an unobtrusive warning once the wait exceeds
5 min; Esc always available and the only user-initiated abort. Best case (if
1.1 works): real prefill progress instead of a blind clock.

The timeout seam itself (wrap the provider stream vs. global setting vs.
per-model hint budget) is decided during implementation, after the server
side answers what data is actually on offer. pi's automatic retry stays at
its defaults once the effective timeout for local models is raised; precise
abort reasons are still wanted instead of a generic "timed out".

## Additional items (not in the original outline)

- **Model-load phase as its own state.** llama-swappy knows it is loading a
  cold model (and how long the previous loads took); pi could show
  "loading model, ~2 min" instead of folding it into the same silence.
- **Per-model hints.** Reuse the existing run-script comment mechanism for
  `prefill-tps` / `load-seconds` so estimates need no new user config.
- **Interaction with idle-unload (prefix cache).** Unloading the model
  discards a 228 k-token prefix that took 8 min to build. Decided: leave the
  unload policy as is (see Decisions, item 6).
- **Watchdog thresholds.** Polling interval, how many consecutive idle
  seconds while a request is outstanding count as "wedged", hard cap value,
  and the error taxonomy (dead / swapped / alive-but-idle / cap).
- **Back-compat.** `pi-llama-swappy` supports llama-swappy ≥ 1.2 and engines
  without `/props`; new endpoints/fields must degrade gracefully (version-gated
  like existing features).
- **Cheap reproduction and tests.** Reduced-ctx or small model for Strata;
  a fake server with a configurable "slow prefill" delay in
  `internal/testutil` for llama-swappy tests (same pattern as
  `-crash-after` in TODO_CRASH_CATCH.md); extension tests with a fake
  `/llama-swappy/info` + `/monitor`.
- **Docs.** llama-swappy README + `docs/CODE.md` if the server changes;
  `pi-llama-swappy` README for the new behaviour/timeout knob.

## Decisions (answered 2026-12-22)

1. **Scope and order** — server side first (llama-swappy). The client side
   (`pi-llama-swappy`) is implemented afterwards and depends on what the
   server exposes. Task 1 (engine reply/pick-up analysis) feeds the server
   work; 2.2 is the guaranteed fallback if 2.1 finds nothing.
2. **pi timeout mechanism** — decided during implementation, once the server
   side shows what data is available (candidates: wrap provider stream via
   `registerProvider`, global setting, per-model hint budget).
3. **UX granularity** — nothing for the first 30 s; then ticking elapsed
   clock + progress if available; warning after 5 min; Esc is the only
   user-initiated abort.
4. **Log parsing** — judged by comparing real engine output patterns. If the
   progress lines are structured and simple, a fail-safe parser may be used
   with a safe fallback to "no progress info". If the patterns are weird or
   fragile, log parsing is rejected and liveness stays monitor-based (2.2).
5. **Auto-retry** — leave pi defaults (`retry.maxRetries` 3) once the actual
   timeout for local models is increased. (Precise abort reasons still
   desired; keep the retry noise acceptable.)
6. **Idle-unload vs prefix cache** — leave as is. An unload discards the
   cached prefix; the next cold start pays the full prefill again.
7. **Open (implementation-time)**: watchdog policy values (idle seconds to
   declare wedged, hard cap, behaviour on model swap/unload mid-request) and
   back-compat shape — to be fixed while implementing the server side.
