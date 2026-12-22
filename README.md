# llama-swappy

A minimal Go CLI that proxies OpenAI-compatible requests to llama.cpp
servers, starting the requested model on demand and unloading it after a
period of inactivity. Only one model is loaded at a time — a request for a
different model swaps the current one out.

Unlike the original llama-swap there is no UI and no GPU interaction:
llama-swappy only spawns the model command you give it and proxies HTTP.

## Build

```bash
go build -o llama-swappy.exe .
```

or use the helper scripts, which accept an optional output path:

- Windows: `build.ps1` (default output `llama-swappy.exe`), e.g.
  `.\build.ps1 -OutPath D:\some\dir\llama-swappy.exe`
- Linux: `build.sh` (default output `llama-swappy`), e.g. `./build.sh /some/dir/llama-swappy`

## Run

```bash
llama-swappy --config "$CONFIG_PATH" --listen 0.0.0.0:12380
```

Flags (only these two are supported, plus `--help`):

| flag | required | default | description |
|------|----------|---------|-------------|
| `--config` | yes | — | path to the YAML config file |
| `--listen` | no | `127.0.0.1:12380` | address to listen for OpenAI requests on |

Point any OpenAI-compatible client at `http://<listen-address>` and set the
`model` field to a model key from your config.

## Self-description endpoints

llama-swappy also serves its own metadata, for tools (e.g. the pi agent
provider extension) that want to configure models automatically:

```
GET /llama-swappy/info
```

```json
{
  "version": "1.19",
  "current": {
    "key": "qwen4-35b-a3b",
    "name": "Qwen4-35B-A3B",
    "secondsToUnload": 843
  },
  "poweroff": {
    "enabled": true,
    "idleSeconds": 3600,
    "status": "counting",
    "secondsLeft": 3521
  },
  "models": [
    {
      "key": "qwen4-35b-a3b",
      "name": "Qwen4-35B-A3B",
      "enabled": true,
      "contextSize": 262144,
      "slots": 1,
      "maxTokens": 262144,
      "reasoning": true,
      "input": ["text", "image"],
      "defaultReasoningEffort": "high",
      "reasoningEffortLevels": ["none", "low", "high", "xhigh"],
      "reasoningEffortRejected": ["minimal", "medium", "max"],
      "modelFile": "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    }
  ]
}
```

- `current` is `null` when no model is loaded; `secondsToUnload` is the
  remaining idle time before the model is unloaded.
- `poweroff` is always present (see "Idle poweroff"): `status` is
  `disabled` when the feature is off, `waiting`/`counting` while
  enabled (`secondsLeft` while counting, `note` explains the last
  blocked poweroff), `initiated` once the poweroff command ran, and
  `failed` (with `error`) when the command failed and counting stopped.
- Each model is reported with `enabled` — the optional per-model
  `enabled` config key, `true` when omitted (see "Config format").
- Per-model fields are derived at startup and after model reloads by parsing
  the model's run script (or the `cmd` line itself when there is no wrapper script):
  `contextSize` from `-c`/`--ctx-size` (last uncommented occurrence),
  `slots` from `-np`/`--parallel`, `reasoning` from `--reasoning`,
  `defaultReasoningEffort` from `--reasoning-effort` or
  `--chat-template-kwargs {"reasoning_effort": "..."}` (the effort
  level the server uses when a client does not request one), and
  `maxTokens` from an optional per-model `maxTokens` config value, else
  the script's `--max-tokens`, else `contextSize` (the whole per-request
  context; how much of it a response may use is left to the client,
  which reserves room for the prompt), and
  `modelFile` from the first `-m`/`--model` occurrence in the run
  script (or in the `cmd` line when there is no wrapper script):
  the value is resolved through the script's literal variable
  assignments (bash `VAR="..."`, PowerShell `$VAR = '...'`, recursively,
  with command substitutions left literal), and only the file name (the
  part after the last `/` or `\`) is reported, so it identifies the
  weights file regardless of where it lives. The first occurrence wins
  (later occurrences are ignored), and the field is omitted when the
  script declares no `-m`/`--model`, the value cannot be resolved (a
  variable the script never assigns), or the resolved value is empty.
  Because llama-server divides the total `-c` value equally among the
  parallel slots, `contextSize` is the per-request context (total
  divided by `slots`); without `-np` llama-server's own default applies
  (single slot on older builds, auto on newer ones). `input` lists the
  modalities the model accepts: `["text"]`, plus `"image"` when the
  run script declares an image reader — llama-server's `-mm`/`--mmproj`
  (an mmproj file) or a runner's `--vision` (Strata: bare, a device
  name, or on/off). Fields that could not be derived
  (script missing, not a text file, flag absent) are omitted.
- `reasoningEffortLevels` and `reasoningEffortRejected` are the chat
  template's reasoning-effort capabilities: the effort values the
  template renders distinctly (`none` disables thinking) and the ones
  it raises on (llama-server answers requests naming them with 400).
  A run script can declare both lists statically with the
  `--llama-swappy-reasoning-effort-levels` /
  `--llama-swappy-reasoning-effort-rejected` pseudo-flags (see "Metadata
  hints in run scripts"); script-declared lists take precedence over
  the probe. Otherwise the lists are probed from the loaded model's
  `/props` endpoint right after
  a load (recent llama.cpp builds report `chat_template_caps` there)
  and cached in the OS cache dir, so clients can see them before the
  model is loaded again: `%LOCALAPPDATA%\llama-swappy\caps.json` on
  Windows, `~/.cache/llama-swappy/caps.json` on Linux. The cache entry
  is bound to a hash of the model's `cmd` and is overwritten on every
  successful probe. Engines without the endpoint (e.g. Strata) and
  older llama.cpp builds are a normal outcome, not an error: the probe
  is capped at 3s and its failure is logged at debug level only, so
  the model loads and serves normally and `/llama-swappy/info` simply
  omits the fields. `LLAMA_SWAPPY_CAPS_FILE` overrides the cache file
  location.
- `GET /v1/models` returns the standard OpenAI model list with the
  enabled model keys (models set to `enabled: false` are hidden).
- `POST /llama-swappy/unload` unloads the currently loaded model
  immediately, without stopping the proxy (the next request restarts the
  model). The response reports which model was stopped:

  ```json
  {"unloaded": "qwen3.8-27b"}
  ```

  `unloaded` is `null` when no model was loaded. Handy to free VRAM on
  demand, e.g. `curl -X POST http://127.0.0.1:12380/llama-swappy/unload`.
- `POST /llama-swappy/reload` manually reloads the config file through the
  same path used by automatic file watching. It works even with
  `reload.enabled: false`. A valid file returns `{"reloaded":true}`; broken
  YAML or a validation error returns HTTP 400 with `reloaded:false` and an
  `error`, leaving the last good configuration active. Only model definitions
  are replaced; restart-only settings remain unchanged.
- `POST /llama-swappy/reset` resets the idle poweroff counter to the
  state it has just after a startup: any countdown is cancelled, the
  counter is disarmed (it arms again on the next model load and counts
  after the next load+unload cycle) and a note or an error from a
  blocked/failed poweroff is cleared — a `failed` counter recovers.
  The response reports the state before and after the reset:

  ```json
  {"enabled": true, "previous": "counting", "status": "waiting"}
  ```

  When the poweroff feature is disabled it answers `{"enabled": false}`
  (the same pattern `/llama-swappy/monitor` uses, so consumers can tell
  "disabled" from "old server without the endpoint"). A reset in the
  `initiated` state is a no-op (the machine is already going down).
  e.g. `curl -X POST http://127.0.0.1:12380/llama-swappy/reset`.

## Hardware monitoring (optional)

An optional heartbeat sampler modeled after the strata-monitor box
heartbeat monitors 0-N GPUs, the CPU, RAM
and all disk devices, and (when a `logDir` is configured) writes one
JSONL line per sample plus `model_loaded`/`model_unloaded` records to
`monitor-YYYY-MM-DD.jsonl` — so the hardware timeline and the model
timeline share one file that survives crashes (every line is synced to
disk). It is fully opt-in: without an enabled `monitor` section in the
config no hardware is accessed at all.

```yaml
monitor:
  enabled: true
  logDir: /var/log/llama-swappy   # optional; no logs without it
  interval: 5s                    # default 5s
  retentionDays: 7                # default 7
```

Per platform, the data sources are the cheap ones: NVML
(`nvml.dll`/`libnvidia-ml`, loaded lazily — never touched without an
NVIDIA driver, never touched at all when monitoring is disabled) for
NVIDIA GPUs on Windows, and plain sysfs reads for AMD GPUs on Linux
(the amdgpu driver publishes temperatures, fan, power, utilization,
VRAM and DPM clocks as files — no process is spawned and the
multi-query `amd-smi` interface is deliberately never used). CPU
utilization comes from the kernel CPU-time counters, RAM from the
OS memory status. Disk temperature and throughput come from the
kernel disk interfaces without privileges on either platform: on Linux
from `/proc/diskstats` plus the hwmon sensors (the `nvme` composite for
NVMe, the `drivetemp` module for SATA — autoload via
`/etc/modules-load.d/drivetemp.conf`; without the module the SATA disks
are still listed, only their temperature is omitted), on Windows from
the storage stack's read-only property ioctls (no elevation needed,
NVMe and SATA alike). Values a platform or driver does not offer are
simply omitted (e.g. CPU temperature on Windows).

```GET /llama-swappy/monitor``` answers (always registered — with
monitoring disabled it returns `200` with `{"enabled":false,
"reason":"..."}`, so consumers can tell "monitoring off" from "old
app without the endpoint"):

```json
{
  "enabled": true,
  "now": { "ts": "...", "gpus": [...], "cpu": {...}, "ram": {...},
           "disks": [...], "model": "idle" },
  "avgMinute": { ... },
  "maxDay": { ... },
  "maxWeek": { ... },
  "fanDay": [ { "index": 1, "id": "3f70...", "switches": 47,
               "fanOnSeconds": 14320.5 } ],
  "fanWeek": [ ... ],
  "historyAvailable": true
}
```

`now` is the newest sample, `avgMinute` the average over the last
minute (in memory), `maxDay`/`maxWeek` the maxima over today's log
file and the last seven files (omitted when logging is not
configured). GPU samples are paired by their stable identity — the
GPU serial/UUID where the platform provides one, else the index (old
logs without IDs still pair by index among themselves), disk samples
by name — so 0-N devices are tracked individually even across DRM
renumbering. Fields: per GPU — temperature(s), utilization %, VRAM
used/total MiB, power W, fan (rpm on AMD, % on AMD and NVIDIA),
fanRpmDelta (|Δrpm| against the previous sample — the fan-sweep
witness; averaged over the minute and maximized over the
day/week like any field), core/memory clock current/max MHz (the pair
is the throttle witness); CPU — model name, utilization %, temperature; RAM —
used/total and swap used/total MiB; per disk — `kind` (nvme/sata/
unknown), product `model`, temperature, `rotational` (HDD vs SSD,
where the platform knows) and read/write B/s. The CPU and disk names
are stable device properties (the CPU model is read once and cached).

`fanDay`/`fanWeek` are the read-time fan statistics per GPU over the
same windows (never written to the log): `switches` counts the
0 ↔ nonzero rpm transitions between consecutive samples — the fan
start/stop cycling, a canary number that should stay in the tens per
day, not the hundreds — and `fanOnSeconds` is the time-weighted
spinning time. A monitor downtime is never counted as a fan event
(samples further apart than three intervals do not pair), and a
missing tachometer reading never fabricates a delta, a switch or
spinning time. Only GPUs that reported a tachometer at least once get
a row, so machines without an rpm query (NVML) have no fan stats.

A probe failure never stops the sampler — the affected field is
omitted for that sample, and a permanently unavailable value is
logged once, not once per sample. Besides samples and
`model_loaded`/`model_unloaded`, the JSONL log holds one `app_started`
record (with the version), one `poweroff_initiated` /
`poweroff_failed` record per executed/failed poweroff command, and one
`poweroff_reset` record per `POST /llama-swappy/reset`, when the idle
poweroff is enabled.

## Idle poweroff (optional)

An optional idle poweroff: after the last loaded model is unloaded and
no model is loaded for `idleSeconds`, llama-swappy checks that it is
safe to power off (no active sessions) and powers the system off. It
is fully opt-in:
without an enabled `poweroff` section the system is never powered off.

```yaml
poweroff:
  enabled: true
  idleSeconds: 3600          # required when enabled; no default
  command: "/usr/bin/systemctl poweroff"  # default on Linux; required on other platforms
```

Behavior:

- The countdown starts only after the **first model load and its
  subsequent unload**: an app that served no model yet never counts
toward a poweroff. Every later unload (idle TTL, swap-out, manual,
  crash) restarts the full countdown; any new model load cancels it.
- `POST /llama-swappy/reset` (see "Self-description endpoints") returns
  the counter to the just-started state at any time: countdown
  cancelled, disarmed (it arms again on the next model load), note and
  error cleared — including recovering a `failed` counter. Only the
  `initiated` state is left untouched.
- When the countdown expires, the safety check runs **once**: on Linux
  the system is not safe to power off while any `sshd` (ssh session),
  `screen` or `tmux` process exists. An unsafe system restarts the
  full countdown (and the reason is visible as `note` in
  `/llama-swappy/info` and in the stderr log); on other platforms the
  check always passes (an explicit `command` there is trusted as-is).
- A safe system runs the `command` **as the llama-swappy user**
  (split on whitespace, double
  quotes honored, no shell). A successful run is logged and the state
  becomes `initiated` (the machine goes down; the log line
  `poweroff: command executed, system should be shutting down` is the
  last one). A failed run **stops counting permanently** until the
  next application start, with the error in the stderr log,
  `/llama-swappy/info` (`status: "failed"` + `error`) and the monitor
  JSONL log. Note: on a systemd machine, a plain (non-root) user's
  `systemctl poweroff` is polkit-gated and fails with
  `Interactive authentication required` unless authorized (run
  llama-swappy as root, use a `sudo`-style command, or add a polkit
  rule) — the failure is then safely recorded, not retried.

All poweroff activity is also in the normal stderr log (journalctl)
alongside the startup, load/unload and proxy lines.

## Config backup (optional)

An optional config backup: at startup and after model-changing reloads,
llama-swappy mirrors the config file and every launch script referenced by a
model's `cmd` into a per-machine directory, so you can keep (e.g. in a git repository) the
live configs of many machines and inspect another machine's launch setup
from anywhere. It is fully opt-in: without an enabled `backup` section
nothing is written and the backup directory is never touched.

```yaml
backup:
  enabled: true
  dir: D:\Configs\llama-swappy   # required when enabled; absolute path
  machineName: workpc            # optional; derived from host name + OS if omitted
```

- The files are kept under `<dir>/<machineName>/`; both directories are
  created if missing. `machineName` is optional — when omitted it is
  derived from the host name and OS (e.g. `workpc_linux`), on both
  Windows and Linux.
- The backed-up set is the config file itself plus every wrapper launch
  script referenced by a model's `cmd` (the `.sh`/`.bash`/`.ps1`/`.bat`/
  `.cmd` token); relative script paths are resolved against the config
  file's directory. Each file is stored under its base name.
- At startup, and after a reload that changes model definitions, the machine
  directory is reconciled against the current files: new files are copied in,
  changed files are overwritten, and files no longer referenced are deleted.
  Reload backups use the backup settings captured at startup; backup-setting
  edits require a restart. If anything changed, a dated entry listing the
  changes is appended to `CHANGELOG.txt` in the machine directory and the
  update is logged to the stderr log; if nothing changed, nothing happens.
- Backup is best-effort: a failure (missing or unreadable file, unwritable
  directory, ...) is logged as a warning and never prevents the app from
  starting or completing a reload.

## Native llama-server endpoints (`/llama/...`)

A small set of native llama-server endpoints is exposed under the
`/llama` prefix; the proxy strips the prefix and forwards the request to
the requested model's llama-server. These are tokenizer/template
helpers: they never run prefill or decode. The `model` field in the
request body still selects the model (and starts or swaps it in, like
any other request):

```
POST /llama/tokenize    {"model": "qwen3.8-27b", "content": "Hello", "add_special": true}
POST /llama/detokenize  {"model": "qwen3.8-27b", "tokens": [9707, 615]}
POST /llama/apply-template  {"model": "qwen3.8-27b", "messages": [...]}
```

Anything else under `/llama/` is rejected with 404. Because the exposed
endpoints are whitelisted in the proxy itself, a fronting reverse proxy
(e.g. nginx) only needs one stable rule to expose them:

```nginx
location ~ ^/(v1|llama-swappy|llama)/ {
    proxy_pass http://127.0.0.1:12380;
    ...
}
```

## Config format

```yaml
# Unload the model after 900 seconds without requests
globalTTL: 900

# Port the active model's llama-server listens on (${PORT} is substituted)
startPort: 12390

# Reload model definitions when this file changes (default: true).
# Other sections and this setting require a restart.
reload:
  enabled: true

# Optional hardware monitoring (see "Hardware monitoring")
monitor:
  enabled: true
  logDir: /var/log/llama-swappy
  interval: 5s
  retentionDays: 7

# Optional idle poweroff (see "Idle poweroff")
poweroff:
  enabled: true
  idleSeconds: 3600
  # command: "/usr/bin/systemctl poweroff"   # default on Linux

# Optional per-machine config backup (see "Config backup")
backup:
  enabled: true
  dir: /home/you/configs/llama-swappy   # required; absolute path
  # machineName: workpc                 # optional; derived if omitted

models:
  qwen3.8-27b:
    name: "Qwen3.8-27B"
    cmd: env PORT=${PORT} /home/yury/run_qwen3.8_27b.sh
    proxy: http://127.0.0.1:${PORT}
    # Optional readiness timeout for this model (default: 5m)
    loadTimeout: 10m
    # enabled: false   # optional; keeps the model configured but never
                      # loadable (requests get 403, /v1/models hides it)
```

`globalTTL`, `startPort`, `models` (with per-model `name`, `cmd`,
`proxy` and optional `loadTimeout`, `maxTokens` and `enabled`), the optional
`reload`, `monitor`, `poweroff` and `backup` sections are supported. Automatic reload
is enabled by default; set `reload.enabled: false` to disable file watching.
The manual `POST /llama-swappy/reload` endpoint remains available either way.
`${PORT}` in `proxy` is always replaced with `startPort` — the single active model always uses that port.

`loadTimeout` is an optional per-model Go duration string (for example
`30s`, `10m`, or `1h`). It controls how long llama-swappy waits for that
model's `/health` endpoint to become ready; omitted values retain the
5-minute default. The value must be greater than zero. It applies to each
start and automatic retry, and reload changes affect the next start while
an already-loaded model keeps its load-time snapshot.

A model's `enabled` key is optional and defaults to `true`: an omitted
key (or `enabled: true`) means the model is usable, while
`enabled: false` keeps the model in the config (its metadata is still
parsed and reported as `"enabled": false` in `/llama-swappy/info`) but
never lets it load — requests naming it are rejected with
403 `"model <key> is disabled"` and it is hidden from
`GET /v1/models`. A config where every model is disabled is still
valid: the app starts, serves the endpoints and loads nothing.

### Run scripts on Unix (bash)

On Unix `cmd` runs the script directly (no shell). The port reaches
llama-server either through the environment or as an argument — both work:

```yaml
cmd: env PORT=${PORT} /home/you/run_qwen3.8-27b.sh   # port in the environment
cmd: /home/you/run_qwen3.8-27b.sh ${PORT}           # port as an argument
```

```bash
# first positional argument, else the PORT environment variable, else a default
PORT="${1:-${PORT:-12380}}"
...
# last line of the script
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
```

Use `exec` for the final command. Without it the shell stays
llama-swappy's direct child and the server is a *grandchild*: on stop the
shell dies at the first SIGTERM while the server it spawned keeps running,
so llama-swappy has to escalate on the whole process group instead of on the
process it started, and a wrapper that outlives its own signal is also
reported as `model exited unexpectedly` because the crash watcher only sees
the shell. With `exec` the server replaces the shell and becomes exactly the
process llama-swappy started, watched and signals.

Templates and live configs live per machine in `example/<machine>/`
(e.g. `example/ykapoyko-srv_linux/`, `example/YKAPOYKO-WS_windows/`,
`example/DESKTOP-7BKBA4E_windows/`): `llama-swap-config.yaml`, the
`run_*` scripts it references, and the `llama-swap-config.yaml` that
shows how to reference them.

### Running under systemd (Linux)

llama-swappy starts *and stops* the model itself, so systemd must not signal
it too. With the default `KillMode=control-group`, `systemctl stop/restart`
sends SIGTERM to every process of the unit — including llama-server — while
llama-swappy is stopping the same process. llama-server then takes two
interrupts, and llama.cpp's second-interrupt path calls `exit()` from the
signal handler while the GPU teardown is still running, which can deadlock
the process; the unit stays in `final-sigterm` until `TimeoutStopSec`
expires and is reported as `Failed with result 'timeout'`.

```ini
[Service]
Type=simple
User=<you>
ExecStart=/path/to/llama-swappy --config /path/to/llama-swap-config.yaml --listen 127.0.0.1:12380
Restart=on-failure
RestartSec=10
# Only llama-swappy is signalled; it stops the model itself (SIGTERM to the
# model's process group, SIGKILL after a 10s grace).
KillMode=mixed
# Bounds the worst case: SIGKILL whatever is left at the timeout.
TimeoutStopSec=30
```

After changing a unit file run `systemctl daemon-reload` — a plain
`restart` does not re-read it.

### Run scripts on Windows (PowerShell)

`cmd` is executed as a plain command line without a shell. On Windows use a
PowerShell wrapper script that takes the port as a parameter:

```yaml
cmd: powershell -NoProfile -ExecutionPolicy Bypass -File C:\run\run_qwen3.8-27b.ps1 -Port ${PORT}
```

The script declares `param([int]$Port = 12380)` and receives llama-swappy's
assigned port as `-Port`; see a `run_*.ps1` in `example/YKAPOYKO-WS_windows/` for the template
(it also shows the `--reasoning-effort` / `--chat-template-kwargs` flags
llama-swappy parses for `defaultReasoningEffort`).
Do not hardcode the port in the script: it collides with the port
llama-swappy itself listens on and prevents models from sharing `startPort`.

### Metadata hints in run scripts

llama-swappy derives `contextSize`, `slots`, `reasoning`, `maxTokens`,
`defaultReasoningEffort` and whether the model reads images (`input`) for
`/llama-swappy/info` by tokenizing every uncommented line of the run script.
When the real flags are hidden inside another tool's config (e.g. a runner
that stores `-c`/`-np` in its own data directory), declare them with a no-op
line that the shell ignores but llama-swappy parses:

```bash
# bash: ':' is a no-op command that ignores its arguments
: -c 115000 -np 1
```

```powershell
# powershell: a stub function collects all arguments without binding
function llama-swappy-metadata {}
llama-swappy-metadata -c 115000 -np 1
```

Keep these values in sync with what the runner actually uses — they are
declarations, not settings. Flag values in such hint lines must be literal
values (numbers, the `--vision` flag, the model file path); anything the
real script also sets explicitly is overridden by the last uncommented
occurrence in the script — except `-m`/`--model`, where the FIRST
occurrence wins (it is the weights file declaration). A hint line can
also declare the weights file when the runner's config hides the model
path, e.g. `llama-swappy-metadata -m "/path/to/model-UD-Q4_K_XL.gguf"`
(or `-m "$MODEL_PATH"` with the variable assigned in the script): the
value is resolved through the script's literal variable assignments and
only the file name (without the path) is reported as `modelFile`. A hint
line can also declare an image reader when the real flag lives in the
runner's own config, e.g. `llama-swappy-metadata --vision` for Strata or
`llama-swappy-metadata -mm "$MMPROJ"` for llama-server.

Runners without a `/props`-style capability report (e.g. Strata) can
declare the thinking-mode lists the same way, with the llama-swappy
pseudo-flags (not engine flags):

```bash
: --llama-swappy-reasoning-effort-levels low,high,xhigh
: --llama-swappy-reasoning-effort-rejected minimal,medium,max
```

Levels are the known set `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`,
comma- or space-separated; unknown tokens are dropped with a warning and
the declaration order is kept (list them lowest to highest). The lists
are reported as `reasoningEffortLevels` / `reasoningEffortRejected` and
take precedence over the probed caps (see above); see
`example/ykapoyko-srv_linux/run_qwen4-35b-a3b.sh` (Strata) and
`example/ykapoyko-srv_linux/run_inkling-2-mini.sh` (Maya) for complete
examples.

## Behavior

- **Start**: on a request for a model that is not loaded, the current model
  (if any) is stopped, the new model's `cmd` is spawned, and the app polls
  `<proxy>/health` until it is ready (timeout: the model's `loadTimeout`,
  defaulting to 5 minutes). If the process
  exits during the wait (e.g. it failed to load), the start fails
  immediately instead of burning the timeout; the request gets a 503, and
  the start is scheduled for an automatic retry (see below). A request
  naming a model configured with `enabled: false` is rejected with
  403 `"model <key> is disabled"` before anything starts.
- **Config reload**: with `reload.enabled` (the default), fsnotify watches the
  config file. Valid model changes are applied without restarting the proxy;
  invalid files are ignored with a warning. An already-loaded model keeps its
  load-time YAML and parsed-script snapshot until it unloads, then the next
  start uses the new definition. Per-model `loadTimeout` changes apply to
  the next start and automatic retries. `globalTTL`, `startPort`, `monitor`,
  `poweroff`, `backup`, and `reload.enabled` changes require restart.
  `POST /llama-swappy/reload` invokes the same reload manually.
- **Proxy**: the request is reverse-proxied to the model's `proxy` URL and
  streamed back.
- **Idle unload**: if no requests arrive for `globalTTL` seconds, the model
  is stopped (on Unix: SIGTERM to its whole process group, escalating to
  SIGKILL after a 10s grace; on Windows: the whole process tree is
  terminated via a job object).
- **Idle poweroff**: with an enabled `poweroff` section, `idleSeconds`
  after the last unload (and no model loaded) the system is checked for
  active sessions (Linux: sshd/screen/tmux) and powered off — see
  "Idle poweroff".
- **Crash recovery / failed-start retry**: if the model process exits
  unexpectedly (e.g. segfault), or a start fails (spawn error, exit or
  timeout during readiness), the model is cleared and auto-restarted
  after 10 seconds — or immediately on the next request in the meantime.
  The retry delay doubles with each consecutive failure (10s → 20s → 40s
  → ... capped at 2 minutes), so transient start failures — e.g. a GPU
  driver that releases the previous model's memory asynchronously —
  self-heal over minutes. Auto-retry is suppressed after 5 consecutive
  failures that never served a 2xx response; any subsequent request
  starts the model and begins a fresh failure streak.
- **Output**: the model process's stdout/stderr go to llama-swappy's
  stdout; llama-swappy's own logs go to stderr.
- **Shutdown**: Ctrl+C (or SIGTERM) stops the server and unloads any loaded
  model — SIGTERM to the model's process group, SIGKILL after a 10s grace.

## Limitations

- On Unix, unloading sends SIGTERM to the model's whole process group and
  then waits for the *group* to drain (10s), not just for the direct child:
  a wrapper script without `exec` can exit on the first signal while the
  server it spawned is still finishing (or hanging in) its own shutdown, and
  only the group covers that case. Anything still alive after the grace is
  SIGKILLed, with a bounded (5s) wait for it to disappear — an unkillable
  process then fails the unload with a warning instead of blocking forever.
  On Windows the whole tree is terminated through a kill-on-close job
  object: everything the direct child spawns joins the job, and the
  tree also dies if llama-swappy itself exits without unloading. What
  is *not* stopped is a grandchild that deliberately escapes — one that
  leaves the process group (e.g. via `setsid` or daemonizing) on Unix,
  or breaks out of the job (`CREATE_BREAKAWAY_FROM_JOB`) on Windows.
- Requests arrive at the proxy URL, not the model port; port conflicts with
  other services on `startPort` are not detected ahead of time.
- If an upstream failure happens after the response has already started
  streaming, the client sees a truncated response (the status code can no
  longer be rewritten).

## Tests

```bash
go test ./...
```

Besides unit tests, the suite includes integration tests that build a
fake "llama-server" with the local go toolchain and exercise the real
process spawning, stdout capture, idle unload — including a wrapper
script that spawns the server as a grandchild (Unix only) — and the
full config -> proxy pipeline over a real HTTP listener, including the
self-description endpoints with real run-script fixtures.
On Windows the Unix-only end-to-end test is re-run inside the default
WSL distro (needs a modern Go toolchain in `$HOME/sdk/go`; skipped if
unavailable).

The monitor backends additionally have opt-in hardware tests, skipped
unless `LLAMA_SWAPPY_E2E=1` is set, so the normal suite stays hermetic:

```bash
# Windows (NVIDIA/NVML, CPU/RAM, disks) or Linux/WSL (proc, sysfs, disks):
LLAMA_SWAPPY_E2E=1 go test ./internal/monitor -run E2E -v
```

The poweroff e2e tests are the same (real `/proc` safety check with a
tmux session; the full flow with a reduced 5s timer and the **real
poweroff command** — run it deliberately, the machine/WSL VM goes down
and no `PASS` line comes back):

```bash
# Linux/WSL only:
LLAMA_SWAPPY_E2E=1 go test ./internal/poweroff -run E2E -v
```

On WSL2 the shutdown affects the WSL VM only, never the Windows host.
