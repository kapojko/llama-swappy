# run_qwen4-35b-a3b_strata.ps1 — Strata launcher for llama-swappy (RTX 3090 Ti, Qwen4-35B-A3B UD-Q4_K_XL)
#
# Engine: Strata v0.2.34, signed component "strata-q4-lite" 0.1.84 (windows-x86_64-cuda-cuda13,
#   C:\Users\yuryk\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.84-windows-x86_64-cuda-cuda13).
#   Strata's own quantisation of Qwen4 has three builds (Compact/Balanced/Ultra .strata); the Unsloth
#   UD GGUF builds run on the same qwen4exp shape engine. Single card only: gpu 1 = the 3090 Ti as
#   nvidia-smi numbers it (the 5060 is never touched by the text model).
#
# Model: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL (HF rev 252c8a4e, 2026-12-07), arch qwen4exp (q4_lite):
#   C:\Models\unsloth--Qwen4-35B-A3B-GGUF\UD-Q4_K_XL\#     Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf  24,719,106,144 B  sha256 df7f699d…a9421e6  (trunk)
#     Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf  11,520,258,240 B  sha256 419b9385…b808dc4b4  (PLE IQ4_NL table, 10.7 GiB)
#     mmproj-BF16.gguf                                 902,822,144 B  sha256 db3ccef7…a70e     (picture reader, CPU)
#   Strata reads the prepared trunk view D:\Strata-data\models\qwen4-35b-a3b\prepared\UD-Q4_K_XL\trunk40.gguf
#   (24.1 GB, written by setup from shard 1), the pack D:\Strata-data\packs\qwen4-35b-a3b-ud-q4_k_xl,
#   the PLE shard 2, the uniform 40x256 expert profile and the MTP drafter runtime mtp-rt (Q8_0).
#
# Run config (D:\Github\Strata\terminal\strata-qwen4-35b-a3b-ud-q4_k_xl.json, written by setup 2026-12-18):
#   --max-context 262144, --kv int8 (8-bit; 2.7 GiB at 256K) with --kv-resident 32768 (elastic KV,
#   Unsloth rule from 64K up), --prefill 4096, --vram-reserve-mib 512, --expert-cache auto,
#   --spec 2 + "qwen4_mtp_mode": "on" / "qwen4_mtp_spec": 3 (MTP drafter, --mtp mtp-rt at start),
#   --vision with vision.gpu=false threads=12 max_tokens=300 (own-tower strata-vision on the CPU),
#   "effort": "high", "thinking": "on", "gpu": 1, "parallel" default (one request at a time).
#
# Measured 2026-12-18 on this PC (report S:\Сеть\Work-PC\report-qwen4-35b-a3b-strata-3090ti-2026-12-18.md,
# card card-qwen4-35b-a3b-strata-3090ti-2026-12-18.svg; growing-conversation sweep, prefix reuse,
# greedy temp 0, reasoning_effort off, 512 decode tokens per point; engine's own figures) —
# with the n-gram table on the NVMe (STRATA_PLE_AUTO_RAM=0, the default below):
#   prefill (new band) 3742 t/s @3.7k -> 5423 @18.6k -> 5398 @34k -> 5431 @68.6k -> 4889 @128k
#                    -> 4245 @200.6k -> 3793 t/s @261.3k
#   decode (MTP, --spec 3) 291.9 t/s @3.7k -> 431.1 @18.6k -> 431.0 @34k -> 399.9 @68.6k
#                    -> 364.7 @128k -> 345.7 @200.6k -> 325.8 t/s @261.3k (90-98 % drafts accepted;
#                    the sweep task is repetitive, fresh varied prompts gave 211-300 t/s)
#   A/B vs the table in RAM (same prompts): only the first prompts pay — cold 3.7k 5019 -> 3742 t/s
#   (-25 %), 18.6k band 5845 -> 5423 (-7 %); from 34k on within +-1 %; decode unchanged.
#   RAM 41.9-42.5 GiB used (21.5-23.0 GiB free), commit 68.5-69.4 GiB; in RAM instead: 50.1-51.0 GiB
#   used (14.0 free), commit 70.3-71.0 GiB -> the NVMe table saves 8.3 GiB RAM.
#   load 55.7 s unload->ready (68.2 s with the table in RAM: no 12 s pre-touch); PLE direct read
#   probe 68,858 rows/s; NVMe reads 120-400 MB/s while prompting, 0 between requests.
#   load placement: expert arena 19.92 GiB in RAM, GPU expert cache 8639 of 10240 pairs (84 %,
#   16.75 GiB), decode hit 97.8-99.6 %, KV streaming 96.6-99.6 % hit VRAM (2.58 GiB pinned RAM)
#   VRAM: 3090 Ti 22,238 / 24,564 MiB peak (1,411 MiB free at load); 445 W max / 281 W mean,
#   68 C, fan 47 %, no throttle; 5060 idle (desktop only); unload returns the 3090 Ti to 0 MiB
#   pictures: 3 blue circles -> "3" in 0.59 s (CPU reader, gpu false, 12 threads, <=300 tokens)
#   thinking (effort high) on by default; sampled T=0.7: 211 t/s, drafts 47/65 (72 %)
#   vs the server's RX 7800 XT on UD-IQ4_XS (Strata 0.2.29): 1.2-1.7k t/s prefill, 74-98 t/s decode
#
# Note: this script only starts Strata's server (serve/server.py) with the installed config; the
#   engine, args, vision and drafter live in that JSON. llama-swappy ends the whole tree on unload.
param(
    [int]$Port = 12380
)

# llama-swappy metadata hints (declarations for /llama-swappy/info, NOT settings — Strata's server
# does not report reasoning caps in /props, so declare them; keep in sync with the JSON config):
#   -c 262144 .................. --max-context in the config (one sequence, no slot splitting)
#   -np 1 ...................... one request at a time (Strata's default on this path)
#   --reasoning / effort ....... the model thinks; the config's "effort": "high" is what a request
#                                gets naming none
#   effort levels .............. qwen4_family.EFFORTS = off|low|high|xhigh (llama-swappy's known
#                                level names; medium is mapped to nothing -> rejected)
#   --vision ................... the real --vision flag lives in the config; the reader runs on the CPU
function llama-swappy-metadata {}
llama-swappy-metadata -c 262144 -np 1 --reasoning --reasoning-effort high --llama-swappy-reasoning-effort-levels low,high,xhigh --llama-swappy-reasoning-effort-rejected minimal,medium,max --vision

$checkout = 'D:\Github\Strata\terminal'
$python   = "$checkout\.venv\Scripts\python.exe"
$server   = "$checkout\serve\server.py"
$config   = "$checkout\strata-qwen4-35b-a3b-ud-q4_k_xl.json"

# --- N-GRAM (PLE) TABLE RESIDENCY: RAM vs NVME (shard 2, 10.7 GiB, IQ4_NL) ----------------------
# Strata's counterpart of llama.cpp's `-ot per_layer_token_embd=CPU`: the table is either pre-touched
# into RAM at start or read from the shard on the C: NVMe on demand.
#   STRATA_PLE_AUTO_RAM=0  -> direct reads from the NVMe, nothing kept in RAM (saves 10.7 GiB RAM;
#                             prompt reading a few % slower, decode unchanged)  <- CURRENT DEFAULT
#   STRATA_PLE_AUTO_RAM=1  -> the engine's own policy: keep the table in RAM when table + 8 GiB free
#                             fit (what it chooses if this line is absent; 12 s pre-touch at start)
# To switch: change '0' to '1' below (or comment the line out) and restart the model.
# Measured 2026-12-18 A/B on this PC, see S:\Сеть\Work-PC\report-qwen4-35b-a3b-strata-3090ti-2026-12-18.md
# (§5.4): RAM used 50.8 GiB (in RAM) vs ~40 GiB (NVMe); prefill cost and decode shown there.
# (Strata's `--ple-io ram|direct` flag cannot be put in the run config — the launcher strips it for
#  this engine; the env variable is the supported switch and is read by the engine directly.)
$env:STRATA_PLE_AUTO_RAM = '0'
# $env:STRATA_PLE_AUTO_RAM = '1'   # <- n-gram table in RAM instead (faster prompt reads, +10.7 GiB RAM)

if (-not (Test-Path -PathType Leaf $python)) {
    Write-Error "Strata venv python not found: $python"
    exit 1
}
if (-not (Test-Path -PathType Leaf $server)) {
    Write-Error "Strata server not found: $server"
    exit 1
}
if (-not (Test-Path -PathType Leaf $config)) {
    Write-Error "Strata run config not found: $config (run setup.py --setup --family qwen4-35b-a3b --model UD-Q4_K_XL ...)"
    exit 1
}

# The config holds the engine component, args, tokenizer, gpu 1, KV format, vision and the MTP
# drafter keys; the port comes from llama-swappy via -Port (no --open: headless behind the proxy).
& $python $server --engine strata --config $config --port $Port
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
