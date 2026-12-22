# run_inkling-2-mini.ps1 — Project Maya (maya-ik2 engine) launcher for llama-swappy (RTX 3090 Ti, text only)
#
# Engine: maya-ik2 from Project Maya v1.2.21 (D:\Github\project-maya, built from source for sm_86,
#   CUDA 13.3) — a purpose-built engine for the Inkling 2 family: whole model resident in VRAM, its
#   own fused attention/conv/residual kernels, native FP8 KV, CUDA graphs, DSpark drafter.
#   (The llama.cpp variant of this model is run_inkling-2-mini_llama.ps1, kept disabled.)
#
# Model: unsloth/Inkling-2-Mini-GGUF UD-Q4_K_XL (17.63 GB, general.architecture inkling2_loop):
#   26.2B total / ~5.4B active, MoE 8 of 128 experts, 24 layers with layers 6..17 applied 3x
#   (48 layer visits a token); NVFP4 experts layers 0..19 (the checkpoint's original bits),
#   Q8_0 experts layers 20..23 and all dense weights. Verified 2026-12-17: the 40 NVFP4 expert
#   tensors (14.7 GB) and all 32 BF16 tensors are bit-identical to peasantsmith's Maya-L NVFP4 file.
#   sha256 e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3
#   (newer than Maya's pinned UD-Q4_K_XL revision ae9327c: +1280 B, same layout/types)
#
# Runtime plan (all in D:\Github\project-maya\maya-inkling-2-mini.json, the installed config):
#   --max-context 262144, IK2_KV=fp8 (E4M3, 4.23 GiB across the 48 visits), "gpu": [1] (the
#   3090 Ti as nvidia-smi numbers it; the 5060 is not used at all), every expert copies into VRAM
#   at load (3,072 slots, 14.7 GiB), tokens take the resident path (one CUDA graph a token).
#   --draft dspark-Inkling-2-Mini-Q8_0.gguf --drafting auto: the engine measured this PC once
#   (2026-12-17): no drafting 108.4, prompt lookup 119.4, drafter 146.4, both 143.8 t/s -> the
#   drafter. Its context rows fall back to FP8 at this context (1.14 GiB beside the model).
#   --ablate <refusal direction> --ablate-default off: loaded, projected out only per request.
#   Text only (built with --no-vision; no image encoder configured).
#
# Measured 2026-12-17 on this PC (growing-prompt sweep, prefix reuse, greedy, thinking off):
#   prefill (new band) 1933 t/s @4k -> 2197 @16k -> 1948 @32k -> 1862 @65k -> 1539 @98k
#                    -> 1556 @131k -> 1391 @172k -> 1257 @200k -> 1176 @237k -> 1099 t/s @258k
#   decode (drafter)   125 t/s @4k -> 133 @32k -> 128 @65k -> 121 @98k -> 104 @131k
#                    -> 104 @172k -> 137 @200k -> 98 @237k -> 97 t/s @258k
#   (earlier greedy CLI runs, no drafter: 135 t/s @5k, 83.9 t/s @233k; sampled chat, temp 1.0:
#    no drafting 112.8 / drafter+lookup 145.9 t/s)
#   VRAM: 3090 Ti 23,300 / 24,564 MiB at peak (23,298 with the server) -> 1,264 MiB free with the
#   drafter, 2,420 MiB free without; 399 W, max 62.9 C in the sweep. 5060 idle (desktop only).
#   vs llama.cpp mainline on the same file: prefill 2.7x shallow -> 3.5x at 255k, decode ~equal
#   below 64k then 1.6x @131k .. ~2x @200-257k (report 2026-12-17, S:\Сеть\Work-PC\).
#
# Note: this script only starts Maya's server (serve/server.py) with the installed config; the
#   engine and every flag live in that JSON. llama-swappy ends the whole process tree on unload.
param(
    [int]$Port = 12380
)

# llama-swappy metadata hints (declarations for /llama-swappy/info, NOT settings — Maya's server
# does not report reasoning caps in /props, so declare them; keep in sync with the JSON config):
#   -c 262144 .................. --max-context in the config (one sequence, no slot splitting)
#   -np 1 ...................... one request at a time (--parallel 1, the default)
#   --reasoning / effort ....... the model thinks; the config's "reasoning_effort": "high" (0.9,
#                                the template's own default) is what a request gets naming none
#   effort levels .............. tools/ik2/chat_template.jinja's effort_map: none, minimal, low,
#                                medium, high, xhigh, max; xhigh and max are the same level (0.99)
#   no --vision ................ text only
function llama-swappy-metadata {}
llama-swappy-metadata -c 262144 -np 1 --reasoning --reasoning-effort high --llama-swappy-reasoning-effort-levels none,minimal,low,medium,high,max

$checkout = 'D:\Github\project-maya'
$python   = "$checkout\.venv\Scripts\python.exe"
$server   = "$checkout\serve\server.py"
$config   = "$checkout\maya-inkling-2-mini.json"

# never let the dashboard open a browser; headless behind llama-swappy's proxy
$env:MAYA_NO_OPEN = '1'

if (-not (Test-Path -PathType Leaf $python)) {
    Write-Error "Maya venv python not found: $python (run D:\Github\project-maya\START-MAYA.bat --setup ...)"
    exit 1
}
if (-not (Test-Path -PathType Leaf $server)) {
    Write-Error "Maya server not found: $server"
    exit 1
}
if (-not (Test-Path -PathType Leaf $config)) {
    Write-Error "Maya config not found: $config"
    exit 1
}

# The config holds the engine path, args, tokenizer, "gpu": [1] and IK2_KV=fp8; the port comes
# from llama-swappy via -Port (the config's "port": 8080 applies only to a direct start).
& $python $server --engine maya --config $config --port $Port
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
