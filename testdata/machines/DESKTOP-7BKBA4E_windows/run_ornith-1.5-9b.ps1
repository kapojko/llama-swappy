# llama-server launcher for llama-swappy (Windows / Vulkan build).
# Config usage (llama-swap-config.yaml):
#
#   cmd: powershell -NoProfile -ExecutionPolicy Bypass -File D:\Programs\Scripts\llamacpp\run_ornith-1.5-9b.ps1 -Port ${PORT}
#
# Model: Ornith-1.5-9B (arch qwen35, hybrid: 33 blocks = 32 + 1 MTP/nextn
# layer, full attention every 4th layer -> only 8 KV layers in the target,
# 4 KV heads x (256 K + 256 V) per token). KV cache = 9 MiB per 1k tokens at
# q4_0, e.g. -c 114688 -> 1008 MiB.
#
# Requires the CURRENT GGUF from HF (block_count 33 / nextn_predict_layers 1);
# the older revision (block_count 32) has no MTP tensors and llama-server
# refuses to start with '--spec-type draft-mtp':
#   hf download ornith-ai/Ornith-1.5-9B-GGUF Ornith-1.5-9B-Q4_K_M.gguf --local-dir D:\Models\Ornith-1.5-9B-GGUF --force-download
#
# Measured budget on the 8 GiB Arc A550M (7328 MiB free, Vulkan, draft KV q4_0):
#   weights 4956 + target KV 936 + SSM state 201 + target compute 216
#   + MTP draft KV 117 + draft compute 150  =>  ~6580 MiB, ~750 MiB left.
param(
    [int]$Port = 12380
)

# llama-swappy metadata hint: a no-op at runtime, but llama-swappy parses its
# arguments for /llama-swappy/info. Keep in sync with $serverArgs below.
function llama-swappy-metadata {}
#llama-swappy-metadata -c 106496 -np 1

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

# Paths
$modelPath = 'D:\Models\ornith-ai--Ornith-1.5-9B-GGUF\Ornith-1.5-9B-Q4_K_M.gguf'
$serverBin = 'D:\Github\llama.cpp\build\bin\Release\llama-server.exe'

# Check if model exists
if (-not (Test-Path $modelPath)) {
    Write-Error "Model not found at $modelPath"
    exit 1
}
if (-not (Test-Path $serverBin)) {
    Write-Error "llama-server not found at $serverBin"
    exit 1
}

# NOTE sampling recommendations for this model:
#   general tasks:       temp 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 1.5
#   precise coding:      temp 0.6, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0

# Server run arguments
$serverArgs = @(
    '-m', $modelPath
    '--no-mmproj'

    '--host', '0.0.0.0'
    '--port', $Port

    '-ngl', 'all'
    '-kvo'
    '--fit', 'off'
    '-fa', 'on'

    # 104k context (13 * 2^13) -> 936 MiB target KV at q4_0, ~750 MiB VRAM left.
    '-c', '106496'
    #'-c', '114688'   # 112k -> 1008 MiB KV, 653 MiB left
    #'-c', '122880'   # 120k -> 1080 MiB KV, 556 MiB left
    #'-c', '98304'    # 96k  -> 864 MiB KV, 815 MiB left
    #'-c', '131072'   # 128k -> 1152 MiB KV, only 459 MiB left (too tight)
    '-ctk', 'q4_0', '-ctv', 'q4_0'
    #'-ctk', 'q8_0', '-ctv', 'q8_0'   # ~2x KV, does not fit
    '-np', '1'
    '-b', '2048', '-ub', '512'

    # MTP speculative decoding (needs the GGUF revision with nextn layers).
    # The draft KV defaults to f16 and costs 4 KiB/token (512 MiB at 128k);
    # quantizing it to q4_0 gives 1.125 KiB/token and buys ~380 MiB of VRAM.
    '--spec-type', 'draft-mtp'
    '--spec-draft-n-max', '3'
    '--n-gpu-layers-draft', 'all'
    '-ctkd', 'q4_0', '-ctvd', 'q4_0'

    '--reasoning', 'on'
    '--reasoning-preserve'
    '--jinja'

    '--temp', '0.6'
    '--top-p', '0.95'
    '--top-k', '20'
    '--min-p', '0.0'
    '--presence-penalty', '0.0'
    '--repeat-penalty', '1.0'

    '-t', "$env:NUMBER_OF_PROCESSORS"
    '--cache-ram', '8192'
)

& $serverBin @serverArgs
