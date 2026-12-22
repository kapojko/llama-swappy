# llama-server launcher for llama-swappy (Windows / Vulkan build).
# Config usage (llama-swap-config.yaml):
#
#   cmd: powershell -NoProfile -ExecutionPolicy Bypass -File D:\Programs\Scripts\llamacpp\run_inkling-2-mini.ps1 -Port ${PORT}
#
# Model: Inkling 2 Mini (arch inkling2_loop, Thinking Machines Lab, 26.4B total /
# 5.4B active, 128 experts top-8, 24 layers). Looped transformer: layers 6..17
# are applied 3 times with shared weights -> 48 layer applications per token and
# 48 KV cache slots from 24 layers of weights.
# Attention is hybrid: 5 sliding-window layers (n_swa = 1024) + 1 global layer,
# repeated -> only 8 of the 48 cache slots hold full-context KV.
#
# KV per token (q4_0, 8 kv heads x (128 K + 128 V)):
#   8 global slots = 9 KiB/token  -> 288 MiB at 32k
#   40 SWA slots   = 67.5 MiB fixed (1024 window + ubatch, independent of -c)
#   f16 KV is 3.5x that (1024 + 240 MiB at 32k) -> only fits with -c <= 32k
#   and is not faster (11.4 vs 11.8 tg/s), so q4_0 stays the default.
#
# Download (this script expects the UD-Q2_K_XL quant, 9.14 GB):
#   hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q2_K_XL.gguf --local-dir D:\Models\unsloth--Inkling-2-Mini-GGUF
# Optional vision: add mmproj-F16.gguf (639 MB) and the '--mmproj' line below.
#
# Measured budget on the 8 GiB Arc A550M (7327 MiB free, Vulkan, 20 threads):
#   non-expert weights (attn + embd/output + router)   946
#   experts of the 12 looped layers 6..17 (on GPU)    4030   <- 36 of 48 apps on GPU
#   KV 32k q4_0 (288 + 67.5)                          355
#   conv/RS state + rotation                            11
#   compute (b 2048 / ub 1024)                         640
#   => 5982 MiB tracked, ~1150 MiB left (plus ~840 MiB of
#      untracked Vulkan driver overhead is already inside the free figure)
#   On-disk the experts are 7523 MiB, so they cannot all be resident:
#   experts of layers 0..5 and 18..23 (3493 MiB) stay in host RAM and are
#   computed on the CPU ("partial CPU decoding" via -ot).
#
# Measured speed (326-token prompt, 64 generated, temp 1.0):
#   all experts on CPU (-cmoe)                        18.7 pp /  8.9 tg
#   experts of 6..17 on GPU, ub 512                   20.0 pp / 10.8 tg
#   experts of 6..17 on GPU, ub 1024                  22.6 pp / 11.8 tg
#   experts of 0..5,18..23 on CPU + ub 2048           22.6 pp / 11.7 tg (no gain, +450 MiB)
#   experts of 0..3 also on GPU (only 519 MiB left)   23.2 pp / 12.4 tg (too tight)
#   f16 KV instead of q4_0 (+909 MiB)                 22.5 pp / 11.4 tg (slower)
#   server end-to-end (this script, 338-token prompt): 19.4 pp / 12.6 tg
#   + DSpark drafter: crashes on Vulkan in b13300
#     (ggml-vulkan.cpp GGML_ASSERT(allow_misalign || misalign_bytes == 0));
#     with the drafter on CPU (-ngld 0) it is slower than without: 8.1 tg.
#
# Prefill is bound by per-layer launch cost, not by the CPU experts: a short
# request pays ~3 s of fixed setup plus ~35 ms/token (~45 ms/token at 300+
# tokens). Use --cache-ram / prompt reuse so agent turns only prefill the delta.
param(
    [int]$Port = 12381
)

# llama-swappy metadata hint: a no-op at runtime, but llama-swappy parses its
# arguments for /llama-swappy/info. Keep in sync with $serverArgs below.
function llama-swappy-metadata {}
#llama-swappy-metadata -c 32768 -np 1

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

# Paths
$modelPath = 'D:\Models\unsloth--Inkling-2-Mini-GGUF\Inkling-2-Mini-UD-Q2_K_XL.gguf'
$mmprojPath = 'D:\Models\unsloth--Inkling-2-Mini-GGUF\mmproj-F16.gguf'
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

# NOTE sampling recommendations for this model (HF card / GGUF metadata /
# unsloth guide all agree: temp 1.0, top_p 1.0, top_k 0, min_p 0.0):
#   defaults below are the card values, do not lower temp for agentic work -
#   the model repeats and loops when sampled cold.

# Server run arguments
$serverArgs = @(
    '-m', $modelPath
    '--no-mmproj'          # drop this line and add '--mmproj', $mmprojPath for vision

    '--host', '0.0.0.0'
    '--port', $Port

    '-ngl', 'all'
    '-kvo'
    '--fit', 'off'         # never let --fit move layers behind our back
    '-fa', 'on'

    # 32k context -> 288 MiB of global KV. Other sizes (q4_0, VRAM left of ~1150):
    '-c', '32768'          #  32k -> 288+68 MiB KV, ~1150 MiB free
    #'-c', '49152'         #  48k -> 432+68 MiB KV, ~1015 MiB free
    #'-c', '65536'         #  64k -> 576+68 MiB KV,  ~870 MiB free
    #'-c', '131072'        # 128k ->1152+68 MiB KV,  ~295 MiB free (too tight)
    '-ctk', 'q4_0', '-ctv', 'q4_0'
    #'-ctk', 'q8_0', '-ctv', 'q8_0'   # ~2x KV: only with -c <= 32768
    '-np', '1'
    # ub 1024 is the sweet spot: +4 t/s prefill over 512 for +208 MiB compute,
    # 2048 adds 450 MiB more and is no faster (CPU experts dominate prefill).
    '-b', '2048', '-ub', '1024'

    # Expert placement. The loop makes layers 6..17 the hot ones (3 visits per
    # token vs 1 for 0..5 and 18..23), so they get the VRAM and the 3493 MiB of
    # edge-layer experts stay on the CPU and are computed there.
    # Variants:
    #   '-cmoe'                        all experts on CPU, ~1780 MiB used, 8.9 tg
    #   '--moe-cache-mib', '512'       GPU cache for the CPU-resident experts
    #   '-ot', 'blk\.(4|5|18|...)=CPU' frees ~870 MiB by pushing 4 more layers out
    '-ot', 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps.*=CPU'

    '--jinja'              # chat template carries reasoning + tool calls
    #'--spec-type', 'draft-dspark',            # 504 MB drafter, see header note:
    #'--model-draft', 'D:\Models\...\dspark-Inkling-2-Mini-Q8_0.gguf',  # asserts
    #'--spec-draft-n-max', '2',                # on Vulkan in b13300
    #'-ngld', 'all',

    '--temp', '1.0'
    '--top-p', '1.0'
    '--top-k', '0'
    '--min-p', '0.0'
    '--repeat-penalty', '1.0'

    '-t', "$env:NUMBER_OF_PROCESSORS"
    # 24 GB RAM holds the 3.5 GB of CPU experts (mmap, page cache) + the prompt
    # cache; 16 GB of RAM were free during testing, so keep cache-ram modest.
    '--cache-ram', '4096'
)

& $serverBin @serverArgs
