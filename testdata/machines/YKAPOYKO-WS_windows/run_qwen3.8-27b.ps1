# run_qwen3.8-27b.ps1 — llama-server launcher for llama-swappy (single RTX 3090 Ti)
# Text + vision: the mmproj encoder runs on the CPU (--no-mmproj-offload), so the whole
# 3090 Ti VRAM budget stays with the 27B model and its KV cache. The 5060 is not used.
param(
    [int]$Port = 12380
)

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

$modelPath  = 'C:\Models\unsloth--Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf'
$mmprojPath = 'C:\Models\unsloth--Qwen3.8-27B-GGUF\mmproj-BF16.gguf'
$serverBin  = 'D:\Github\llama.cpp\build\bin\Release\llama-server.exe'

if (-not (Test-Path -PathType Leaf $modelPath)) {
    Write-Error "Model file not found (or is a directory): $modelPath"
    exit 1
}
if (-not (Test-Path -PathType Leaf $mmprojPath)) {
    Write-Error "Multimodal projector not found: $mmprojPath"
    exit 1
}

# See https://www.reddit.com/r/LocalLLM/comments/1vs9pwo/my_local_devagent_setup_qwen3827b_on_a_single_rtx/
$serverArgs = @(
    '-m', $modelPath
    '-mm', $mmprojPath

    '--host', '127.0.0.1'
    '--port', $Port

    '-ngl', 'all'  # put all to VRAM
    '-sm', 'none' # Split mode off
    '-mg', '0' # Main GPU
    '--kv-offload'                       # offload all KV to GPU
    '--no-mmproj-offload'                # vision encoder stays in RAM: 0 MiB VRAM, image
                                         # prefill runs on the CPU (see the header)
    '--fit', 'off'
    '-fa', 'on'  # flash attention

    #'-c', '262144'                       # context
    #'-c', '180224'                       # previous value: only 306 MiB VRAM free -> one stray GPU consumer away from WDDM paging (2-3x slowdown)
    '-c', '167936'                       # 164k, measured free VRAM on the 3090 Ti: 866 MiB at load, 830 MiB after a full-depth
                                         # (164k) prefill. VRAM cost is ~344 MiB per 8192 ctx at q8_0 KV, so 176k->164k buys
                                         # ~516 MiB of headroom for -12k context. Re-check with bench_single.ps1.
    #'-c', '169984'                      # 166k: 794 MiB free at load, ~750 MiB worst case
    #'-c', '172032'                      # 168k: 694 MiB at load, 652 MiB worst case
    #'-c', '196608'                       # context
    #'-c', '212992'  # context
    #'-ctk' 'bf16' '-ctv' 'bf16'
    '-ctk', 'q8_0', '-ctv', 'q8_0'  # q8 KV cache
    #'-ctk' 'q4_0' '-ctv' 'q4_0'
    '--parallel', '1'  # number of slots

    '--spec-type', 'draft-mtp'  # MTP speculative decoding
    #'--spec-type' 'draft-mtp,ngram-mod'
    '--spec-draft-n-max', '3'
    #'--spec-draft-n-ubatch', '512'  # previous behavior (default = inherit -ub), reserve was 244 MiB
    '--spec-draft-n-ubatch', '64'  # draft ctx runs 1+n_max rows only; 512-row reserve wasted 214 MiB VRAM

    '--reasoning', 'on'
    '--reasoning-preserve'               # keep thinking traces across turns
    #'--reasoning-budget' '12288'        # cap thinking tokens
    '--jinja'
    #'--chat-template-kwargs' '{\"reasoning_effort\":\"xhigh\"}'
    '--chat-template-kwargs', '{\"reasoning_effort\":\"medium\"}'

    '--temp', '1.0'  # Qwen thinking-mode sampling
    '--top-p', '0.95'
    '--top-k', '20'
    '--min-p', '0.0'
    '--presence-penalty', '0.0'
    '--repeat-penalty', '1.0'

    #'-b' '4096'
    #'-b', '8192'  # previous value (h_nextn buffer was 160 MiB instead of 40 MiB)
    '-b', '2048'  # also sizes the MTP h_nextn buffer (n_embd_out*(n_batch+1)*4B): 8192 -> 2048 = -120 MiB, same speed
    '-ub', '512'
    #'-ub' '1024'
    '-t', '8'
    # Host prompt cache (np=1): not used during normal generation - only triggered when
    # another request steals the single slot (then the 6.0 GiB state is saved instead of
    # a full 180k re-prefill). One entry = 5.84 GiB KV + 0.15 GiB RS + checkpoints, so the
    # limit must be 16384 to be accepted (8192 gets skipped once checkpoints grow).
    '--cache-ram', '16384'
    #'-lv' '4'                           # log verbosity
)

& $serverBin @serverArgs
