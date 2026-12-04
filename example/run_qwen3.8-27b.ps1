# run_qwen3.8-27b.ps1 — llama-server launcher for llama-swappy (RTX 3090 + 5060)
param(
    [int]$Port = 12380
)

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

# $modelPath = 'D:\Models\unsloth--Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-IQ4_XS.gguf\Qwen3.8-27B-UD-IQ4_XS.gguf'
# $modelPath  = 'D:\Models\unsloth--Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf\Qwen3.8-27B-UD-Q4_K_M.gguf'
$modelPath = 'C:\Models\unsloth--Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf'
$mmprojPath = 'D:\Models\unsloth--Qwen3.8-27B-GGUF\mmproj-BF16.gguf'
$serverBin  = 'D:\Github\llama.cpp\build\bin\Release\llama-server.exe'

if (-not (Test-Path -PathType Leaf $modelPath)) {
    Write-Error "Model file not found (or is a directory): $modelPath"
    exit 1
}

# See https://www.reddit.com/r/LocalLLM/comments/1vs9pwo/my_local_devagent_setup_qwen3827b_on_a_single_rtx/
$serverArgs = @(
    '-m', $modelPath
    '-mm', $mmprojPath

    '--host', '127.0.0.1'
    '--port', $Port

    '-ngl', 'all'  # put all to VRAM
    '-sm', 'tensor'  # split mode (tensor, not layer)
    '--tensor-split', '30,2'
    '--kv-offload'                       # offload all KV to GPU
    '--mmproj-offload'
    '-mmdev', 'CUDA1'
    '--fit', 'off'
    '-fa', 'on'  # flash attention

    #'-c' '262144'                       # context
    #'-c' '180224'                       # context
    #'-c' '196608'                       # context
    '-c', '212992'  # context
    #'-ctk' 'bf16' '-ctv' 'bf16'
    '-ctk', 'q8_0', '-ctv', 'q8_0'  # q8 KV cache
    #'-ctk' 'q4_0' '-ctv' 'q4_0'
    '--parallel', '1'  # number of slots

    '--spec-type', 'draft-mtp'  # MTP speculative decoding
    #'--spec-type' 'draft-mtp,ngram-mod'
    '--spec-draft-n-max', '3'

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
    '-b', '8192'
    '-ub', '512'
    #'-ub' '1024'
    '-t', '8'
    '--cache-ram', '16384'
    #'-lv' '4'                           # log verbosity
)

& $serverBin @serverArgs
