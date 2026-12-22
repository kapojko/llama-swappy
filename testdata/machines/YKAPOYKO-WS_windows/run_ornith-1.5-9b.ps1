# run_ornith-1.5-9b.ps1 — llama-server launcher for llama-swappy (RTX 3090)
param(
    [int]$Port = 12380
)

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

$modelPath = 'D:\Models\ornith-ai--Ornith-1.5-9B-GGUF\Ornith-1.5-9B-Q8_0.gguf'
$serverBin = 'D:\Github\llama.cpp\build\bin\Release\llama-server.exe'

if (-not (Test-Path -PathType Leaf $modelPath)) {
    Write-Error "Model file not found (or is a directory): $modelPath"
    exit 1
}

$serverArgs = @(
    '-m', $modelPath

    '--host', '127.0.0.1'
    '--port', $Port

    '-sm', 'none'
    '-mg', '0'

    '-ngl', 'all'
    '--kv-offload'
    '--fit', 'off'
    '-fa', 'on'

    '-c', '262144'
    '-ctk', 'bf16', '-ctv', 'bf16'
    '--parallel', '1'  # number of slots

    '--spec-type', 'draft-mtp'
    '--spec-draft-n-max', '3'
    '--n-gpu-layers-draft', 'all'

    '--reasoning', 'on'
    '--reasoning-preserve'               # keep thinking traces across turns

    '--temp', '0.6'
    '--top-p', '0.95'
    '--top-k', '20'
    '--min-p', '0.0'
    '--presence-penalty', '0.0'
    '--repeat-penalty', '1.0'

    '-b', '8192'
    '-ub', '512'

    '-t', '8'
    '--cache-ram', '16384'
)

& $serverBin @serverArgs
