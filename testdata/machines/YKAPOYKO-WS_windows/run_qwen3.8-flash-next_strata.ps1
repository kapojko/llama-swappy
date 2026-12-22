# run_qwen3.8-flash-next_strata.ps1 — Strata engine launcher for llama-swappy (RTX 3090 Ti)
# Model: Unsloth UD-IQ2_XS (Dynamic v3.1, 3 shards, C:\Models\unsloth--Qwen3.8-Flash-Next-GGUF).
# This is the only Flash-Next quant kept on this PC: the ISTA IQ3_XXS download, its
# strata-iq3_xxs.json and the IQ4 profile were removed on 2026-12-11.
# NOTE 2026-12-18: Strata was updated to v0.2.34 and the sources/configs/engine moved into
#   terminal\; this launcher was pointed at the new paths. Its config still names the old
#   engine path (updated on the next `strata models reset unsloth-ud-iq2_xs` / setup run).
param(
    [int]$Port = 12380
)

$checkout = 'D:\Github\Strata\terminal'      # Strata 0.2.16+ layout: sources, .venv, engine and configs live in terminal\
$python   = "$checkout\.venv\Scripts\python.exe"
$server   = "$checkout\serve\server.py"

# Strata run config (204800 ctx, --kv int8 with --kv-resident 32768, images on the GPU encoder,
# gpu 1, port 8080 in-file — llama-swappy overrides it with -Port ${PORT} anyway)
$config  = "$checkout\strata-unsloth-ud-iq2_xs.json"    # UD-IQ2_XS (v3.1): every expert pinned in RAM, tail skip OFF (STRATA_ROUTE_TAIL_SKIP=0)

# llama-swappy metadata hints (declarations, kept in sync with the active Strata config;
# context/slots live in Strata's own config, so declare them here as a no-op line)
function llama-swappy-metadata {}
llama-swappy-metadata -c 204800 -np 1 --reasoning on --vision

if (-not (Test-Path -PathType Leaf $python)) {
    Write-Error "Strata venv python not found: $python"
    exit 1
}
if (-not (Test-Path -PathType Leaf $config)) {
    Write-Error "Strata run config not found: $config (run setup.py first)"
    exit 1
}

# server.py reads the engine, model files and settings from the run config;
# the port comes from llama-swappy via -Port (no --open: headless behind the proxy)
& $python $server --engine strata --config $config --port $Port
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
