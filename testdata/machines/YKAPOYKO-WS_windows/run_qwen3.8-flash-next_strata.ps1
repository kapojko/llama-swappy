# run_qwen3.8-flash-next_strata.ps1 — Strata engine launcher for llama-swappy (RTX 3090 Ti)
# Model: ISTA IQ3_XXS (GSQ-RCO) — the fastest of the three on this PC (see Strata setup.md, "Measured").
# Unsloth UD-IQ2_XS is one line away below; UD-IQ4_XS has its own script
# (run_qwen3.8-flash-next_strata_iq4.ps1 / profile "Qwen3.8-Flash-Next IQ4").
param(
    [int]$Port = 12380
)

$checkout = 'D:\Github\Strata'
$python   = "$checkout\.venv\Scripts\python.exe"
$server   = "$checkout\serve\server.py"

# Strata run configs (both: 204800 ctx, --kv int8 with --kv-resident 32768, images on the GPU encoder,
# gpu 1, port 8080 in-file — llama-swappy overrides it with -Port ${PORT} anyway)
#$config   = "$checkout\strata-iq3_xxs.json"              # IQ3_XXS (ISTA): every expert pinned in RAM, route tail skip ON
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
