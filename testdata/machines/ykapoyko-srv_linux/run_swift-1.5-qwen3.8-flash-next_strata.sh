#!/bin/bash

# Strata Swift 1.5 Qwen3.8-Flash-Next IQ3_XXS (v0.2.19 / engine 0.1.65, gfx1101+gfx1102, ~/Strata)
# context/slots for llama-swappy's script parser (Strata does not split context between slots):
: -c 131072 -np 1
# llama-swappy metadata hint: the model's real weights file (Strata reads it through
#   ~/Strata/terminal/strata-swift-iq3_xxs.json); first -m occurrence in this file wins
: -m "/mnt/data/models/ukisai--Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
: --reasoning
# llama-swappy metadata hint: the real --vision flag lives in strata-swift-iq3_xxs.json
: --vision

cd "$HOME/Strata/terminal"
export STRATA_ALLOWED_HOSTS=ls.mauws.top
export STRATA_ROUTE_TAIL_SKIP=0

# Port: first positional argument (like the -Port parameter of the Windows
# scripts), else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12390}}"

# --- SVM/HMM workaround (Strata issues #2729 / #1705 / #750 / #920, docs/AMD_HIP.md
#     "Linux: verify timeouts while the kernel reclaims host memory") ---
# Keeps the ROCm runtime off the kernel KFD userptr/SVM path (svm_range_restore_work)
# for pageable host memory: ROCr refuses to map pageable host pointers as GPU
# userptrs, and ROCclr stages every pageable host->GPU transfer through a pinned
# bounce buffer instead of registering the source as a userptr/SVM range.
# Remove these two lines to go back to the default (SVM/paged) path.
export HSA_USERPTR_FOR_PAGED_MEM=0
export GPU_PINNED_MIN_XFER_SIZE=1048576

exec .venv/bin/python "$HOME/Strata/terminal/serve/server.py" \
  --engine strata \
  --config "$HOME/Strata/terminal/strata-swift-iq3_xxs.json" \
  --port "$PORT"
