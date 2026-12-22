#!/bin/bash

# Strata Qwen4-35B-A3B UD-IQ4_XS (Strata 0.2.29, engine strata-q4-lite 0.1.76, ONE card: RX 7800 XT)
# context/slots for llama-swappy's script parser (Strata does not split context between slots):
: -c 262144 -np 1
# llama-swappy metadata hint: the model's real weights file (Strata reads a pack/trunk view
#   built from it, see strata-qwen4-35b-a3b-ud-iq4_xs.json); first -m occurrence wins
: -m "/mnt/data/models/unsloth--Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
# llama-swappy metadata hints: declarations only, they do not change what Strata runs.
#   reasoning ................. the model thinks (config: "effort": "high", "thinking": "on")
#   --reasoning-effort ........ the level the server uses when a client names none (setup: effort high)
#   --llama-swappy-* .......... NOT llama.cpp flags: llama-swappy will read the level lists from these
#                               (today it ignores them and probes /props instead, which Strata does not answer)
: --reasoning
: --reasoning-effort high
: --llama-swappy-reasoning-effort-levels low,high,xhigh
: --llama-swappy-reasoning-effort-rejected minimal,medium,max
# llama-swappy metadata hint: the real --vision flag lives in strata-qwen4-35b-a3b-ud-iq4_xs.json
: --vision

cd "$HOME/Strata/terminal"
export STRATA_ALLOWED_HOSTS=ls.mauws.top

# --- SVM/HMM workaround (Strata docs/AMD_HIP.md: keeps the ROCm runtime off the kernel
#     KFD userptr/SVM path for pageable host memory; the 11 s driver pauses of report 2026-11-22) ---
export HSA_USERPTR_FOR_PAGED_MEM=0
export GPU_PINNED_MIN_XFER_SIZE=1048576

# Port: first positional argument, else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12392}}"

exec .venv/bin/python "$HOME/Strata/terminal/serve/server.py" \
  --engine strata \
  --config "$HOME/Strata/terminal/strata-qwen4-35b-a3b-ud-iq4_xs.json" \
  --port "$PORT"
