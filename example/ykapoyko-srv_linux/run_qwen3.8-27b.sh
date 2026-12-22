#!/bin/bash

# Qwen3.8-27B UD-Q3_K_XL on BOTH cards (RX 7800 XT + RX 7600 XT), layer split.
# Derived from run_swift-1.5-qwen3.8-27b.sh; only the model, the device split, the
# context, the KV type and the vision projector differ.
#
# Measured on 2026-11-19 (see ~/bench/report-qwen38-27b-dual-gpu-2026-11-19.md):
#   ROCm0 = RX 7800 XT  gfx1101, PCIe x16, 60 CU, 624 GB/s  <- "fast", 52 layers + all its KV
#   ROCm1 = RX 7600 XT  gfx1102, PCIe x8,  32 CU, 288 GB/s  <- "slow", 13 layers + MTP block
#                                                             + output head + vision projector
#   PP 539.5 t/s (8.6k prompt) / 312.9 t/s (125k prompt)
#   TG  41.2 t/s (shallow)     /  38.5 t/s (at 125k depth)
#   worst-case VRAM left: 888 MiB on the fast card, 7.5 GiB on the slow card
#
# -ts splits by *layer index* in 1/66 steps: (2L-1),(133-2L) puts exactly layers
# 0..L-1 on the first device, the rest plus the output layer on the last one.
#   103,29 -> 52 layers on the fast card
# The output head always goes to the LAST device; pinning it to the fast card needs
# -ot output.weight=ROCm0, which silently disables pipeline parallelism (-24 % prefill
# for +7 % decode) - measured and rejected.

# Paths
MODEL_PATH="/home/yury/models/unsloth--Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf"
MMPROJ_PATH="/home/yury/models/unsloth--Qwen3.8-27B-GGUF/mmproj-BF16.gguf"
SERVER_BIN="$HOME/llama.cpp-rdna/build/bin/llama-server"

# Port: first positional argument (like the -Port parameter of the Windows
# scripts), else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12380}}"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi
if [ ! -f "$MMPROJ_PATH" ]; then
    echo "Error: Vision projector not found at $MMPROJ_PATH"
    exit 1
fi

echo "Starting llama.cpp HIP server (layer split over ROCm0 + ROCm1)..."

# Server run arguments
SERVER_ARGS=(
    -m "$MODEL_PATH"
    # vision: weights and compute on the slow card, keep the fast card for the trunk
    --mmproj "$MMPROJ_PATH"
    -mmdev ROCm1

    --host 0.0.0.0
    --port "$PORT"

    -ngl all
    -kvo
    --fit off
    -fa on
    --device ROCm0,ROCm1
    -sm layer
    -ts 103,29

    -c 131072
    -ctk q8_0 -ctv q8_0
    -np 1

    -b 2048 -ub 512

    --spec-type draft-mtp
    --spec-draft-n-max 3
    --n-gpu-layers-draft all
    --spec-draft-type-k q4_0 --spec-draft-type-v q4_0

    --reasoning on
    --reasoning-preserve
    --jinja
    --chat-template-kwargs {\"reasoning_effort\":\"medium\"}

    --temp 1.0
    --top-p 0.95
    --top-k 20
    --min-p 0.0
    --presence-penalty 0.0
    --repeat-penalty 1.0

    --threads $(nproc)
    --cache-ram 16384

    # ---- Second candidate: stock build, FULL 163840 context (measured, not active) -------
    # Swap the three lines below in (and the SERVER_BIN above) to use it:
    #   SERVER_BIN="$HOME/llama.cpp/build/bin/llama-server"
    #   -ts 101,31
    #   -c 163840
    # At a 141k-token fill: PP 342.7 t/s, TG 31.40 t/s, 1118 MiB free on the fast card;
    # its peak VRAM is flat with depth (identical at 8.6k / 25k / 51k / 141k), so the
    # margin is the most predictable of all variants. Trade: -24 % decode, +9 % prefill
    # and +25 % context versus the active configuration.
    #
    # Rejected variants (numbers in the report):
    #   stock/rdna + -ot output.weight=ROCm0  head on the fast card, pipelining off
    #   -dev ROCm1,ROCm0                      head on the fast card, weak card carries 28 layers
    #   -sm tensor                            crashes on this hybrid model (SSM tensors)
    #   -ctk q8_0 -ctv q5_1                   rejected by llama.cpp (K and V must match)
)

# Run the server. exec matters: llama-server replaces this shell and becomes
# llama-swappy's direct child, so SIGTERM reaches it directly and llama-swappy's
# SIGTERM -> SIGKILL escalation applies to the real process (a surviving wrapper
# used to make the escalation a no-op and left a hung server behind).
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
