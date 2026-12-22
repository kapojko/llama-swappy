#!/bin/bash

# DaisyRose-27B Q3_K_XL on BOTH cards (RX 7800 XT + RX 7600 XT), layer split.
# Derived from run_qwen3.8-27b.sh: DaisyRose-27B (RadixArk) is a qwen35 finetune
# with the SAME geometry as Qwen3.8-27B, so every parameter is inherited unchanged.
#
# Verified from the GGUF (gguf_meta.py, 2026-11-21), tensor-by-tensor against
# unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf:
#   arch qwen35, 65 blocks (64 trunk + 1 nextn/MTP), hidden 5120, ff 17408,
#   4 KV heads, key/value len 256, full_attention_interval 4, exactly the same
#   tensor name list and shapes.
#   The ONLY difference is attn_output.weight in the 16 full-attention layers,
#   quantised one step higher (+3.7..9.1 MiB each); blk.64 MTP -4 MiB.
#   Totals: 12 600.0 MiB of tensors vs 12 526.9 MiB -> +73.1 MiB (+68 MiB of it
#   lands on the fast card, layers 3..51), output head and token_embd identical.
#   The mmproj is the same projector within 576 bytes (931 145 856 B).
# So the split, the context and the KV type of the Qwen3.8-27B script carry over;
# only the VRAM margin moves (888 -> ~820 MiB free on the fast card, worst case).
#
# Measured on 2026-11-21 (~/bench/logs/daisyrose-01.json, daisyrose-02-deep.json,
# daisyrose_script_validation.json; report: S:/Reports/report-daisyrose-27b-dual-gpu-2026-11-21.md):
#   ROCm0 = RX 7800 XT  gfx1101, PCIe x16, 60 CU, 624 GB/s  <- "fast", 52 layers + all its KV
#   ROCm1 = RX 7600 XT  gfx1102, PCIe x8,  32 CU, 288 GB/s  <- "slow", 13 layers + MTP block
#                                                             + output head + vision projector
#   load 8.1 s
#   PP 544.3 t/s (8 582-token prompt) / 436.0 t/s (51 440-token prompt)
#   TG 43.17-43.39 t/s (shallow)      / 43.19 t/s (at 51k depth)  <- flat with depth
#   worst-case VRAM left: 811 MiB on the fast card (51k fill), 7 481 MiB on the slow card
#   junction 78 C (fast) / 60 C (slow) during the 51k fill; no throttle, no OOM
#   vision verified end-to-end: 512x512 PNG -> 278 prompt tokens, described correctly
#   VRAM back to the 174 / 57 MiB desktop baseline after SIGTERM
#
# Reference (Qwen3.8-27B UD-Q3_K_XL, same split): PP 539.5 (8.6k) / 312.9 (125k),
# TG 41.23/38.54, worst free 888 MiB -> DaisyRose is the same or slightly faster and
# gives up ~77 MiB of the fast card's margin (the higher-bit attn_output tensors).
#
# -ts splits by *layer index* in 1/66 steps: (2L-1),(133-2L) puts exactly layers
# 0..L-1 on the first device, the rest plus the output layer on the last one.
#   103,29 -> 52 layers on the fast card
# The output head always goes to the LAST device; pinning it to the fast card needs
# -ot output.weight=ROCm0, which silently disables pipeline parallelism - measured
# and rejected for Qwen3.8-27B (-24 % prefill for +7 % decode).

# Paths
MODEL_PATH="/mnt/data/models/RadixArk--DaisyRose-27B-GGUF/DaisyRose-27B-Q3_K_XL.gguf"
MMPROJ_PATH="/mnt/data/models/RadixArk--DaisyRose-27B-GGUF/mmproj-DaisyRose-27B-BF16.gguf"
# SERVER_BIN="$HOME/llama.cpp-rdna-decode/build/bin/llama-server"
SERVER_BIN="$HOME/llama.cpp-rdna/build/bin/llama-server"

# Port: first positional argument (like the -Port parameter of the Windows
# scripts), else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12380}}"

# GQA-6 padded tile fold (r359 isolation): opt-in, RDNA3 only, overridable from the environment
export GGML_HIP_FA_TILE_GQA6_FOLD="${GGML_HIP_FA_TILE_GQA6_FOLD:-1}"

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
)

# Run the server. exec matters: llama-server replaces this shell and becomes
# llama-swappy's direct child, so SIGTERM reaches it directly and llama-swappy's
# SIGTERM -> SIGKILL escalation applies to the real process.
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
