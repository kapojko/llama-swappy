#!/bin/bash

# Qwen4-35B-A3B UD-Q3_K_XL on BOTH cards (RX 7800 XT + RX 7600 XT), layer split.
# Derived from run_daisyrose-27b.sh structure; qwen4exp arch (Qwen4 family, same
# lineage as Qwen3.8-Flash-Next). 35B total / 3B active MoE, hybrid Gated DeltaNet
# + sparse attention, 40 layers, MTP head embedded in the GGUF (no -md needed).
# The 11.5 GB Engram n-gram table (shard 2 of the GGUF) lives in HOST RAM via
# -ot per_layer_token_embd=CPU (config decision: ngrams in RAM, not on NVMe).
#
# Runtime geometry (verified via -v load logs, build 12980 a4e5552db):
#   41 runtime units = 40 blocks + output head; -ts (2L-1),(81-(2L-1)) puts
#   L units on the fast card. 45,36 -> 23 units (56 %) on the fast card.
#   KV exists only in the 10 sparse-attention layers (2 KV heads x 256 dim) plus
#   the MQA indexer; GDN layers carry a small constant recurrent state.
#   f16 KV: 2x the q8_0 bytes but ~+65 % decode at depth (measured 34.9 vs ~21
#   t/s at 214k depth) - the q8_0 KV dequant in the flash-attention kernel is
#   the depth bottleneck on RDNA3. f16 also = lossless.
#
# Measured 2026-12-04 (~/bench/logs/qwen4-*.json, report in S:/Reports/):
#   ROCm0 = RX 7800 XT  gfx1101, PCIe x16, 60 CU, 624 GB/s  <- "fast", 23 units
#   ROCm1 = RX 7600 XT  gfx1102, PCIe x8,  32 CU, 288 GB/s  <- "slow", 17 units
#                                                             + output head + vision
#   load ~8 s from NVMe (both shards, engram page-cached in RAM)
#   PP 1042 t/s (shallow) / 774 t/s cumulative at 214k depth (graceful, no cliff)
#   TG 67.0 t/s shallow (MTP n=1) / 34.9 t/s at 214k depth
#   TG depth decay ~1.8x per 9x depth (kernel-bound, not bandwidth-bound)
#   worst-case VRAM: 1367 MiB free (fast), 1796 MiB (slow) at 214k fill
#   junction max 84 C (fast) during the 325k soak; no throttle, no OOM
#   MTP: n-max 1 wins (+25-33 %); acceptance 0.59-0.71 sampled, 0.68-0.79 at depth.
#     n=2 is a wash, n>=3 is SLOWER than no draft (acceptance collapses
#     0.71 -> 0.40 -> 0.29 -> 0.21 at n=1..4) - do NOT raise it (unlike DaisyRose).
#   vision + tool call verified end-to-end through the real script (see report)
#
# Sampling: thinking-mode set from the model card (temp 1.0, top_p 0.95, top_k 20,
# min_p 0.0). Reasoning effort default high (xhigh/high/low/off supported);
# thinking on by default - clients must budget for reasoning_content tokens.
# Depth behaviour note: decode at 260k depth is ~33-35 t/s, at 320k+ ~25-28 t/s.

# Paths
MDIR="/mnt/data/models/unsloth--Qwen4-35B-A3B-GGUF"
MODEL_PATH="$MDIR/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
MMPROJ_PATH="$MDIR/mmproj-F16.gguf"
SERVER_BIN="$HOME/llama.cpp/build/bin/llama-server"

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

echo "Starting llama.cpp server (Qwen4-35B-A3B, L=23 split over ROCm0 + ROCm1, f16 KV, engram in RAM)..."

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
    -ts 45,36
    # Engram (shard 2, 11.5 GB n-gram table) on the host, page-cached in RAM
    -ot per_layer_token_embd=CPU

    -c 262144
    -ctk f16 -ctv f16
    -np 1

    -b 2048 -ub 512

    --spec-type draft-mtp
    --spec-draft-n-max 1
    --n-gpu-layers-draft all

    --reasoning on
    --reasoning-preserve
    --jinja
    --chat-template-kwargs {\"reasoning_effort\":\"high\"}

    --temp 1.0
    --top-p 0.95
    --top-k 20
    --min-p 0.0
    --presence-penalty 0.0
    --repeat-penalty 1.0

    --threads $(nproc)
    --cache-ram 0
)

# Run the server. exec matters: llama-server replaces this shell and becomes
# llama-swappy's direct child, so SIGTERM reaches it directly and llama-swappy's
# SIGTERM -> SIGKILL escalation applies to the real process.
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
