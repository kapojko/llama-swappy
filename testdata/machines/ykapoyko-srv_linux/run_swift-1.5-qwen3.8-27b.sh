#!/bin/bash

# Paths
MODEL_PATH="/home/yury/models/ukisai--Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
SERVER_BIN="$HOME/llama.cpp/build/bin/llama-server"

# Port: first positional argument (like the -Port parameter of the Windows
# scripts), else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12380}}"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi

echo "Starting llama.cpp HIP server..."

# Server run arguments
SERVER_ARGS=(
    -m "$MODEL_PATH"
    --no-mmproj

    --host 0.0.0.0
    --port "$PORT"

    -ngl all
    -kvo
    --fit off
    -fa on
    --device ROCm0

    -c 114688
    -ctk q5_1 -ctv q5_1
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
