#!/bin/bash

# Paths
MODEL_PATH="/mnt/data/models/inclusionAI--Ling-3.0-tiny-GGUF/Ling-3.0-tiny-Q8_0.gguf"
#SERVER_BIN="$HOME/llama.cpp/build/bin/llama-server"
SERVER_BIN="$HOME/llama.cpp-rdna/build/bin/llama-server"

MODEL_DRAFT_PATH="/mnt/data/models/yury-kapoyko--Ling-3.0-tiny-UBTree-dflash-GGUF/Ling-3.0-tiny-UBTree-dflash-bf16.gguf"

# Port: first positional argument (like the -Port parameter of the Windows
# scripts), else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12380}}"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    exit 1
fi

echo "Starting llama.cpp HIP server..."

# NOTE:
# Thinking is enabled by default by both the chat template and the ling3 reasoning parser.
# Disable it per request with "chat_template_kwargs": {"enable_thinking": false}.
# We recommend the sampling parameters temperature=1.0, top_p=0.95, and top_k=20.

# Server run arguments
SERVER_ARGS=(
    -m "$MODEL_PATH"
    -md "$MODEL_DRAFT_PATH"
    --host 0.0.0.0
    --port "$PORT"

    --n-gpu-layers all
    --kv-offload
    --fit off
    -fa on
    --device ROCm0

    #-c 98304
    #-c 114688
    #-c 131072
    #-c 147456
    #-c 155648
    #-c 163840
    -c 196608
    #-c 262144
    #-c 524288
    #-ctk bf16 -ctv bf16
    #-ctk f16 -ctv f16
    -ctk q8_0 -ctv q8_0
    -np 8
    #-np 16

    # -b 2048 -ub 512

    --spec-type draft-dflash
    --spec-draft-n-max 6
    -ctkd q4_0 -ctvd q4_0

    --reasoning auto

    --temp 1.0
    --top-p 0.95
    --top-k 20
    #--min-p 0.0
    #--presence-penalty 0.0
    #--repeat-penalty 1.0

    --threads $(nproc)
    --cache-ram 16384
)

# Run the server. exec matters: llama-server replaces this shell and becomes
# llama-swappy's direct child, so SIGTERM reaches it directly and llama-swappy's
# SIGTERM -> SIGKILL escalation applies to the real process.
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
