#!/bin/bash

# NVIDIA Nemotron-3.5-Bolt-74B-A9B (74B total / 9B active, hybrid Mamba2-MoE, NVFP4)
# on BOTH cards (RX 7800 XT + RX 7600 XT), full GPU offload, layer split.
#
# Measured on 2026-11-21 (raw data: ~/bench/logs/nemo-*.json, launcher
# ~/bench/probe_nemo.sh, soak /tmp/nemo_soak.py):
#   ROCm0 = RX 7800 XT  gfx1101, PCIe x16, 60 CU, 624 GB/s  <- "fast", 60 layers
#   ROCm1 = RX 7600 XT  gfx1102, PCIe x8,  32 CU, 288 GB/s  <- "slow", 28 layers
#                                                        + output head + draft + mmproj
#   PP  730 t/s (2.2k prompt) / 864 t/s (86k prompt)
#   TG  54.8 t/s (shallow)    / 52.1 t/s (at 86k depth)
#   worst-case free VRAM: 771 MiB on the fast card (flat with depth), 4208 MiB on the slow one
#   decode busy% 66.7 / 68.3  -> the two pipeline stages take almost the same time per token
#   previous single-GPU config (-cmoe, 8 GiB expert cache): PP 340, TG 44.3, 125 MiB free
#
# Why no -cmoe / --moe-cache-mib anymore: the model is 20.5 GiB (19.97 GiB of tensors in
# VRAM, token_embd 544 MiB stays in host RAM) and only ~0.48 GiB is KV, so it fits on the
# two cards. Both `-cmoe`-with-cache and `-ot` set cparams.moe_cache_size != 0 /
# has_tensor_overrides, which DISABLES pipeline parallelism (llama-context.cpp:575), and
# `-ot` would also ping-pong activations over PCIe x8 once per MoE block (40x per token).
#
# -ts splits by *layer index* in 1/89 steps (act_gpu_layers = n_layer_all + 1 = 89):
# (2L-1),(179-2L) puts exactly layers 0..L-1 on the first device, the rest plus the
# output layer on the last one.   119,59 -> 60 layers on the fast card.
# The output head (544 MiB) always goes to the LAST device; pinning it to the fast card
# needs -ot, which costs the pipeline (-12 % PP / -8 % TG, measured cell nemo-11).

# Paths
MODEL_PATH="/mnt/data/models/nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
MMPROJ_PATH="/mnt/data/models/nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
SPEC_DRAFT_PATH="/mnt/data/models/nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf"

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

echo "Starting llama.cpp HIP server (layer split over ROCm0 + ROCm1)..."

# Server run arguments
SERVER_ARGS=(
    -m "$MODEL_PATH"
    # vision: weights and compute on the slow card, keep the fast card for the trunk
    --mmproj "$MMPROJ_PATH"
    -mmdev ROCm1
    --spec-draft-model "$SPEC_DRAFT_PATH"

    --host 0.0.0.0
    --port "$PORT"

    -ngl all
    -kvo
    --fit off
    -fa on
    --device ROCm0,ROCm1
    -sm layer
    -ts 119,59

    -c 131072
    -ctk q8_0 -ctv q8_0
    -np 1

    -b 2048 -ub 512

    --spec-type draft-dflash
    --spec-draft-n-max 6
    --spec-draft-ngl all
    # the draft model is 1.0 GiB and its 6 hidden-state taps live at target layers
    # 2,19,36,52,69,86; on the slow card it frees ~1.1 GiB on the fast one, which is
    # worth 2-3 extra trunk layers there (+3.5 % TG net, measured nemo-02 vs nemo-06)
    -devd ROCm1
    --spec-draft-type-k q4_0 --spec-draft-type-v q4_0

    --temp 1.0
    --top-p 0.95

    --jinja

    --threads $(nproc)
    --cache-ram 0

    # ---- Second candidate: rdna fork, 56 layers, DFlash draft on the slow card ---------
    # Swap the two lines below in (and SERVER_BIN above) to use it:
    #   SERVER_BIN="$HOME/llama.cpp-rdna/build/bin/llama-server"
    #   -ts 111,67
    # Measured: PP 597 t/s, TG 61.3 t/s, 1304 MiB free on the fast card. Trades -18 %
    # prefill for +12 % decode versus the active config and needs ~1.2 GiB more VRAM for
    # the same layer count (the fork's buffers are bigger), which is why it can only
    # carry 56 layers. Its 58-layer version (674 MiB free) is the fastest decode of all
    # cells (61.8 t/s) but sits just under the 700 MiB margin rule.
    #
    # Rejected variants (all measured, ~/bench/logs/nemo-*.json):
    #   125 MiB free           current single-GPU shape (-cmoe --moe-cache-mib 8000) - VRAM rule
    #   -ts 113,65 (57 L)      PP 718.6 / TG 54.24, 161 MiB free                      - VRAM rule
    #   -ts 123,55 (62 L)      PP 733.0 / TG 50.94, 409 MiB free                      - VRAM rule
    #   -ts 121,57 (61 L)      PP 748.1 / TG 54.24, 682 MiB free  (max prefill)       - margin
    #   -ub 1024               PP 588.6 / TG 53.86,  24 MiB free                      - worse both
    #   -ot 'blk\.(5[2-9]|[6-8][0-9])\.ffn_(up|down)_exps\.weight=ROCm1' -ts 176,2
    #                          "dense on the fast card, 7.1 GiB of experts on the slow one":
    #                          PP 641.9 / TG 50.32, 1055 MiB free -> dominated by the layer
    #                          split, because -ot kills pipeline parallelism
    #   -sm row / -sm tensor   not supported by this hybrid arch
)

# Run the server. exec matters: llama-server replaces this shell and becomes
# llama-swappy's direct child, so SIGTERM reaches it directly and llama-swappy's
# SIGTERM -> SIGKILL escalation applies to the real process.
exec "$SERVER_BIN" "${SERVER_ARGS[@]}"
