#!/bin/bash

# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano, 95.2B / 6.7B active MoE) on Strata's native nemochonk engine.
# Engine: strata-nemochonk 0.1.85 (Strata 0.2.35, engine/src/nemochonk, standalone NEMOCHONK_HIP build for
#   gfx1101;gfx1102, ~/Strata/terminal/engine/strata-nemochonk) - NOT llama.cpp, NOT Strata's own .strata packs.
# Model: unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF at /mnt/extra/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF
#   UD-Q4_K_XL 2 shards (49.52 GB + 3.86 GB, MXFP4 experts kept lossless), mtp-...-Q8_0.gguf (3.53 GB),
#   mmproj-BF16.gguf (3.38 GB, vision on demand), expert profile auto (<shard>.gguf.eprof, 114 KB).
# GPUs: peer-direct - RX 7800 XT (ROCm0) = primary: dense 6.63 GiB + kv/scratch 0.47 + experts 8.03 GiB (89 slots/MoE);
#   RX 7600 XT (ROCm1) = peer expert tier 15.17 GiB (168 slots/MoE) -> 50.2 % of experts in VRAM (7453/14848 slots),
#   31.05 GiB of experts in host RAM.  --elastic is CUDA-VMM only and NOT available on HIP (0.1.85).
# Context 262,144, KV q8_0, MTP depth 2 (adaptive), --promote 32, mmproj on demand, thinking default = high.
#
# Measured 2026-12-20 (~/bench/results/nc_strata.json, nc_strata_deep.json, greedy, 512-token decodes):
#   prefill (t/s): 622.7 @4k, 544.7 @33k, 550.8 @65k, 522.3 @131k, 485.7 @181k, 478.1 @222k, 462.2 @252k
#   decode  (t/s):  61.1 @4k,  62.9 @33k,  57.5 @65k,  59.2 @131k,  53.6 @181k,  52.6 @222k,  53.7 @252k
#   bench mode (same flags, promote 32, MTP d=2): pp 280 @512 / 604 @2k, tg 92.1 @512 / 90.7 @2k
#   load 125-135 s with the expert profile; ~36 s cold without one.
#   VRAM free during runs (default --vram-reserve-gb 0.375): min 261 MiB (7800 XT), 358 MiB (7600 XT)
#   junction max: 90 C (7800 XT @252k), 63 C (7600 XT); RAM avail min 27.3 GiB; CPU pkg 57 C.
#   Context note: a 262144-token prompt returns HTTP 400 ("Prompt exceeds configured max_ctx") because the
#   template pushes it over the limit - deepest measured prompt is 252,267 tokens + 512 generated.
#   Reference: llama.cpp (stock 2026-12-19) on this model: pp 129 / tg 20.8 t/s (single ROCm0, -cmoe
#   --moe-cache-mib 6000, MTP draft on ROCm1, mmproj ROCm1) - 4.4x slower decode.
# Report: S:\Сеть\ykapoyko-srv\Reports\report-strata-nemochonk-nano-95b-a7b-preview-2026-12-20.md

# context/slots for llama-swappy's script parser (the engine serves one sequence):
: -c 262144 -np 1
# llama-swappy metadata hint: the model's real weights file (the engine gets it via --model
#   below, through $D/$P variables; this literal line comes first, so first -m/--model wins)
: -m "/mnt/extra/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
# llama-swappy metadata hints (declarations only; the engine's own HTTP server answers /health and /v1 but not /props):
#   the engine's default effort is set by --reasoning below (low | high | max, card default: high)
: --reasoning
: --reasoning-effort high
: --llama-swappy-reasoning-effort-levels low,high,max
: --vision

export HOME=/home/yury
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH:-}
# ROCm SVM workaround from Strata docs/AMD_HIP.md (keeps the runtime off the KFD userptr path)
export HSA_USERPTR_FOR_PAGED_MEM=0
export GPU_PINNED_MIN_XFER_SIZE=1048576

D="/mnt/extra/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF"
P="NemoChonk-Nano-95B-A7B-Preview"
ENGINE="$HOME/Strata/terminal/engine/strata-nemochonk"

# Port: first positional argument, else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12394}}"

exec "$ENGINE" \
  --model "$D/UD-Q4_K_XL/$P-UD-Q4_K_XL-00001-of-00002.gguf" \
  --ctx 262144 --kv q8_0 \
  --gpus 1 --gpu-ids 0 --peer-device 1 --peer-direct 1 \
  --promote 32 \
  --mtp 1 --mtp-gguf "$D/mtp-$P-Q8_0.gguf" --mtp-depth 2 \
  --mmproj "$D/mmproj-BF16.gguf" \
  --reasoning high --gen 4096 \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name nemochonk-nano-95b-a7b-preview

