#!/bin/bash

# Inkling-2-Mini on Project Maya's own engine maya-ik2 (v1.2.21, built from source for gfx1101;gfx1102).
# Model: unsloth/Inkling-2-Mini-GGUF UD-Q4_K_XL (17.6 GB, general.architecture inkling2_loop,
#   sha256 e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3)
# GPUs: BOTH cards, maya-ik2's expert split (--gpus 2): RX 7800 XT = HIP 0 primary (dense weights, KV cache,
#   hot experts' tier), RX 7600 XT = HIP 1 (the rest of the experts) - all 3,072 experts sit in VRAM.
# Backend: HIP / ROCm 7.15 (clang 23). Context 262,144, KV FP8 (IK2_KV=fp8), DSpark drafter Q8_0 + prompt
#   lookup (--drafting auto: measured on this PC: no draft 69.3 / lookup 71.6 / drafter 78.7 / both 82.0 t/s).
# Everything else lives in ~/project-maya/maya-inkling-2-mini.json: gpu [0,1], backend hip,
#   IK2_TIER_ORDER=layers (the VRAM tier = whole looped layers 6..17 first), IK2_WARM=expert-profile-ik2mini.bin,
#   reasoning_effort high, lib_dirs /opt/rocm/lib, log ~/project-maya/maya-inkling-2-mini.log.
# Measured 2026-12-17 (depth sweep, temp 1.0, thinking high, prefix reuse):
#   prefill 869 t/s @4k -> 986 @33k -> 675 @131k -> 447 @258k
#   decode  95.6 t/s @4k -> 66.4 @33k -> 47.1 @131k -> 43.3 @200k -> 37.5 @258k
#   VRAM 15.7 / 8.3 GiB, RAM 7.7 GiB pinned; junction max 88 / 70 C, 248 / 149 W; load ~35 s warm.
#   Report: S:\Сеть\ykapoyko-srv\Reports\report-maya-inkling-2-mini-dual-gpu-2026-12-17.md

# context/slots for llama-swappy's script parser (the config's --max-context; maya runs one sequence):
: -c 262144 -np 1
# llama-swappy metadata hint: the model's real weights file (maya-ik2 reads it from
#   ~/project-maya/maya-inkling-2-mini.json); first -m occurrence wins
: -m "/home/yury/models/unsloth--Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"
# llama-swappy metadata hints (declarations, not settings - Maya's server does not report reasoning caps
# in /props; keep in sync with the config's "reasoning_effort": "high"):
#   --reasoning ........... the model thinks
#   --reasoning-effort .... the level a request gets when it names none (the template's default 0.9 = high)
#   levels ................ tools/ik2/chat_template.jinja's effort_map (xhigh and max are the same, 0.99)
#   no --vision hint ...... text only (the engine was built and configured without an image encoder)
: --reasoning
: --reasoning-effort high
: --llama-swappy-reasoning-effort-levels none,minimal,low,medium,high,max

export HOME=/home/yury
cd /home/yury/project-maya || exit 1
export MAYA_NO_OPEN=1

# Port: first positional argument, else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12393}}"

# --fit-max-tokens: llama-swappy now reports maxTokens = contextSize, so a
# request's max_tokens can exceed what the prompt leaves; clamp it to the
# remaining context instead of rejecting with 400 (Strata does this by default).
exec .venv/bin/python /home/yury/project-maya/serve/server.py \
  --engine maya \
  --config /home/yury/project-maya/maya-inkling-2-mini.json \
  --port "$PORT" \
  --fit-max-tokens
