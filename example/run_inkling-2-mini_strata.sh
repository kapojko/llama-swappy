#!/bin/bash

# Strata Inkling-2-Mini UD-Q4_K_M (Strata 0.2.29, engine strata-inkling 0.1.73, gfx1101+gfx1102, ~/Strata)
# GPUs: helper RX 7600 XT first, MAIN RX 7800 XT last (HIP 0 = 7800 XT; the last card is the main one).
# context/slots for llama-swappy's script parser (Strata does not split context between slots):
: -c 131072 -np 1
# llama-swappy metadata hints: declarations only, they do not change what Strata runs.
#   reasoning ................. the model thinks
#   --reasoning-effort ........ the level the server uses when a client names none.  NOTE: this is
#                               the owner's deliberate choice (medium), NOT the model's or Strata's
#                               default: Strata's own default for Inkling is "low"
#                               (serve/inkling_dialect.py, DEFAULT_EFFORT).  It is only true because
#                               the script exports STRATA_INKLING_EFFORT=medium below.
#   --llama-swappy-* .......... NOT llama.cpp flags: llama-swappy will read the level lists from these
#                               (today it ignores them and probes /props instead, which Strata does not answer)
#                               xhigh and max are the same level in the template (0.99); max is listed.
: --reasoning
: --reasoning-effort medium
: --llama-swappy-reasoning-effort-levels none,minimal,low,medium,high,max
# no --llama-swappy-reasoning-effort-rejected line: none of those words is refused
# no --vision hint: strata-inkling 0.1.73 cannot read pictures yet (the Vision shard is kept on disk)

cd "$HOME/Strata/terminal"
export STRATA_ALLOWED_HOSTS=ls.mauws.top

# The thinking level a request gets when it names none.  Strata's default is "low"
# (serve/inkling_dialect.py: DEFAULT_EFFORT, overridable by this variable); "medium" below is the
# owner's choice for this config and must stay in sync with the --reasoning-effort hint above.
export STRATA_INKLING_EFFORT=medium

# --- SVM/HMM workaround (Strata docs/AMD_HIP.md: keeps the ROCm runtime off the kernel
#     KFD userptr/SVM path for pageable host memory; the 11 s driver pauses of report 2026-11-22) ---
export HSA_USERPTR_FOR_PAGED_MEM=0
export GPU_PINNED_MIN_XFER_SIZE=1048576

# Port: first positional argument, else the PORT environment variable, else the default.
PORT="${1:-${PORT:-12391}}"

exec .venv/bin/python "$HOME/Strata/terminal/serve/server.py" \
  --engine strata \
  --config "$HOME/Strata/terminal/strata-inkling-2-mini-ud-q4_k_m.json" \
  --port "$PORT"
