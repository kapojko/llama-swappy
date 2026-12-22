# run_inkling-2-mini_llama.ps1 — llama-server launcher for llama-swappy (RTX 3090 Ti + 5060) — backup variant
# (llama.cpp mainline; the default Inkling-2-Mini entry is run_inkling-2-mini.ps1 = Project Maya maya-ik2)
#
# Model: unsloth/Inkling-2-Mini-GGUF UD-Q4_K_XL (Thinking Machines, released 2026-11-20; the mainline
# GGUF layout, general.architecture inkling2_loop - llama.cpp master reads it) —
# multimodal autoregressive *looped* transformer, arch "inkling2_loop":
#   * 26.2B total / ~5.4B effective active, MoE 8 of 128 experts (n_embd 2304, n_ff_exp 1152)
#   * 24 physical layers; layers [6,18) run 3 passes -> 48 layer applications per token.
#     Every loop slot owns its own KV and conv state, so the cache behaves like a 48-slot model.
#   * hybrid attention: only layers 5/11/17/23 (8 of the 48 slots) are global; the rest are
#     sliding-window 1024 and cost ~106 MiB at any context.
#   * per-head relative-position bias: the prefill graph spends ~192 B per (ctx * ubatch) on
#     position-bucket/bias buffers, so it scales with BOTH context and ubatch (measured against
#     the ggml_gallocr/sched_reserve sizes):
#         ctx 262144 + ub  64 -> ~3.0 GiB        ctx 196608 + ub 128 -> ~4.6 GiB
#         ctx 262144 + ub 128 -> ~6.0 GiB        ctx 262144 + ub 512 -> ~24   GiB (won't fit)
#     -> at 256k context ub 64 is the largest ubatch that keeps ~900 MiB free. The ubatch is
#     worth having (pp: 448 t/s at ub 64 vs 507 at ub 128 vs 650 at ub 512), but not at the
#     price of context; the decode is dominated by the 48 layer applications anyway.
#
# Measured 2026-12-17 (llama.cpp mainline 4fd791031, UD-Q4_K_XL, this exact arg set, 3090 Ti):
#   growing-prompt sweep (prefix reuse, greedy, 256-token replies, dspark accept 42-74 %):
#     prefill (new band)  708 t/s @4k -> 805 @16k -> 734 @32k -> 652 @65k -> 557 @98k -> 483 @131k
#                       -> 420 @172k -> 378 @200k -> 344 @237k -> 318 t/s @255k
#     decode              116 t/s @4k -> 124 @32k -> 92 @65k -> 66 @131k -> 59 @172k -> 50 t/s @255k
#   peak 21,404 / 24,564 MiB on the 3090 Ti (3,160 MiB free, 452 W = the power cap, 73.6 C) and 4,616 MiB on
#   the 5060 (mmproj + drafter). Decode halves with depth; Project Maya's maya-ik2 on the same file is
#   ~2.7-3.5x faster prefill and ~2x faster deep decode (run_inkling-2-mini.ps1; report 2026-12-17).
# History (bench_single.ps1, Q4_K_M, KV q8_0/q8_0, dspark draft on the 5060):
#   ctx 262144, ub 64 -> free 1184 MiB at load / 918 MiB worst case (after a 170k prefill)
#     prefill 566 t/s @4k, 444 @35k, 311 @60k, 206 @170k tokens of depth
#     decode 54.5 t/s mean at temp 1.0 (33% dspark accept), greedy 82.8 t/s (59% accept)
#   ctx 196608, ub 128 -> prefill 647/497/404, decode 60.4 t/s (38%) but only 394 MiB free
#     at full prefill depth -> below the 512 MiB WDDM floor, so not used
#
# The mmproj (318M BF16, ~570 MiB with its compute buffer) and the DSpark draft head
# (368M Q8_0, ~1 GiB with its own KV) live on the 5060 and never touch the 3090 Ti.
param(
    [int]$Port = 12380
)

# Enforce offline mode so HF never attempts a re-download
$env:HF_HUB_OFFLINE = '1'

$modelPath  = 'C:\Models\unsloth--Inkling-2-Mini-GGUF\Inkling-2-Mini-UD-Q4_K_XL.gguf'
$mmprojPath = 'C:\Models\unsloth--Inkling-2-Mini-GGUF\mmproj-BF16.gguf'
$draftPath  = 'C:\Models\unsloth--Inkling-2-Mini-GGUF\dspark-Inkling-2-Mini-Q8_0.gguf'
$serverBin  = 'D:\Github\llama.cpp\build\bin\Release\llama-server.exe'

if (-not (Test-Path -PathType Leaf $modelPath)) {
    Write-Error "Model file not found (or is a directory): $modelPath"
    exit 1
}
if (-not (Test-Path -PathType Leaf $draftPath)) {
    Write-Error "DSpark draft model not found: $draftPath"
    exit 1
}

# Note: keep the flag values below literal (no variables) — llama-swappy derives
# contextSize/slots/reasoning/vision/maxTokens from the uncommented lines of this script.
$serverArgs = @(
    '-m', $modelPath

    '--host', '127.0.0.1'
    '--port', $Port

    '-ngl', 'all'   # all 48 layer applications to VRAM: 15360 MiB model buffer on the 3090 Ti
    '-sm', 'none'   # split mode off: the target model lives on one GPU. The 5060 only holds
                    # mmproj + draft head; splitting MoE layers onto it costs ~35% decode speed
                    # (it is ~4x slower per FLOP and every layer boundary crosses PCIe)
    '-mg', '0'      # main GPU = CUDA0 = RTX 3090 Ti
    '--kv-offload'  # offload all KV to GPU (2176 MiB for the global slots at 256k, q8_0)
    '--fit', 'off'  # we size -c by hand (bench_single.ps1); --fit would shrink it
    '-fa', 'on'     # flash attention

    '-c', '262144'  # 256k = 2^18. ~17 KiB VRAM per token: 2176 MiB (global slots)
                    # + 106 MiB (sliding-window slots) + 29 MiB conv state (RS buffer)
    #'-c', '229376'  # 224k: same ub, frees 544 MiB (free: ~1800 MiB)
    #'-c', '196608'  # 192k: frees 1088 MiB and allows -ub 128 (+11% pp, +10% decode), but a
                    # full-depth prefill then leaves only 394 MiB free -> WDDM paging risk
    '-ctk', 'q8_0', '-ctv', 'q8_0'  # q8 KV cache
    '--parallel', '1'               # number of slots

    # --- vision: projector only on the 5060, never on the 3090 Ti
    '-mm', $mmprojPath
    '--mmproj-offload'
    '-mmdev', 'CUDA1'

    # --- speculative decoding: DSpark draft head (arch "dflash": 3 blocks, block_size 8,
    #     no confidence head, reads target layer features 5/23/41/48 through h_nextn)
    '--spec-type', 'draft-dspark'
    '-md', $draftPath
    '-devd', 'CUDA1'              # draft head on the 5060 too (alternative: 'CUDA0' = 3090 Ti,
                                  # costs ~1 GiB there and lowers the max context)
    '-ngld', 'all'
    '--spec-draft-n-max', '7'     # = block_size - 1 (this draft has sample_from_anchor=false)
    '--spec-draft-p-min', '0'     # required: the draft has no confidence head
    '--spec-draft-n-ubatch', '32' # the draft context only runs 1 + n_max rows

    '--reasoning', 'on'
    '--reasoning-preserve'        # keep thinking traces across turns
    '--jinja'
    '--reasoning-effort', 'medium'  # template maps it to "Thinking effort level: 0.7"
    #'--reasoning-effort' 'high'    # 0.9 = the template default when no level is given
    #'--reasoning-budget', '24576'  # cap thinking tokens

    # sampling defaults from the GGUF (general.sampling.*: temp 1.0, top_k 0, top_p 1.0, min_p 0)
    '--temp', '1.0'
    '--top-p', '1.0'
    '--top-k', '0'
    '--min-p', '0.0'
    '--repeat-penalty', '1.0'

    '-b', '2048'    # logical batch
    '-ub', '64'     # physical ubatch: 64 is the VRAM limit at 256k ctx (see the table above)
    #'-ub', '128'   # only with -c 196608 or less
    '-t', '8'
    '--cache-ram', '16384'  # host prompt cache (np=1): only used when another request steals
                            # the single slot (then the 4.3 GiB KV + conv state is saved instead
                            # of a full re-prefill), so a small limit is rejected
    #'-lv', '4'             # log verbosity
)

& $serverBin @serverArgs

