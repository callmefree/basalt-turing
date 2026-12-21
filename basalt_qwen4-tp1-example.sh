#!/usr/bin/env bash
# Basalt single-card (TP1) launcher - Qwen4-35B-A3B on one Turing GPU (e.g. Tesla T10 16G, sm_75).
#
#   ./basalt_qwen4-tp1-example.sh [start|up|restart|stop|status|log]
#
# Thin wrapper over basalt_qwen4-tp2-nvlink-example.sh: it sets single-card defaults and execs that launcher,
# which selects bin/basalt-tp1 + bin/basalt-vision-tp1 when GPUS names one card (GPUS=0).
#
# Single-card first-test defaults (all overridable from the environment):
#   GPUS=0            one card (the shared launcher omits gpu-mode for a single card)
#   QUANT=iq3s        IQ3_XXS split-native (IQ4_NL experts are 16.875 GiB and do not fit 16G)
#   MAX_CONTEXT=65536 64K context (16G cannot hold 1M int8 KV; ~0.91 GiB at 64K)
#   EXPERT_RAM_GIB=4  host expert budget (16G exclusive; lower VRAM budget needs more, e.g. 9 for ~10G)
#   PFX_ATTN_I8=0     keep the engine's sm_75 guard (the shared launcher would force 1)
#   PF_PASS=2         fewer prefill staging copies (shared launcher default 4 is dual-card)
#   CONV_CACHE_MIB=0  no 4 GiB parked-conversation buffer on the first smoke test
#   VISION=0          text-only bring-up (the vision sidecar can be enabled later)
#   GRAMMAR=0         grammar off for the baseline
#   DRAFT=none        draft off first; then DRAFT=mtp SPEC=3, then DRAFT=dflash2 for speed runs
# Any other variable (BASE, PORT, HOST, ENGINE, ...) passes through unchanged.
#
set -euo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GPUS="${GPUS:-0}"
export QUANT="${QUANT:-iq3s}"
export MAX_CONTEXT="${MAX_CONTEXT:-65536}"
export EXPERT_RAM_GIB="${EXPERT_RAM_GIB:-4}"
export PFX_ATTN_I8="${PFX_ATTN_I8:-0}"
export PF_PASS="${PF_PASS:-2}"
export CONV_CACHE_MIB="${CONV_CACHE_MIB:-0}"
export VISION="${VISION:-0}"
export GRAMMAR="${GRAMMAR:-0}"
export DRAFT="${DRAFT:-none}"
exec "$SELF_DIR/basalt_qwen4-tp2-nvlink-example.sh" "$@"
