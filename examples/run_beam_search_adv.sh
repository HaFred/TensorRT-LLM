#!/usr/bin/env bash
# Beam search via LLM API (PyTorch model forward + TRTLLMSampler decode).
#
# TRTLLMSampler routes decoding through GptDecoderBatched -> BeamSearchLayer.cu.
# Default TorchSampler does NOT use BeamSearchLayer (it uses torch.topk instead).
#
# Usage (from repo root or examples/):
#   ./examples/run_beam_search_adv.sh
#
# Optional overrides:
#   MODEL_ID, MODEL_DIR, TP_SIZE, NUM_BEAMS, MAX_TOKENS, PROMPT, NP

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-30B-A3B-Thinking-2507}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_TOKENS="${MAX_TOKENS:-3}"
PROMPT="${PROMPT:-What is 17 + 25? Think step by step.}"
TP_SIZE="${TP_SIZE:-1}"
NP="${NP:-${TP_SIZE}}"

cd "${REPO_ROOT}"

MODEL_DIR_ARG=()
if [[ -n "${MODEL_DIR:-}" ]]; then
    MODEL_DIR_ARG=(--model_dir "${MODEL_DIR}")
else
    MODEL_DIR_ARG=(--model_dir "${MODEL_ID}")
fi

echo "Model:        ${MODEL_DIR:-${MODEL_ID}}"
echo "Sampler:      TRTLLMSampler (-> BeamSearchLayer.cu)"
echo "NUM_BEAMS:    ${NUM_BEAMS}"
echo "MAX_TOKENS:   ${MAX_TOKENS}"
echo "TP_SIZE:      ${TP_SIZE}"
echo "MPI ranks:    ${NP}"
echo

RUN_ARGS=(
    examples/llm-api/quickstart_advanced.py
    "${MODEL_DIR_ARG[@]}"
    --sampler_type TRTLLMSampler
    --max_beam_width "${NUM_BEAMS}"
    --max_tokens "${MAX_TOKENS}"
    --n "${NUM_BEAMS}"
    --max_batch_size 1
    --tp_size "${TP_SIZE}"
    --prompt "${PROMPT}"
    --disable_overlap_scheduler
)

# TRTLLMSampler conflicts with speculative decoding; keep defaults off.
# For 30B MoE you likely need TP_SIZE>1 on a single node, e.g. TP_SIZE=4 NP=4.

if [[ "${NP}" -gt 1 ]]; then
    exec mpirun -n "${NP}" --allow-run-as-root python3 "${RUN_ARGS[@]}"
else
    exec python3 "${RUN_ARGS[@]}"
fi

## How to verify BeamSearchLayer.cu is actually running
# nsys profile -o beam_search \
#   ./examples/run_beam_search_adv.sh
# # Then search the report for "BeamSearchLayer"
# # After building C++ tests
# ./beamSearchLayerTest