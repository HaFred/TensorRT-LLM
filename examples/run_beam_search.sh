#!/usr/bin/env bash
# Launch legacy TensorRT run.py with beam search.
#
# Prerequisites:
#   1. A TensorRT-LLM engine built with max_beam_width >= NUM_BEAMS (via trtllm-build).
#   2. HF weights for the tokenizer (resolved from HF_HOME by default).
#
# Qwen3 models are documented for the PyTorch backend only; run.py needs a TensorRT
# engine. Set ENGINE_DIR to your built engine path before running.
#
# To hit BeamSearchLayer.cu without building an engine, prefer run_beam_search_adv.sh
# (--sampler_type TRTLLMSampler on the PyTorch backend).
#
# Usage:
#   export ENGINE_DIR=/path/to/trt_engine
#   ./run_beam_search.sh
#
# Optional overrides:
#   MODEL_ID, MODEL_DIR, HF_HOME, ENGINE_DIR, NUM_BEAMS, MAX_OUTPUT_LEN,
#   INPUT_TEXT, NP (MPI ranks for multi-GPU engines)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-30B-A3B-Thinking-2507}"
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_OUTPUT_LEN="${MAX_OUTPUT_LEN:-3}"
INPUT_TEXT="${INPUT_TEXT:-What is 17 + 25? Think step by step.}"
NP="${NP:-1}"

resolve_model_dir() {
    if [[ -n "${MODEL_DIR:-}" ]]; then
        echo "${MODEL_DIR}"
        return
    fi

    # Try huggingface_hub snapshot (respects HF_HOME / HF_HUB_CACHE).
  if command -v python3 >/dev/null 2>&1; then
        local resolved
        resolved="$(python3 - <<'PY' "${MODEL_ID}" "${HF_HOME}"
import os
import sys

model_id = sys.argv[1]
os.environ.setdefault("HF_HOME", sys.argv[2])

try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit(1)

path = snapshot_download(model_id, local_files_only=True)
print(path)
PY
)" || true
        if [[ -n "${resolved}" && -d "${resolved}" ]]; then
            echo "${resolved}"
            return
        fi
    fi

    # Fallback: standard HF hub cache layout.
    local cache_name="models--$(echo "${MODEL_ID}" | tr '/' '--')"
    local cache_root="${HF_HOME}/hub/${cache_name}"
    if [[ -d "${cache_root}/snapshots" ]]; then
        local snapshot
        snapshot="$(ls -1 "${cache_root}/snapshots" 2>/dev/null | head -1)"
        if [[ -n "${snapshot}" && -d "${cache_root}/snapshots/${snapshot}" ]]; then
            echo "${cache_root}/snapshots/${snapshot}"
            return
        fi
    fi

    echo "ERROR: Could not find ${MODEL_ID} under HF_HOME=${HF_HOME}." >&2
    echo "Set MODEL_DIR to the local checkpoint directory, or download with:" >&2
    echo "  huggingface-cli download ${MODEL_ID}" >&2
    exit 1
}

MODEL_DIR="$(resolve_model_dir)"

if [[ -z "${ENGINE_DIR:-}" ]]; then
    echo "ERROR: ENGINE_DIR is not set." >&2
    echo "run.py requires a pre-built TensorRT engine (legacy workflow)." >&2
    echo "Example:" >&2
    echo "  export ENGINE_DIR=/path/to/trt_engine_built_with_max_beam_width_${NUM_BEAMS}" >&2
    exit 1
fi

if [[ ! -d "${ENGINE_DIR}" ]]; then
    echo "ERROR: ENGINE_DIR does not exist: ${ENGINE_DIR}" >&2
    exit 1
fi

echo "Model:          ${MODEL_ID}"
echo "MODEL_DIR:      ${MODEL_DIR}"
echo "ENGINE_DIR:     ${ENGINE_DIR}"
echo "NUM_BEAMS:      ${NUM_BEAMS}"
echo "MAX_OUTPUT_LEN: ${MAX_OUTPUT_LEN}"
echo "MPI ranks:      ${NP}"
echo

RUN_ARGS=(
    run.py
    --engine_dir "${ENGINE_DIR}"
    --tokenizer_dir "${MODEL_DIR}"
    --max_output_len "${MAX_OUTPUT_LEN}"
    --num_beams "${NUM_BEAMS}"
    --input_text "${INPUT_TEXT}"
    --temperature 1.0
    --top_k 1
    --top_p 0.0
    --early_stopping 1
)

# Beam search with num_beams > 1 requires the C++ session (default when bindings exist).
# Do not pass --use_py_session.

if [[ "${NP}" -gt 1 ]]; then
    exec mpirun -n "${NP}" --allow-run-as-root python3 "${RUN_ARGS[@]}"
else
    exec python3 "${RUN_ARGS[@]}"
fi
