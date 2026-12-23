#!/usr/bin/env bash
# Full pipeline: prep, both trainings, sample synthesis, benchmark, evaluation, results.json.
# Safe to rerun after an interruption: finished stages are skipped and training resumes.
#
#   NAME            run name, output goes to runs/NAME             (default: default)
#   ACOUSTIC_HOURS  wall-clock budget for the acoustic model       (default: 6)
#   VOCODER_HOURS   wall-clock budget for the vocoder              (default: 4)
#   DATA_DIR        downloads and cached features                  (default: data)
#   LIMIT           only use the first N utterances (smoke runs)   (default: all)
#   DEVICE          training device, empty means mps when present  (default: empty)
#   SKIP_EVAL       set to 1 to skip the speech recognition step
set -euo pipefail
cd "$(dirname "$0")/.."

NAME="${NAME:-default}"
ACOUSTIC_HOURS="${ACOUSTIC_HOURS:-6}"
VOCODER_HOURS="${VOCODER_HOURS:-4}"
DATA_DIR="${DATA_DIR:-data}"
RUN="runs/${NAME}"
if [ -n "${LIMIT:-}" ]; then
  FEATURES="${DATA_DIR}/features/limit${LIMIT}"
else
  FEATURES="${DATA_DIR}/features/full"
fi
DEVICE_ARGS=()
[ -n "${DEVICE:-}" ] && DEVICE_ARGS=(--device "${DEVICE}")

mkdir -p "${RUN}"
exec > >(tee -a "${RUN}/pipeline.log") 2>&1
echo "== run ${NAME}: acoustic ${ACOUSTIC_HOURS} h, vocoder ${VOCODER_HOURS} h"

if [ ! -f "${FEATURES}/manifest.jsonl" ]; then
  echo "== prep"
  uv run banshee prep --data-dir "${DATA_DIR}" --name "$(basename "${FEATURES}")" ${LIMIT:+--limit "${LIMIT}"}
fi

echo "== train acoustic"
uv run banshee train-acoustic --features "${FEATURES}" --out "${RUN}/acoustic" \
  --hours "${ACOUSTIC_HOURS}" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"}

echo "== train vocoder"
uv run banshee train-vocoder --features "${FEATURES}" --out "${RUN}/vocoder" \
  --hours "${VOCODER_HOURS}" ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"}

echo "== samples"
mkdir -p "${RUN}/samples"
i=0
while IFS= read -r line; do
  i=$((i + 1))
  uv run banshee synth --run "${RUN}" --cmudict "${DATA_DIR}/cmudict.dict" --stream \
    --text "${line}" --out "${RUN}/samples/sample${i}.wav"
done <<'TEXTS'
The quick brown fox jumps over the lazy dog.
Printing, in the only sense with which we are at present concerned, differs from most of the arts and crafts.
Why does it take so long? Nobody knows for sure.
TEXTS

echo "== bench"
uv run banshee bench --run "${RUN}" --cmudict "${DATA_DIR}/cmudict.dict" --json "${RUN}/bench.json"

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  echo "== eval"
  uv run --extra eval banshee eval --run "${RUN}" --cmudict "${DATA_DIR}/cmudict.dict" \
    --features "${FEATURES}" || echo "eval failed, results.json will report it as null"
fi

uv run banshee results --run "${RUN}"
echo "== done, see ${RUN}/results.json"
