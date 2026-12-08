#!/usr/bin/env bash
set -euo pipefail
trap 'echo "PIPELINE_FAILED $(date -u)"' ERR
cd ~/ChatGeo-Magi
set -a
. ~/chat-geo-magi/.env
set +a
export HF_HUB_OFFLINE=1
PYTHON=~/ai/bin/python
WORK=revision_workspace/balanced_50q
INDEX=revision_workspace/final_retrieval_revision/indexes/expanded_stella_s2p_cosine
MANIFEST=$INDEX/indexed_manifest.json
stage() { [ -f "$WORK/.done_$1" ] && { echo "SKIP $1 (already done)"; return 1; }; echo "STAGE $1 $(date -u)"; }
mark() { touch "$WORK/.done_$1"; }
EMBEDDING=/home/ext_mina7708_colorado_edu/.cache/huggingface/hub/models--NovaSearch--stella_en_1.5B_v5/snapshots/7817065102fd9e1b031fe874e910c01f40b2f001

if stage annotate; then
  $PYTHON evaluation/goldens.py --stage annotate --manifest $MANIFEST --frozen $WORK/frozen_questions.json --index $INDEX --embedding-path $EMBEDDING
  mark annotate
fi

if stage retrieval; then
  $PYTHON evaluation/build_public_index.py --skip-build --embedding-path $EMBEDDING --index $INDEX --benchmark evaluation/benchmarks/retrieval.json --output $WORK/retrieval --results-dir evaluation/results
  mark retrieval
fi

if stage inference; then
  $PYTHON evaluation/run_revision_inference.py --experiment ablation --execute-inference --model gpt-oss:20b --model-digest 17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7 --index $INDEX --embedding-path $EMBEDDING --manifest $MANIFEST --experiment-version balanced_50q_v2 --output $WORK/inference
  mark inference
fi

if stage judge; then
  $PYTHON evaluation/openai_reference_judge.py --inputs no_rag=$WORK/inference/judge_inputs.json:no_rag rag_15doc=$WORK/inference/judge_inputs.json:rag --output $WORK/openai_judged --results-dir evaluation/results --benchmark evaluation/benchmarks/retrieval.json --traces $WORK/inference
  mark judge
fi

curl -s localhost:11434/api/generate -d '{"model":"gpt-oss:20b","keep_alive":0}' > /dev/null || true
echo "PIPELINE_DONE $(date -u)"
