#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${FOLLOWTABLE_DATA_ROOT:-data}"
OUTPUT_ROOT="${FOLLOWTABLE_OUTPUT_ROOT:-outputs}"
MODEL_GROUP="${FOLLOWTABLE_MODEL_GROUP:-core}"
DATASETS=(TArX IndusTR WQT WTR)

case "$MODEL_GROUP" in
  core)
    MODELS=(
      bm25
      e5-large-v2
      bge-large-en-v1.5
      gritlm-7b
      e5-mistral-7b-instruct
      promptriever-llama2-7b-v1
    )
    ;;
  modern)
    MODELS=(
      qwen3-embedding-0.6b
      qwen3-embedding-8b
      qwen3-embedding-0.6b-instruct
      reasonir-8b
    )
    ;;
  nvembed)
    MODELS=(nv-embed-v2)
    ;;
  instructor)
    MODELS=(instructor-xl)
    ;;
  openai)
    MODELS=(openai-v3-large)
    ;;
  *)
    echo "Unknown FOLLOWTABLE_MODEL_GROUP: $MODEL_GROUP" >&2
    echo "Expected one of: core, modern, nvembed, instructor, openai" >&2
    exit 2
    ;;
esac

if [[ "${FOLLOWTABLE_SKIP_RETRIEVAL:-0}" != "1" ]]; then
  followtable-eval validate-data --data-root "$DATA_ROOT" --datasets "${DATASETS[@]}"

  followtable-eval retrieve \
    --data-root "$DATA_ROOT" \
    --output-root "$OUTPUT_ROOT/retrieval" \
    --datasets "${DATASETS[@]}" \
    --models "${MODELS[@]}"

  for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
      followtable-eval metrics \
        --input "$OUTPUT_ROOT/retrieval/$dataset/$model/final_version/retrieval_scores.json" \
        --k-values 10 50 100
    done
  done
fi

# Rerankers have incompatible dependency profiles. Run this script once per
# reranker environment, for example:
# FOLLOWTABLE_SKIP_RETRIEVAL=1 FOLLOWTABLE_RERANK_MODELS="followir-7b" \
#   bash scripts/reproduce_paper.sh
if [[ -n "${FOLLOWTABLE_RERANK_MODELS:-}" ]]; then
  read -r -a RERANK_MODELS <<< "$FOLLOWTABLE_RERANK_MODELS"
  followtable-eval rerank \
    --data-root "$DATA_ROOT" \
    --datasets "${DATASETS[@]}" \
    --models "${RERANK_MODELS[@]}" \
    --pre-sort-root "$OUTPUT_ROOT/retrieval" \
    --pre-sort-model qwen3-embedding-0.6b-instruct \
    --output-root "$OUTPUT_ROOT/reranking" \
    --top-n 100

  for dataset in "${DATASETS[@]}"; do
    for model in "${RERANK_MODELS[@]}"; do
      followtable-eval metrics \
        --input "$OUTPUT_ROOT/reranking/$dataset/$model/final_version/retrieval_scores.json" \
        --k-values 10 50 100
    done
  done
fi
