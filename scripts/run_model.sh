#!/usr/bin/env bash
# All methods at all keep ratios for one model. Finished runs are skipped.
#   bash scripts/run_model.sh llama3
#   bash scripts/run_model.sh qwen32 --offload
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?usage: run_model.sh <model> [extra compress.py arguments]}; shift
for ratio in 0.8 0.6 0.4 0.2; do
  for method in ftc seq-svd enh-lestd tllm-gen mpifa svd-llm basis; do
    tag=${method}_${model}_${ratio}
    [ -f "outputs/$tag.json" ] && continue
    python compress.py --method $method --model "$model" --ratio $ratio \
      --evals wikitext2,ptb,c4 --save --tag "$tag" "$@"
  done
done
