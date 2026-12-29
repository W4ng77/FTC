#!/usr/bin/env bash
# Component ablations of FTC for one model. Finished runs are skipped.
#   bash scripts/run_ablations.sh llama3
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?usage: run_ablations.sh <model>}
run() {
  local name=$1 ratio=$2; shift 2
  local tag=ablation_${name}_${model}_${ratio}
  [ -f "outputs/$tag.json" ] || python compress.py --method ftc --model "$model" --ratio "$ratio" --tag "$tag" "$@"
}
for ratio in 0.6 0.2; do
  run full            $ratio
  run head-concat     $ratio --layout head-concat
  run repeat-expand   $ratio --layout repeat-expand
  run no-joint        $ratio --no-joint
  run no-whitening    $ratio --no-whiten
  run no-slice-norm   $ratio --no-slice-norm
  run no-sequential   $ratio --no-sequential
  run no-anchor       $ratio --anchor 0
  run no-o-target     $ratio --no-o-target
  run dense-core      $ratio --core dense
done
