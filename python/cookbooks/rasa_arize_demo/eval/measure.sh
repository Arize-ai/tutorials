#!/usr/bin/env bash
# Measures one assistant version N times against the golden set.
#   eval/measure.sh <variant> <runs> [label]
# Per run r: Rasa e2e suite (results + coverage) and the golden conversations played into Arize
# with session ids "<label>-r<r>-<case_id>" (label defaults to the variant). The assistant must
# already be running as <variant>. Use a new label per measurement so Arize sessions never merge.
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:?variant}"; runs="${2:-3}"; name="${3:-$variant}"
mkdir -p "eval/results/$name"
for r in $(seq 1 "$runs"); do
  label="$name-r$r"
  echo "== $label: rasa e2e ($(date -u +%H:%M:%S))"
  docker compose exec -T rasa rasa test e2e tests/ --endpoints endpoints.yml \
    -o "eval_out/$label" --coverage-report --coverage-output-path "eval_out/$label/coverage" \
    > "eval/results/$name/$label-e2e.log" 2>&1 || true
  rm -rf "eval/results/$name/$label" && cp -R "eval/.variants/$variant/assistant/eval_out/$label" "eval/results/$name/$label"
  grep -E "[0-9]+ failed, [0-9]+ passed|[0-9]+ passed" "eval/results/$name/$label-e2e.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g'
  echo "== $label: golden conversations to Arize ($(date -u +%H:%M:%S))"
  date -u +%Y-%m-%dT%H:%M:%SZ > "eval/results/$name/$label.start"
  .venv/bin/python eval/run_golden.py "$label" > "eval/results/$name/$label-golden.log"
  date -u +%Y-%m-%dT%H:%M:%SZ > "eval/results/$name/$label.end"
done
echo "== done $(date -u +%H:%M:%S)"
