#!/usr/bin/env bash
# Measures every listed variant N times, restarting the stack on each variant first.
#   eval/run_all.sh <runs> <label-suffix> <variant>...    e.g. eval/run_all.sh 3 v2 current baseline
set -euo pipefail
cd "$(dirname "$0")/.."
runs="$1"; suffix="$2"; shift 2
for variant in "$@"; do
  dir="$(eval/prepare_variant.sh "$variant")"
  ASSISTANT_DIR="$dir" docker compose up -d --force-recreate rasa action-server >/dev/null 2>&1
  for _ in $(seq 1 72); do curl -sf localhost:5005/version >/dev/null && break; sleep 5; done
  sleep 5
  ASSISTANT_DIR="$dir" eval/measure.sh "$variant" "$runs" "$variant-$suffix"
done
