#!/usr/bin/env bash
# Builds a runnable assistant directory for a named version under eval/.variants/<name>.
#   baseline  the original assistant, snapshotted in eval/baseline/assistant (with per-conversation mock isolation)
#   current   the working tree
# Then:  ASSISTANT_DIR=eval/.variants/<name>/assistant docker compose up -d --force-recreate rasa action-server
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: eval/prepare_variant.sh baseline|current}"
out="eval/.variants/$name"
rm -rf "$out" && mkdir -p "$out"
case "$name" in
  baseline)
    cp -R eval/baseline/assistant "$out/assistant"
    ;;
  current)
    cp -R assistant "$out/assistant"
    ;;
  *) echo "unknown variant: $name" >&2; exit 1 ;;
esac
rm -rf "$out/assistant/models" "$out/assistant/.rasa" "$out/assistant/tests"
cp -R eval/golden/e2e "$out/assistant/tests"
echo "$PWD/$out/assistant"
