#!/usr/bin/env bash
# Runs the two bundled examples.
#   scripts/run_examples.sh                      # replay the stored model replies (no key, no network)
#   scripts/run_examples.sh claude-haiku-5-5     # call a model again (results in radcontour_output/examples_<model>/)
#   BASE_URL=http://localhost:8000/v1 scripts/run_examples.sh <served-model>    # a local OpenAI-compatible server
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then
  for ex in sarcoma_mri chest_ct; do radcontour example "$ex" --offline; done
  exit 0
fi
MODEL="$1"; shift
OUT="radcontour_output/examples_$(echo "$MODEL" | tr '/:' '__')"
for ex in sarcoma_mri chest_ct; do
  radcontour example "$ex" --model "$MODEL" -o "$OUT/$ex" ${BASE_URL:+--base-url "$BASE_URL"} "$@"
done
