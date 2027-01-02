#!/bin/bash
# one job after the other from $1 (one command a line; lines may be added while it runs). $1.log: what ran, when, how it ended. Ends when $1.stop exists.
Q=$1; n=0; cd /workspace/myproject/concept-shapes; . .venv/bin/activate; export HF_HOME=/workspace/.hf_home HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
while [ ! -e "$Q.stop" ]; do
  n=$((n+1)); while [ "$(wc -l < "$Q")" -lt "$n" ]; do [ -e "$Q.stop" ] && exit; sleep 2; done
  c=$(sed -n "${n}p" "$Q"); [ -z "$c" ] && continue; echo "$(date -u +%T) start $n: $c" >> "$Q.log"; t=$SECONDS; bash -o pipefail -c "$c"; rc=$?; echo "$(date -u +%T) end $n: code $rc after $((SECONDS-t)) s$([ $rc -ne 0 ] && echo "  <<< FAILED")" >> "$Q.log"
done
