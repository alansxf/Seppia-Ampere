#!/usr/bin/env bash
set -eu
if [[ $# != 4 || ! -x $2 || ! -f $3 || ! -d $4 ]]; then
  echo "Usage: $0 iq4|xl EXECUTABLE FIRST_GGUF DFLASH2_DIR" >&2
  exit 2
fi
extra=()
case "$1" in
  iq4) chunk=8192 ;;
  xl) chunk=4096; extra=(--spill-mode gpu) ;;
  *) echo "Expected iq4 or xl" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,0}"
export SEPPIA_LAB_SPEC=1 SEPPIA_LAB_LINK=overlap SEPPIA_LAB_CAP=64
export SEPPIA_LAB_REMOTE=14,0,2,18,39,1,13,23,5,22,4,12,35,3,33,25,36,9,34,8
export SEPPIA_LAB_RELAY=both SEPPIA_LAB_IDLE=trim SEPPIA_LAB_SHORT=keep
export SEPPIA_LAB_GDN=both SEPPIA_LAB_WL=once
exec "$2" serve "$3" --host 127.0.0.1 --port 52155 --device 0 --embed-host \
  --vram-budget 15552MiB --quant kv=seal4 --ctx 1048576 --kv-resident off \
  --max-batch 1 --prefill-chunk "$chunk" --vram-reserve 256MiB \
  --drafter dflash2 --drafter-path "$4" --draft-tokens 7 "${extra[@]}"
