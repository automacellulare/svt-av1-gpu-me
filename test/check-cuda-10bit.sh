#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause-Clear
# Run after building the encoder with -DSVT_GPU_ME=ON.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
bin=${1:-"$root/Bin/Release"}
ffmpeg=${FFMPEG:-ffmpeg}
probe=${FFPROBE:-ffprobe}
nvcc=${NVCC:-nvcc}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

"$nvcc" -std=c++14 -O2 -arch="${CUDA_ARCH:-sm_86}" -I"$root/Source/Lib/Codec" \
    "$root/test/CudaMePrecision.cpp" "$bin/libGPU_ME_LIB.a" -o "$tmp/oracle"
timeout -k 5 120 "$tmp/oracle"

# Include a partial edge block and more than one temporal hierarchy.
"$ffmpeg" -nostdin -loglevel error -f lavfi -i 'testsrc2=size=320x180:rate=30:duration=2,format=yuv420p10le' \
    -strict -1 "$tmp/in.y4m"
if ! timeout -k 5 180 env SVT_GPU_ME=1 SVT_GPU_ME_10BIT=1 SVT_GPU_ME_TF=1 SVT_GPU_MD_PRUNE=0 \
    "$bin/SvtAv1EncApp" -i "$tmp/in.y4m" --preset 4 --crf 35 --lp 2 -b "$tmp/out.ivf" >"$tmp/log" 2>&1; then
    cat "$tmp/log" >&2
    exit 1
fi
grep -E '\[GPU_ME\] native-10 pairs open=[1-9][0-9]* tf=[1-9][0-9]*' "$tmp/log"
grep -E '\[GPU_ME\] pairs: [1-9][0-9]* .*, 0 acquire fails' "$tmp/log"
"$ffmpeg" -nostdin -v error -xerror -i "$tmp/out.ivf" -f null -
result=$("$probe" -v error -count_frames -select_streams v:0 \
    -show_entries stream=codec_name,width,height,pix_fmt,nb_read_frames -of csv=p=0 "$tmp/out.ivf")
echo "$result"
[[ "$result" == "av1,320,180,yuv420p10le,60" ]]
