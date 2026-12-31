# Experimental native 10-bit CUDA motion estimation

This opt-in path uses all ten luma bits for hierarchical and full-pixel
motion search, including searches requested by temporal filtering. The
rest of SVT-AV1 still runs on the CPU. Set both variables before starting
the process. Without the second variable a 10-bit encode can still use
the original eight-bit motion search.

## Reproduce the Linux smoke test

Tested with GCC 13, CUDA Toolkit 12.8, CMake 3.28 and an RTX A5000 Laptop.
The explicit Ampere target permits compilation on a host without a driver.
The test itself requires a working GPU, FFmpeg and ffprobe. Use a fresh
build directory in a separate checkout.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSVT_GPU_ME=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_SHARED_LIBS=OFF \
    -DCOMPILE_C_ONLY=ON -DSVT_AV1_LTO=OFF -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build build-cuda -j 6
bash test/check-cuda-10bit.sh
```

For an optimized CPU build, install NASM and use a clean build with SIMD
enabled before making speed comparisons. To encode a separate sample
with a new output name, run the following command.

```sh
SVT_GPU_ME=1 SVT_GPU_ME_10BIT=1 SVT_GPU_MD_PRUNE=0 \
    Bin/Release/SvtAv1EncApp -i input-420p10.y4m --crf 35 --preset 4 --lp 2 -b result.ivf
```

Look for the `[GPU_ME] native-10 pairs` counters. The open count covers
open-loop search and the tf count covers temporal-filter searches.
A 10-bit output format alone cannot confirm the precision of motion search.
A zero tf count may be expected when temporal filtering is disabled.
These counts track computed pairs, not the number of blocks ultimately
selected by SVT. Static blocks may still use the CPU path.

## Data flow and validation

- Copy the packed two-bit luma plane into the picture-analysis reference
  at analysis time. Refresh it after temporal filtering. Keep it alive for
  as long as the corresponding high eight bits.
- Upload both planes on demand. Reconstruct samples in 16-bit lanes, pad
  by edge replication and downsample at full precision. Keep cached
  pre-filter and post-filter pictures separate.
- Compare two samples per packed SAD instruction. Scale the motion penalty
  by four and select winners using 32-bit costs. Remove the penalty before
  rounding the SAD to the scale used by the existing CPU heuristics.
- Compare motion vectors and costs at all 85 output positions per block
  with a scalar reference. The cases include a one-pixel shift with only
  the two low bits varying, random data, extreme contrast and 8-bit data.
  The test also covers independent strides, missing low bits and partial edges.

## Limits

The ten-bit path skips asynchronous prefetch to keep both source planes
valid. It can be slower and uses more device memory than the byte path.
Use one encoder session per process because the original caches are global.
Resolution changes, missing reference data and unsupported resizing can
trigger CPU fallback. The test targets fixed-resolution YUV 4:2:0.
The Vulkan backend has no native 10-bit search in this branch.
There are no claims about speed, quality or file size on real material.
