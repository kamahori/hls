#!/bin/sh
# Build libhls_launch_audit.so against the CUDA toolkit's CUPTI.
#   build.sh [OUTPUT]   (default: ./libhls_launch_audit.so)
# CUDA_HOME defaults to /usr/local/cuda. The newest CUpti_ActivityKernelN the headers
# declare is the record layout the library reads, so the same source builds on any
# CUDA 12 or 13 toolkit.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-libhls_launch_audit.so}
cuda=${CUDA_HOME:-/usr/local/cuda}
inc=""
for d in "$cuda/extras/CUPTI/include" "$cuda/targets/x86_64-linux/include" "$cuda/include"; do
  [ -f "$d/cupti_activity.h" ] && inc="$inc -I$d"
done
[ -n "$inc" ] || { echo "no cupti_activity.h under $cuda" >&2; exit 1; }
lib=""
for d in "$cuda/extras/CUPTI/lib64" "$cuda/targets/x86_64-linux/lib" "$cuda/lib64"; do
  [ -e "$d/libcupti.so" ] && { lib="-L$d"; break; }
done
[ -n "$lib" ] || { echo "no libcupti.so under $cuda" >&2; exit 1; }
record=$(cat $(for d in $inc; do echo "${d#-I}"/cupti_activity*.h; done) 2>/dev/null \
  | sed -n 's/^} \(CUpti_ActivityKernel[0-9]*\);.*/\1/p' | sort -V | tail -n 1)
[ -n "$record" ] || { echo "no CUpti_ActivityKernelN in the CUPTI headers" >&2; exit 1; }
${CC:-cc} -O2 -shared -fPIC -Wall -Wextra $inc -DHLS_KERNEL_RECORD="$record" \
  "$here/hls_launch_audit.c" -o "$out" $lib -lcupti -lpthread
echo "$out ($record)"
