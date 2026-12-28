#!/usr/bin/env bash
# Stage NVIDIA user-space libraries that match the LOADED kernel module into
# .tools/nvidia/<version>/ — a no-root workaround for "Driver/library version mismatch"
# after a driver upgrade without reboot. Downloads NVIDIA's public driver package and
# extracts a few libraries; installs nothing system-wide. Rebooting makes it unnecessary.
set -euo pipefail
cd "$(dirname "$0")/.."
V="$(cat /sys/module/nvidia/version)"
DEST=".tools/nvidia/$V"
[[ -e "$DEST/libcuda.so.1" ]] && { echo "already staged: $DEST"; exit 0; }
mkdir -p .tools/nvidia && cd .tools/nvidia
RUN="NVIDIA-Linux-x86_64-$V.run"
curl -fsSLO "https://download.nvidia.com/XFree86/Linux-x86_64/$V/$RUN"
sh "$RUN" --extract-only --target extracted >/dev/null
mkdir -p "$V"
( cd extracted && cp -a nvidia-smi "libcuda.so.$V" "libnvidia-ml.so.$V" "libnvidia-nvvm.so.$V" \
    "libnvidia-ptxjitcompiler.so.$V" "libnvidia-gpucomp.so.$V" "libnvidia-cfg.so.$V" "../$V/" )
( cd "$V" && ln -sf "libcuda.so.$V" libcuda.so.1 && ln -sf "libnvidia-ml.so.$V" libnvidia-ml.so.1 \
    && ln -sf "libnvidia-ptxjitcompiler.so.$V" libnvidia-ptxjitcompiler.so.1 \
    && ln -sf "libnvidia-nvvm.so.$V" libnvidia-nvvm.so.4 && ln -sf "libnvidia-nvvm.so.$V" libnvidia-nvvm.so )
rm -rf extracted "$RUN"
echo "staged $DEST"
