#!/usr/bin/env bash
# Stage the FULL NVIDIA user-space (CUDA + Vulkan/RTX) matching the LOADED kernel module into
# .tools/nvidia/<version>-full/ so Isaac Sim's renderer and GPU PhysX start although the
# system libraries are newer than the module (see docs/TROUBLESHOOTING.md). Extracts files
# from NVIDIA's public driver package; installs nothing system-wide. Unneeded after a reboot.
set -euo pipefail
cd "$(dirname "$0")/../.."
V="$(cat /sys/module/nvidia/version)"
D="$PWD/.tools/nvidia/$V-full"
[[ -e "$D/orimiru_nvidia_icd.json" ]] && { echo "already staged: $D"; exit 0; }
mkdir -p "$D" .tools/nvidia/dl && cd .tools/nvidia/dl
curl -fsSLO "https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run"
sh "NVIDIA-Linux-x86_64-$V.run" --extract-only --target extracted >/dev/null
cp -a extracted/*.so* extracted/nvidia-smi extracted/LICENSE "$D/"
cd .. && rm -rf dl && cd "$D"
# keep only NVIDIA's own libraries; the vendor-neutral GL dispatch stays the system's
rm -f libEGL.so* libGL.so* libGLX.so.0 libGLdispatch.so.0 libGLESv1_CM.so* libGLESv2.so* libglxserver* libnvidia-gtk* libOpenGL*
for f in *.so."$V"; do
  so="$(objdump -p "$f" | awk '/SONAME/{print $2}')"
  [[ -n "$so" && "$so" != "$f" ]] && ln -sf "$f" "$so"
  [[ -e "${f%%.so.*}.so" ]] || ln -sf "$f" "${f%%.so.*}.so"
done
printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s/libGLX_nvidia.so.0","api_version":"1.4.312"}}\n' "$D" > orimiru_nvidia_icd.json
echo "staged $D"
