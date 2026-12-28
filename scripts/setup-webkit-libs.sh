#!/usr/bin/env bash
# Playwright's WebKit needs a few codec libraries Ubuntu 22.04 does not ship by default.
# Instead of `sudo playwright install-deps`, download the .debs and unpack them into
# .tools/webkit-libs/ (git-ignored). Nothing is installed system-wide.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=.tools/webkit-libs
[[ -e $DEST/gst-plugins/libgstlibav.so ]] && { echo "already staged: $DEST"; exit 0; }
command -v apt-get >/dev/null || { echo "not a Debian/Ubuntu host — install WebKit deps your own way"; exit 0; }
mkdir -p $DEST/debs $DEST/lib $DEST/gst-plugins && cd $DEST/debs
WANT="libgstreamer-plugins-bad1.0-0 libavif13 libx264-163 libdav1d5 libgav1-0 libaom3 libyuv0 gstreamer1.0-libav"
ALL=$(apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks --no-replaces --no-enhances $WANT | grep -E '^\w' | sort -u)
NEED=""; for p in $ALL; do dpkg -s "$p" >/dev/null 2>&1 || NEED="$NEED $p"; done
apt-get download $NEED
for d in *.deb; do dpkg -x "$d" ../root; done
cd ..
find root -path '*gstreamer-1.0*' -name '*.so' -exec cp -a {} gst-plugins/ \;
find root -name '*.so*' -not -path '*gstreamer-1.0*' -exec cp -an {} lib/ \;
[[ -e lib/libx264.so ]] || ln -s libx264.so.163 lib/libx264.so
rm -rf debs root
echo "staged $DEST"
