#!/usr/bin/env bash
# Install Node.js into .tools/ (project-local, git-ignored). Never touches global installs.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="$(cat .node-version)"
if [[ -x .tools/node/bin/node && "$(.tools/node/bin/node --version)" == "$VERSION" ]]; then
  echo "node $VERSION already installed in .tools/"; exit 0
fi
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) PLAT=linux-x64 ;;
  Linux-aarch64) PLAT=linux-arm64 ;;
  Darwin-arm64) PLAT=darwin-arm64 ;;
  *) echo "unsupported platform; install Node $VERSION yourself and put it on PATH"; exit 1 ;;
esac
mkdir -p .tools && cd .tools
TARBALL="node-$VERSION-$PLAT.tar.xz"
curl -fsSLO "https://nodejs.org/dist/$VERSION/$TARBALL"
curl -fsSL "https://nodejs.org/dist/$VERSION/SHASUMS256.txt" | grep " $TARBALL\$" | sha256sum -c -
tar xf "$TARBALL" && rm "$TARBALL"
ln -sfn "node-$VERSION-$PLAT" node
echo "installed node $(./node/bin/node --version) into .tools/"
