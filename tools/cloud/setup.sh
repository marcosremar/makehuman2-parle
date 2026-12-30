#!/usr/bin/env bash
# Sets up a fresh Linux machine (Ubuntu 24.04, run as root) for the cartoon chain and the editor, in one go. Safe to run twice.
#   bash tools/cloud/setup.sh && source ~/toon-env.sh
#   xvfb-run -a python tools/toon_tests.py test_toon_ test_editor_
# Network used: Ubuntu's mirrors, PyPI and download.blender.org. No paid service.
set -euo pipefail

VERSION=4.5.16                                   # the same as on the owner's PC
TOOLS="$HOME/tools"
BLENDER_DIR="$TOOLS/blender-$VERSION-linux-x64"
URL="https://download.blender.org/release/Blender4.5"

apt-get update -qq || echo "apt-get update had errors; going on with what there is"
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12 python3.12-venv curl xz-utils xvfb xauth \
  libegl1 libegl-mesa0 libgl1 libglx-mesa0 libgl1-mesa-dri libfontconfig1 libdbus-1-3 fonts-dejavu-core \
  libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
  libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6

if [ ! -x "$BLENDER_DIR/blender" ]; then
  work=$(mktemp -d)
  name="blender-$VERSION-linux-x64.tar.xz"
  curl -fsS --retry 4 -o "$work/$name" "$URL/$name"
  curl -fsS --retry 4 -o "$work/sums" "$URL/blender-$VERSION.sha256"
  (cd "$work" && grep " $name\$" sums | sha256sum -c -)
  mkdir -p "$TOOLS"
  tar -xJf "$work/$name" -C "$TOOLS"
  rm -rf "$work"
fi

# Python 3.12 and numpy below 2.5: Python 3.13 strips the indentation of docstrings (test_toon_outfits reads one),
# and numpy 2.5 no longer crosses two-dimensional vectors (test_toon_tailor does).
[ -x "$HOME/venv/bin/python" ] || python3.12 -m venv "$HOME/venv"
"$HOME/venv/bin/pip" install -q "numpy<2.5" "scipy>=1.11" pillow opencv-python-headless "PySide6>=6.5" "PyOpenGL>=3.1" psutil pytest

cat > "$HOME/toon-env.sh" <<ENV
export PATH="$HOME/venv/bin:\$PATH"
export TOON_BLENDER="$BLENDER_DIR/blender"
export TOON_SLOT=""
export TOON_OUT="$HOME/toon-out"
ENV

"$BLENDER_DIR/blender" -b --factory-startup --python-expr "import bpy; print('Blender', bpy.app.version_string)" | head -1
"$HOME/venv/bin/python" -c "import numpy, PySide6; print('numpy', numpy.__version__, 'PySide6', PySide6.__version__)"
echo "ready: source ~/toon-env.sh"
