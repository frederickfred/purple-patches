#!/bin/bash
# Build dist/Excerpts.app and dist/Excerpts-macOS.zip. Used by GitHub Actions and locally:
#   PYTHON=python3.13 packaging/build_mac_app.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

"$PY" -m pip install --quiet -r requirements.txt pyinstaller
mkdir -p build
"$PY" -c "import pathlib, excerpts_app; excerpts_app.make_icon(pathlib.Path('build/Excerpts.icns'))"
"$PY" -m PyInstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller packaging/Excerpts.spec
# PyInstaller signs ad hoc; re-sign the whole bundle so macOS accepts it as one app
codesign --force --deep --sign - dist/Excerpts.app
ditto -c -k --keepParent dist/Excerpts.app dist/Excerpts-macOS.zip
echo "built dist/Excerpts.app and dist/Excerpts-macOS.zip"
