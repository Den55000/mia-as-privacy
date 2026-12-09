#!/usr/bin/env bash
# Start the live demo: Jupyter Lab with the project's venv, with suspend/sleep blocked
# for as long as it runs. Stop it with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")"
VENV=../code/.venv/bin

if [[ "${1:-}" == "--check" ]]; then
    # Dry run: execute every cell and write a static HTML backup (mia_demo.html).
    # Section 7 uses the stand-in photo instead of the webcam (override with PHOTO_FILE=...).
    export PHOTO_FILE="${PHOTO_FILE:-$HOME/Downloads/photo1.jpg}"
    "$VENV/jupyter" nbconvert --to notebook --execute mia_demo.ipynb --output mia_demo.executed.ipynb
    "$VENV/jupyter" nbconvert --to html mia_demo.executed.ipynb --output mia_demo
    echo "All cells ran. Backup: $(pwd)/mia_demo.html"
    exit 0
fi

# Performance power profile while the demo runs (section 7 trains ~23 s instead of ~50 s
# in power-saver); the previous profile comes back when Jupyter exits.
exec systemd-inhibit --what=sleep:idle:handle-lid-switch --why="MIA live demo" \
    powerprofilesctl launch -p performance -r "MIA live demo" -- \
    "$VENV/jupyter" lab mia_demo.ipynb
