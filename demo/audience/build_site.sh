#!/usr/bin/env bash
# Build the JupyterLite site for the audience notebook into ./_site (upload that folder to your website).
# Needs uv. Python runs in the visitors' browsers (Pyodide, loaded from cdn.jsdelivr.net).
set -euo pipefail
cd "$(dirname "$0")"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp mia_audience.ipynb mia_data.npz "$STAGE"/

rm -rf _site .jupyterlite.doit.db
uvx --python 3.12 --from "jupyterlite-core==0.8.7" --with "jupyterlite-pyodide-kernel==0.8.7" --with jupyter-server \
    jupyter lite build --contents "$STAGE" --output-dir _site

echo
echo "Site built in $(pwd)/_site ($(du -sh _site | cut -f1))."
echo "Audience link: <your-site>/notebooks/index.html?path=mia_audience.ipynb"
echo "Test locally:  python -m http.server -d _site 8000  ->  http://localhost:8000/notebooks/index.html?path=mia_audience.ipynb"
