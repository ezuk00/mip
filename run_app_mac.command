#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3.12 >/dev/null 2>&1; then
  echo "Python 3.12 is required. Install it, then run this script again."
  read -r -p "Press Enter to close..."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  python3.12 -m venv .venv
fi

".venv/bin/python" -m pip install --upgrade pip
".venv/bin/python" -m pip install -r requirements_mac.txt
exec ".venv/bin/python" -m streamlit run "B_final_package/app.py"
