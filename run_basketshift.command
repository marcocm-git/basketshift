#!/bin/bash
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install Python 3.14, then try again."
  read -r -p "Press Return to close..."
  exit 1
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "Creating a local Python environment..."
  python3 -m venv .venv
fi

if [[ ! -f ".venv/.basketshift-ready" ]]; then
  echo "Installing BasketShift dependencies. This may take a few minutes the first time..."
  ".venv/bin/python" -m pip install -r requirements.txt
  touch ".venv/.basketshift-ready"
fi

echo
echo "BasketShift is starting. This can take up to a minute the first time."
echo "When you see 'BasketShift is ready', open http://127.0.0.1:8000"
echo "Keep this Terminal window open while using the app. Press Control+C to stop."
echo
exec ".venv/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
