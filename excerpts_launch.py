"""Entry point of the built Excerpts.app.

Starts the local Excerpts server and opens it in the browser; if Excerpts is already
running, just opens the window again. The app has no Terminal, so output goes to
~/Library/Logs/Excerpts.log.
"""
import json
import os
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PORT = 8770
URL = f"http://127.0.0.1:{PORT}/"


def running():
    try:
        with urllib.request.urlopen(URL + "api/ping", timeout=1) as r:
            return json.load(r).get("app") == "excerpts"
    except Exception:
        return False


def main():
    log_dir = Path.home() / "Library" / "Logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "Excerpts.log", "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = log  # a windowed app has nowhere else to print
    print(f"--- Excerpts started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    # Finder gives apps a bare PATH; Homebrew's Tesseract lives here
    os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
    if running():
        webbrowser.open(URL)
        return
    import excerpts_app
    excerpts_app.serve(None, port=PORT, open_browser=True)


if __name__ == "__main__":
    main()
