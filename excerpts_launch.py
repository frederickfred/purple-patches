"""Entry point of the built Excerpts.app.

Starts the local Excerpts server on a background thread and shows it in the app's own
window (macOS's WebKit, via pywebview). Closing the window or ⌘Q quits; so does Quit on the
page. The app has no Terminal, so output goes to ~/Library/Logs/Excerpts.log.
"""
import json
import os
import sys
import threading
import time
import urllib.request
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

    import webview
    import excerpts_app

    ready = threading.Event()
    server = {}

    def started(srv, url, jobs):
        server.update(srv=srv, url=url, jobs=jobs)
        ready.set()

    def run_server():
        try:
            excerpts_app.serve(None, port=PORT, open_browser=False, idle_quit=False, started=started)
        except OSError as e:  # the port is taken (e.g. `excerpts.py app` running from source)
            print(f"server: {e}")
        finally:
            ready.set()
            w = server.get("window")
            if w is not None and not server.get("closing"):
                w.destroy()  # Quit on the page: close the window, which ends the app

    if running():
        url = URL  # already running (from source, or a stuck copy): show that one
    else:
        threading.Thread(target=run_server, daemon=True).start()
        ready.wait(15)
        url = server.get("url") or URL

    window = webview.create_window("Excerpts", url, width=1280, height=860, min_size=(820, 560),
                                   text_select=True)
    server["window"] = window

    # the folder chooser as a sheet on this window, rather than a separate AppleScript dialog
    def choose_folder():
        r = window.create_file_dialog(webview.FileDialog.FOLDER)
        return r[0] if r else None
    excerpts_app.choose_folder = choose_folder

    def closing():
        jobs = server.get("jobs")
        if jobs is not None and jobs.busy():
            if not window.create_confirmation_dialog(
                    "Quit Excerpts?", "Something is still running (preparing parts or building a book)."):
                return False
        server["closing"] = True
        return True
    window.events.closing += closing

    webview.start()
    srv = server.get("srv")
    if srv is not None:
        srv.shutdown()


if __name__ == "__main__":
    main()
