"""Updating the Mac app from this repository's GitHub releases.

The app asks GitHub (at most once a day) for the latest release. If it is newer, the home
page offers it; installing downloads the release's zip, checks it is an Excerpts app with an
intact signature, and hands over to a small script that waits for this app to quit, swaps the
new app into place (keeping the old one until the new one is there) and opens it.

Nothing the user made lives in the app: picks, tempo maps, caches and books are beside the
PDFs, and settings are in ~/Library/Application Support/Excerpts, so an update keeps them.
Only the packaged app updates itself; running from source never does.
"""
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

REPO = "frederickfred/purple-patches"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
ASSET = "Excerpts-macOS.zip"
BUNDLE_ID = "com.frederickfred.excerpts"
CHECK_EVERY = 24 * 3600
UA = {"User-Agent": "Excerpts-app-updater", "Accept": "application/vnd.github+json"}


def app_bundle():
    """The running Excerpts.app, or None when not running as the packaged app."""
    if not getattr(sys, "frozen", False):
        return None
    p = Path(sys.executable).resolve()
    for parent in p.parents:
        if parent.suffix == ".app":
            return parent
    return None


def bundle_info(app):
    with open(app / "Contents" / "Info.plist", "rb") as f:
        return plistlib.load(f)


def current_version():
    app = app_bundle()
    if not app:
        return None
    try:
        return bundle_info(app).get("CFBundleShortVersionString")
    except OSError:
        return None


def vtuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3]) or (0,)


def latest_release(timeout=6):
    """{version, tag, url, notes, asset_url, size} of the newest GitHub release."""
    req = urllib.request.Request(LATEST, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    asset = next((a for a in d.get("assets", []) if a.get("name") == ASSET), None)
    return {"version": d.get("tag_name", "").lstrip("v"), "tag": d.get("tag_name"), "url": d.get("html_url"),
            "notes": d.get("body") or "", "asset_url": asset and asset.get("browser_download_url"),
            "size": asset and asset.get("size")}


class Updater:
    """Update state for the app's server: check(), install() and status()."""

    def __init__(self, settings_load, settings_save):
        self.load, self.save = settings_load, settings_save
        self.lock = threading.Lock()
        self.state = {"phase": "idle"}  # idle | downloading | installing | restarting | error

    def check(self, force=False):
        cur = current_version()
        out = {"current": cur, "packaged": cur is not None, "newer": False}
        if cur is None:
            return dict(out, **self.status())
        st = self.load()
        info = st.get("update") or {}
        if force or time.time() - info.get("checked", 0) > CHECK_EVERY or not info.get("latest"):
            try:
                info = {"checked": time.time(), "latest": latest_release()}
                st["update"] = info
                self.save(st)
            except Exception as e:  # offline, rate-limited: try again next time
                out["error"] = f"couldn't reach GitHub ({e.__class__.__name__})"
        lat = info.get("latest") or {}
        out["latest"] = lat
        out["newer"] = bool(lat.get("asset_url")) and vtuple(lat.get("version")) > vtuple(cur)
        app = app_bundle()
        out["can_install"] = bool(app and os.access(app.parent, os.W_OK))
        return dict(out, **self.status())

    def status(self):
        with self.lock:
            return {"update_state": dict(self.state)}

    def _set(self, **kw):
        with self.lock:
            self.state = kw

    def install(self, quit_app):
        """Download and install the latest release in the background, then quit_app()."""
        with self.lock:
            if self.state.get("phase") in ("downloading", "installing", "restarting"):
                return
            self.state = {"phase": "downloading", "done": 0, "total": 0}
        threading.Thread(target=self._install, args=(quit_app,), daemon=True).start()

    def _install(self, quit_app):
        work = None
        try:
            app = app_bundle()
            if not app:
                raise RuntimeError("only the packaged app can update itself")
            lat = latest_release()
            if not lat.get("asset_url"):
                raise RuntimeError("the latest release has no app to download")
            caches = Path.home() / "Library" / "Caches" / "Excerpts"
            caches.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="update-", dir=caches))
            zpath = work / ASSET
            req = urllib.request.Request(lat["asset_url"], headers={"User-Agent": UA["User-Agent"]})
            with urllib.request.urlopen(req, timeout=30) as r, open(zpath, "wb") as f:
                total = int(r.headers.get("Content-Length") or lat.get("size") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    self._set(phase="downloading", done=done, total=total)
            self._set(phase="installing")
            subprocess.run(["ditto", "-x", "-k", str(zpath), str(work)], check=True, capture_output=True)
            new = work / "Excerpts.app"
            if not new.is_dir():
                raise RuntimeError("the download has no Excerpts.app in it")
            info = bundle_info(new)
            if info.get("CFBundleIdentifier") != BUNDLE_ID:
                raise RuntimeError("the download isn't the Excerpts app")
            if vtuple(info.get("CFBundleShortVersionString")) <= vtuple(current_version()):
                raise RuntimeError("the download isn't newer than this version")
            v = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(new)], capture_output=True, text=True)
            if v.returncode != 0:
                raise RuntimeError("the downloaded app's signature doesn't check out")
            zpath.unlink()
            subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(new)], capture_output=True)
            script = work / "swap.sh"
            script.write_text(SWAP)
            log = Path.home() / "Library" / "Logs" / "Excerpts.log"
            subprocess.Popen(["/bin/bash", str(script), str(os.getpid()), str(app), str(new), str(work)],
                             stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
            self._set(phase="restarting", version=info.get("CFBundleShortVersionString"))
            print(f"update: installing {info.get('CFBundleShortVersionString')} over {app}")
            threading.Timer(1.5, quit_app).start()  # let the page see "restarting" first
        except Exception as e:
            import traceback
            print(f"update failed: {e}")
            traceback.print_exc()
            self._set(phase="error", error=str(e))
            if work:
                shutil.rmtree(work, ignore_errors=True)


# Waits for the old app to quit, swaps the new one in, opens it. The old app is kept until
# the new one is in place, and put back if the move fails.
SWAP = r"""#!/bin/bash
PID="$1"; OLD="$2"; NEW="$3"; WORK="$4"
for i in $(seq 1 600); do kill -0 "$PID" 2>/dev/null || break; sleep 0.2; done
echo "update: swapping in $NEW"
if mv "$OLD" "$WORK/Excerpts-old.app"; then
  if mv "$NEW" "$OLD"; then
    rm -rf "$WORK"
  else
    mv "$WORK/Excerpts-old.app" "$OLD"
    echo "update: couldn't move the new app into place; kept the old one"
  fi
else
  echo "update: couldn't move the old app aside"
fi
open "$OLD"
"""
