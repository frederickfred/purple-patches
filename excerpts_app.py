"""The Excerpts app: one local web server for the whole workflow.

    excerpts.py app [folder]        home page: parts, tempo map, picking, building
    excerpts.py install-app         put a double-clickable Excerpts.app in ~/Applications

The home page lists the parts in a folder with their status, and runs prep, the tempo-map
draft and builds as background jobs (one at a time, with their messages shown live). The
picker is the same page as `excerpts.py pick`, opened for any part. Everything stays on
this Mac: the server only listens on 127.0.0.1.
"""
import http.server
import itertools
import json
import os
import queue
import re
import subprocess
import threading
import time
import traceback
import types
import urllib.parse
import webbrowser
from pathlib import Path

import pymupdf

import excerpts as E

PORT = 8770
SETTINGS = Path.home() / "Library" / "Application Support" / "Excerpts" / "settings.json"
BOOKS_DIR = "Excerpt books"
IDLE_QUIT = 3 * 3600  # stop when nothing has talked to the server for this long


# --------------------------------------------------------------------------- settings

def load_settings():
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


def save_settings(st):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    E.write_atomic(SETTINGS, json.dumps(st, indent=1))


def remember_folder(folder):
    st = load_settings()
    recent = [f for f in st.get("recent", []) if f != str(folder)]
    st["recent"] = [str(folder)] + recent[:7]
    st["last"] = str(folder)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    E.write_atomic(SETTINGS, json.dumps(st, indent=1))


# --------------------------------------------------------------------------- folder status

_prep_ok = {}  # (path, mtime, size) -> bool, so the page doesn't re-hash every poll


def is_prepped(pdf):
    st = pdf.stat()
    key = (str(pdf), st.st_mtime, st.st_size)
    meta_path = E.cache_dir(pdf) / "cache.json"
    if not meta_path.exists():
        return False
    mkey = key + (meta_path.stat().st_mtime,)
    if mkey not in _prep_ok:
        try:
            meta = json.loads(meta_path.read_text())
            _prep_ok[mkey] = meta.get("version") == E.CACHE_VERSION and meta.get("sha1") == E.sha1_file(pdf)
        except (OSError, ValueError):
            _prep_ok[mkey] = False
    return _prep_ok[mkey]


def page_count(pdf):
    meta_path = E.cache_dir(pdf) / "cache.json"
    try:
        return len(json.loads(meta_path.read_text())["pages"])
    except (OSError, ValueError, KeyError):
        with pymupdf.open(pdf) as d:
            return d.page_count


def book_name(piece, part):
    name = f"{piece} – {part}" if piece else part
    return re.sub(r'[/:\\\\]', "-", name) + ".pdf"


def _have_ocr():
    try:
        import tempo_ocr
        return tempo_ocr.have_tesseract()
    except Exception:
        return False


def folder_status(folder):
    folder = Path(folder)
    pdfs = sorted(p for p in folder.glob("*.pdf") if not p.name.startswith("."))
    books = folder / BOOKS_DIR
    pieces = {}
    for pdf in pdfs:
        sc = E.load_sidecar(pdf)
        base = sc or E.default_sidecar(pdf)
        piece, part = base.get("piece", ""), base.get("part", pdf.stem)
        tmap = E.find_tempo_map(base, pdf, [])
        excerpts = (sc or {}).get("excerpts", [])
        no_tempo = sum(1 for t in E.resolve_tempos(excerpts, tmap) if t[0] is None) if excerpts else 0
        side = E.sidecar_path(pdf)
        names = [("", part)]
        if any(ex.get("split") for ex in excerpts):
            names = [(n, f"{part} ({n})") for n in E.split_names(sc)]
        made = [(n, books / book_name(piece, pn)) for n, pn in names]
        made = [(n, b) for n, b in made if b.exists()]
        entry = {
            "pdf": str(pdf), "file": pdf.name, "part": part, "pages": page_count(pdf),
            "prepped": is_prepped(pdf), "excerpts": len(excerpts), "no_tempo": no_tempo,
            "split": len(names) > 1,
            "books": [{"line": n, "path": str(b)} for n, b in made],
            "book_stale": any(side.exists() and side.stat().st_mtime > b.stat().st_mtime for _, b in made),
        }
        pc = pieces.setdefault(piece, {"piece": piece, "parts": [], "tempo_map": None, "tempo_count": 0})
        pc["parts"].append(entry)
        if tmap and not pc["tempo_map"]:
            pc["tempo_map"] = tmap.path
            pc["tempo_count"] = len(tmap.entries) + (1 if tmap.start is not None else 0)
    built = sorted(books.glob("*.pdf"), key=lambda p: -p.stat().st_mtime) if books.exists() else []
    return {
        "folder": str(folder), "name": folder.name, "pieces": list(pieces.values()),
        "books": [{"path": str(b), "name": b.name, "mtime": b.stat().st_mtime} for b in built],
        "recent": load_settings().get("recent", []),
        "tesseract": _have_ocr(),
    }


# --------------------------------------------------------------------------- jobs

class Jobs:
    """Background work, one job at a time, each with its own captured messages."""

    def __init__(self):
        self.jobs = {}
        self.q = queue.Queue()
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, kind, title, fn):
        jid = next(self.ids)
        job = {"id": jid, "kind": kind, "title": title, "status": "queued", "log": [], "result": None,
               "error": None, "queued": time.time(), "started": None, "finished": None}
        with self.lock:
            self.jobs[jid] = job
        self.q.put((job, fn))
        return job

    def busy(self):
        return any(j["status"] in ("queued", "running") for j in self.jobs.values())

    def snapshot(self):
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: -j["id"])[:20]
            return [dict(j, log=j["log"][-200:]) for j in jobs]

    def _worker(self):
        while True:
            job, fn = self.q.get()
            job["status"], job["started"] = "running", time.time()
            E._LOG.sink = job["log"].append
            try:
                job["result"] = fn()
                job["status"] = "done"
            except SystemExit as e:  # the CLI code reports problems by exiting
                job["status"], job["error"] = "error", str(e) or "stopped"
            except Exception as e:
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
                job["log"].append(traceback.format_exc())
            finally:
                E._LOG.sink = None
                job["finished"] = time.time()


def build_args(opts, title=None):
    return types.SimpleNamespace(
        title=title or opts.get("title") or None,
        boxes=int(opts.get("boxes") or 3),
        start_pct=float(opts.get("start_pct") or 60) / 100,
        cover=bool(opts.get("cover", True)),
        curve=opts.get("curve") if opts.get("curve") in E.CURVES else "metronome",
        steps=int(opts.get("steps") or 6),
        snap=bool(opts.get("snap", True)),
        subdivide=int(float(opts["subdivide"] or 0)) if "subdivide" in opts else 40,
        time_signatures=bool(opts.get("times", True)),
    )


def job_prep(pdfs):
    def run():
        for i, pdf in enumerate(pdfs, 1):
            E.info(f"[{i}/{len(pdfs)}] {pdf.name}")
            E.prep(pdf)
        return {"prepped": len(pdfs)}
    return run


def job_build(pdfs, opts, combined_title=None):
    def run():
        folder = pdfs[0].parent / BOOKS_DIR
        args = build_args(opts, combined_title)
        out = []
        if combined_title:
            parts = E.gather_parts(pdfs, [])
            if not parts:
                raise SystemExit("none of these parts has any excerpts picked yet")
            for suffix, group in E.lines_of(parts):  # split-stave parts: a top and a bottom book
                path = folder / (re.sub(r'[/:\\\\]', "-", combined_title + suffix) + ".pdf")
                out.append(str(E.build_book(group, path, args)))
        else:
            for pdf in pdfs:
                parts = E.gather_parts([pdf], [])
                if not parts or not parts[0]["sidecar"].get("excerpts"):
                    E.warn(f"{pdf.name}: no excerpts picked yet; skipped")
                    continue
                for v in E.line_variants(parts[0]):
                    path = folder / book_name(v["piece"], v["part"])
                    out.append(str(E.build_book([v], path, args)))
        if not out:
            raise SystemExit("nothing to build: pick some excerpts first")
        return {"books": out}
    return run


def job_times(pdfs):
    def run():
        ns = types.SimpleNamespace(pdfs=[str(p) for p in pdfs], out=None, piece=None)
        return {"tempo_map": str(E.draft_time(ns))}
    return run


def job_draft(pdfs, force):
    def run():
        ns = types.SimpleNamespace(pdfs=[str(p) for p in pdfs], out=None, force=force, piece=None)
        return {"tempo_map": str(E.draft_tempo(ns))}
    return run


# --------------------------------------------------------------------------- server

def _pdf_arg(q):
    raw = (q.get("pdf") or [""])[0]
    p = Path(raw).expanduser()
    if not raw or p.suffix.lower() != ".pdf" or not p.is_file():
        raise ValueError(f"not a PDF: {raw}")
    return p.resolve()


def picker_state(pdf):
    meta = E.ensure_prepped(pdf)
    sc0 = E.load_sidecar(pdf)
    tmap = E.find_tempo_map(sc0 or E.default_sidecar(pdf), pdf, [])
    sc = sc0 or E.default_sidecar(pdf, tmap)
    pages = [{"index": p["index"], "dpi": p["dpi"], "size_px": p["size_px"], "cuts": p["cuts"],
              "systems": [{"band": s["band"], "x0": s["x0"], "x1": s["x1"],
                           "staves": [[st["top"], st["bottom"]] for st in s["staves"]]} for s in p["systems"]]}
             for p in meta["pages"]]
    siblings = sorted(str(p) for p in pdf.parent.glob("*.pdf") if not p.name.startswith("."))
    return {"pdf": pdf.name, "path": str(pdf), "sidecar_name": E.sidecar_path(pdf).name, "pages": pages,
            "sidecar": sc, "tempo_map": tmap.path if tmap else None, "siblings": siblings,
            "music_font": bool(music_font())}


def resolve_for(pdf, sc):
    """Tempo, number and bars for each excerpt (in score order), for the picker's list."""
    tmap = E.find_tempo_map(sc, pdf, [])
    exs = sc.get("excerpts", [])
    meta = E.ensure_prepped(pdf)
    bars = E.excerpt_bars(pdf, meta, exs, tmap)
    times = E.excerpt_times(pdf, meta, exs, tmap, bars)
    tempos = E.resolve_tempos(exs, tmap, [b[0] if b else None for b in bars])
    return [{"tempo": t[0], "unit": t[1], "source": t[2], "n": n, "bars": list(b) if b else None,
             "bars_text": E.bars_text({"_bars": b}),
             "time": f"{tm[0][0]}/{tm[0][1]}" if tm[0] else None, "time_shown": tm[1]}
            for n, (t, b, tm) in enumerate(zip(tempos, bars, times), 1)]


def music_font():
    """The note glyphs from Bravura Text (the PDFs' note font), as a small web font.

    Browsers reject Bravura Text itself (its cmap table trips Chrome's font checker), so
    serve a subset with just the metronome notes and the dot, rebuilt by fontTools."""
    src = E._first(E.HERE / "fonts" / "BravuraText.otf", "/Library/Fonts/BravuraText.otf",
                   Path.home() / "Library/Fonts/BravuraText.otf")
    if not src:
        return None
    out = SETTINGS.parent / "notes.woff"
    if out.exists() and out.stat().st_mtime >= Path(src).stat().st_mtime:
        return str(out)
    try:
        from fontTools import subset
        opts = subset.Options()
        opts.flavor = "woff"
        opts.layout_features = ["*"]
        font = subset.load_font(src, opts)
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=[0xECA3, 0xECA5, 0xECA7, 0xECA9, 0xECB7])
        sub.subset(font)
        out.parent.mkdir(parents=True, exist_ok=True)
        subset.save_font(font, str(out), opts)
        return str(out)
    except Exception as e:  # without it the pages fall back to note names
        E.warn(f"couldn't make the note font for the pages: {e}")
        return None


# --------------------------------------------------------------------------- checking the tempo map

def review_context(pdf):
    """(map path, tempo map, [(part name, pdf)]) for the piece that `pdf` belongs to."""
    base = E.load_sidecar(pdf) or E.default_sidecar(pdf)
    tmap = E.find_tempo_map(base, pdf, [])
    if not tmap or not tmap.path:
        raise ValueError("this piece has no tempo map yet: draft one from the main page first")
    piece = (base.get("piece") or "").strip().lower()
    parts = []
    for f in sorted(pdf.parent.glob("*.pdf")):
        if f.name.startswith("."):
            continue
        b = E.load_sidecar(f) or E.default_sidecar(f)
        if (b.get("piece") or "").strip().lower() == piece:
            parts.append((b.get("part") or f.stem, f.resolve()))
    return Path(tmap.path), tmap, parts


def map_key(bar, marks):
    """A map position for a bar: the nearest rehearsal letter at or before it (C, C+4), or b<bar>."""
    before = [(b, L) for L, b in (marks or {}).items() if b <= bar]
    if not before:
        return f"b{bar}"
    b, L = max(before, key=lambda t: (t[0], len(t[1]), t[1]))
    return L if b == bar else f"{L}+{bar - b}"


def part_map(pdf):
    """The piece's tempo map laid over one part: each entry with where it falls on its pages."""
    import review as R
    import tempo_ocr as T
    try:
        path, tmap, _ = review_context(pdf)
    except ValueError as e:
        return {"map": None, "error": str(e), "entries": []}
    meta = E.ensure_prepped(pdf)
    lay = T.bar_layout(E.cache_dir(pdf), meta)
    ents = R.entries(path)
    for e in ents:
        e["places"] = T.locate_bar(lay, e["bar"], tmap.marks) if e["bar"] is not None else []
        if e["kind"] == "tempo":
            pos = ("bar", 1) if e["key"] == "start" else E.parse_pos(e["key"])
            r = tmap.lookup(pos) if pos else None
            e["tempo"], e["unit"] = (r[0], r[1]) if r else (None, None)
    return {"map": str(path), "map_name": path.name, "entries": ents, "marks": tmap.marks,
            "units": sorted(set(E.UNITS) - {"quarter", "half", "eighth", "dotted-quarter", "dotted-half", "dotted-eighth"})}


def review_state(pdf):
    import review as R
    path, tmap, parts = review_context(pdf)
    idx = R.readings(parts, tmap.marks)
    ents = R.entries(path)
    for e in ents:
        e["backing"], e["other"] = R.evidence(e, idx)
    return {"map": str(path), "map_name": path.name, "piece": tmap.piece or "", "parts": [n for n, _ in parts],
            "entries": ents, "backup": str(path) + ".bak", "units": sorted(set(E.UNITS) - {"quarter", "half", "eighth",
            "dotted-quarter", "dotted-half", "dotted-eighth"})}


def crop_png(pdf, page_no, box, width):
    """A piece of a cached page image, scaled to `width` px."""
    from PIL import Image
    meta = E.ensure_prepped(pdf)
    page = next(p for p in meta["pages"] if p["index"] == page_no)
    im = Image.open(E.cache_dir(pdf) / page["image"]).convert("L")
    x0, y0, x1, y1 = [int(round(float(v))) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)
    c = im.crop((x0, y0, x1, y1))
    if c.width > width:
        c = c.resize((width, max(1, round(c.height * width / c.width))), Image.LANCZOS)
    import io
    buf = io.BytesIO()
    c.save(buf, "PNG")
    return buf.getvalue()


def choose_folder():
    script = 'POSIX path of (choose folder with prompt "Choose the folder of scanned parts")'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return r.stdout.strip() or None


def serve(folder=None, port=PORT, open_path="/", open_browser=True, idle_quit=True, started=None):
    """Run the app's server until Quit (or idle). `started(srv, url, jobs)` is called once it
    is listening, from this thread (the Mac app uses it to open its window)."""
    jobs = Jobs()
    home = (E.HERE / "excerpts_home.html").read_bytes()
    picker = (E.HERE / "excerpts_picker.html").read_bytes()
    reviewer = (E.HERE / "excerpts_review.html").read_bytes()
    last_seen = [time.time()]
    import updater
    upd = updater.Updater(load_settings, save_settings)
    state = {"folder": str(Path(folder).resolve()) if folder else load_settings().get("last")}
    if folder:
        remember_folder(state["folder"])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            last_seen[0] = time.time()
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self.send(200, home, "text/html; charset=utf-8")
                if u.path == "/pick":
                    return self.send(200, picker, "text/html; charset=utf-8")
                if u.path == "/review":
                    return self.send(200, reviewer, "text/html; charset=utf-8")
                if u.path == "/api/review":
                    return self.send(200, review_state(_pdf_arg(q)))
                if u.path == "/api/part/map":
                    return self.send(200, part_map(_pdf_arg(q)))
                if u.path == "/api/part/bar":
                    import tempo_ocr as T
                    pdf = _pdf_arg(q)
                    _, tmap, _ = review_context(pdf)
                    lay = T.bar_layout(E.cache_dir(pdf), E.ensure_prepped(pdf))
                    bar = T.map_bar_at(lay, int(q["page"][0]), float(q["x"][0]), float(q["y"][0]), tmap.marks)
                    return self.send(200, {"bar": bar, "key": map_key(bar, tmap.marks) if bar else None})
                if u.path == "/api/review/score":
                    import review as R
                    path, tmap, parts = review_context(_pdf_arg(q))
                    return self.send(200, {"places": R.score_at(parts, int(q["bar"][0]), tmap.marks)[:4]})
                if u.path == "/api/crop":
                    box = q["box"][0].split(",")
                    return self.send(200, crop_png(_pdf_arg(q), int(q["page"][0]), box, int(q.get("w", ["700"])[0])), "image/png")
                if u.path == "/font/music":
                    f = music_font()
                    if f:
                        return self.send(200, Path(f).read_bytes(), "font/woff")
                if u.path == "/api/update":
                    return self.send(200, upd.check(force=bool(q.get("force"))))
                if u.path == "/api/ping":
                    return self.send(200, {"ok": True, "app": "excerpts"})
                if u.path == "/api/folder":
                    f = (q.get("path") or [state["folder"]])[0]
                    if not f or not Path(f).is_dir():
                        return self.send(200, {"folder": None, "recent": load_settings().get("recent", [])})
                    return self.send(200, folder_status(f))
                if u.path == "/api/ladder":
                    # preview of the tempo ladder for the options on the main page
                    a = build_args({k: v[0] for k, v in q.items()})
                    target = float((q.get("target") or ["120"])[0])
                    unit = (q.get("unit") or ["crotchet"])[0]
                    unit = unit if unit in E.SUBDIVIDE else "crotchet"
                    cells = E.ladder_cells(target, unit, a.start_pct, a.steps, a.curve, a.snap, a.subdivide)
                    return self.send(200, {"steps": [v for v, _ in cells], "units": [u for _, u in cells],
                                           "marked": [round(E.in_unit(v, u, unit), 1) if u != unit else None for v, u in cells],
                                           "music_font": bool(music_font()),
                                           "unit": unit,
                                           "curves": E.CURVES})
                if u.path == "/api/jobs":
                    return self.send(200, {"jobs": jobs.snapshot()})
                if u.path == "/api/part/state":
                    return self.send(200, picker_state(_pdf_arg(q)))
                if u.path == "/api/part/page":
                    pdf = _pdf_arg(q)
                    meta = E.ensure_prepped(pdf)
                    n = int(q["n"][0])
                    p = next(p for p in meta["pages"] if p["index"] == n)
                    return self.send(200, (E.cache_dir(pdf) / p["image"]).read_bytes(), "image/png")
            except Exception as e:
                return self.send(400, {"ok": False, "error": str(e)})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            last_seen[0] = time.time()
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            try:
                b = self.body()
                if u.path in ("/api/review/edit", "/api/review/add"):
                    import review as R
                    pdf = _pdf_arg(q)
                    path, _, _ = review_context(pdf)
                    R.backup(path)
                    if u.path.endswith("add"):
                        R.add(path, b["kind"], b["key"].strip(), b["value"], b.get("unit") or None)
                    else:
                        R.edit(path, int(b["line"]), b["kind"], key=b.get("key"), value=b.get("value"),
                               unit=b.get("unit") or None, checked=b.get("checked"), delete=bool(b.get("delete")))
                    if q.get("quiet"):  # the picker reloads its own overlay
                        return self.send(200, {"ok": True})
                    return self.send(200, dict(review_state(pdf), ok=True))
                if u.path in ("/api/part/save", "/api/part/resolve"):
                    pdf = _pdf_arg(q)
                    sc = b
                    sc["excerpts"] = E.sort_score_order(sc.get("excerpts", []))
                    if u.path.endswith("save"):
                        sc["source"] = pdf.name
                        E.write_atomic(E.sidecar_path(pdf), json.dumps(sc, indent=2, ensure_ascii=False) + "\n")
                        E.info(f"saved {E.sidecar_path(pdf).name} ({len(sc['excerpts'])} excerpts)")
                    return self.send(200, {"ok": True, "sidecar": sc, "tempos": resolve_for(pdf, sc)})
                if u.path == "/api/folder":
                    f = Path(b["path"]).expanduser()
                    if not f.is_dir():
                        raise ValueError(f"no such folder: {f}")
                    state["folder"] = str(f.resolve())
                    remember_folder(state["folder"])
                    return self.send(200, folder_status(state["folder"]))
                if u.path == "/api/choose-folder":
                    f = choose_folder()
                    if f:
                        state["folder"] = str(Path(f).resolve())
                        remember_folder(state["folder"])
                    return self.send(200, {"ok": bool(f), "folder": state["folder"]})
                if u.path == "/api/job":
                    pdfs = [Path(p).resolve() for p in b.get("pdfs", [])]
                    for p in pdfs:
                        if p.suffix.lower() != ".pdf" or not p.is_file():
                            raise ValueError(f"not a PDF: {p}")
                    kind = b["kind"]
                    if kind == "prep":
                        job = jobs.submit(kind, f"Prepare {len(pdfs)} part{'s' if len(pdfs) != 1 else ''}", job_prep(pdfs))
                    elif kind == "build":
                        title = b.get("combined_title")
                        name = f"Build “{title}”" if title else (f"Build {len(pdfs)} book{'s' if len(pdfs) != 1 else ''}")
                        job = jobs.submit(kind, name, job_build(pdfs, b.get("options", {}), title))
                    elif kind == "draft-time":
                        job = jobs.submit(kind, "Read time signatures", job_times(pdfs))
                    elif kind == "draft-tempo":
                        job = jobs.submit(kind, "Draft tempo map", job_draft(pdfs, bool(b.get("force"))))
                    else:
                        raise ValueError(f"unknown job {kind}")
                    return self.send(200, {"ok": True, "job": job["id"]})
                if u.path == "/api/open":
                    path = Path(b["path"])
                    if not path.exists() or path.suffix.lower() not in (".pdf", ".yaml", ".yml", ".json", ""):
                        raise ValueError(f"can't open {path}")
                    if b.get("reveal"):
                        subprocess.run(["open", "-R", str(path)])
                    elif path.suffix.lower() in (".yaml", ".yml", ".json"):
                        subprocess.run(["open", "-t", str(path)])
                    else:
                        subprocess.run(["open", str(path)])
                    return self.send(200, {"ok": True})
                if u.path == "/api/update/install":
                    upd.install(quit_app=lambda: srv.shutdown())
                    return self.send(200, dict(upd.status(), ok=True))
                if u.path == "/api/quit":
                    self.send(200, {"ok": True})
                    threading.Thread(target=srv.shutdown, daemon=True).start()
                    return
            except Exception as e:
                return self.send(400, {"ok": False, "error": str(e)})
            self.send(404, {"error": "not found"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}{open_path}"
    E.info(f"Excerpts at {url}  (Ctrl+C or the Quit button to stop)")

    def idle_watch():
        while True:
            time.sleep(60)
            if time.time() - last_seen[0] > IDLE_QUIT and not jobs.busy():
                E.info("idle; stopping")
                srv.shutdown()
                return
    if idle_quit:
        threading.Thread(target=idle_watch, daemon=True).start()
    if started:
        started(srv, url, jobs)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


# --------------------------------------------------------------------------- launcher app

LAUNCHER = """#!/bin/bash
# Excerpts launcher: start the local server if it isn't running, then open the window.
PORT={port}
URL="http://127.0.0.1:$PORT/"
# apps opened from Finder get a bare PATH; add Homebrew's so Tesseract is found
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! curl -fs "$URL"api/ping >/dev/null 2>&1; then
  mkdir -p "$HOME/Library/Logs"
  nohup {python} {script} app --port $PORT --no-browser >> "$HOME/Library/Logs/Excerpts.log" 2>&1 &
  for i in $(seq 1 50); do
    curl -fs "$URL"api/ping >/dev/null 2>&1 && break
    sleep 0.2
  done
fi
open "$URL"
"""

PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Excerpts</string>
  <key>CFBundleDisplayName</key><string>Excerpts</string>
  <key>CFBundleIdentifier</key><string>local.excerpts.launcher</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>Excerpts</string>
  <key>CFBundleIconFile</key><string>Excerpts</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
"""


def make_icon(dest_icns):
    """A purple rounded square with a staff, a note and a ticked box."""
    from PIL import Image, ImageDraw, ImageFont
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = 90
    for i in range(S - 2 * pad):  # vertical gradient
        t = i / (S - 2 * pad)
        col = (int(118 + 40 * t), int(64 - 20 * t), int(190 - 40 * t), 255)
        d.line([(pad, pad + i), (S - pad, pad + i)], fill=col)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, S - pad, S - pad], radius=190, fill=255)
    bg = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bg.paste(img, (0, 0), mask)
    d = ImageDraw.Draw(bg)
    white = (255, 255, 255, 255)
    y0, gap = 330, 62
    for k in range(5):
        d.line([(200, y0 + k * gap), (824, y0 + k * gap)], fill=(255, 255, 255, 170), width=10)
    music = E._first(E.HERE / "fonts" / "Bravura.otf", "/Library/Fonts/Bravura.otf")
    if music:
        f = ImageFont.truetype(music, 420)
        d.text((330, y0 + 3 * gap - 420 * 0.0), "", font=f, fill=white, anchor="ls")  # quarter note, stem up
    else:
        d.ellipse([340, y0 + 2 * gap, 470, y0 + 4 * gap], fill=white)
        d.rectangle([450, y0 - 130, 470, y0 + 3 * gap], fill=white)
    # tick boxes
    for i in range(3):
        x = 560 + i * 95
        d.rounded_rectangle([x, 690, x + 70, 760], radius=10, outline=white, width=12)
        if i < 2:
            d.line([(x + 14, 728), (x + 30, 746), (x + 58, 702)], fill=white, width=13)
    iconset = dest_icns.with_suffix(".iconset")
    iconset.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 128, 256, 512):
        bg.resize((size, size), Image.LANCZOS).save(iconset / f"icon_{size}x{size}.png")
        bg.resize((size * 2, size * 2), Image.LANCZOS).save(iconset / f"icon_{size}x{size}@2x.png")
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(dest_icns)], check=True)
    for f in iconset.iterdir():
        f.unlink()
    iconset.rmdir()


def install_app(dest=None, port=PORT):
    import shlex
    import sys
    dest = Path(dest or Path.home() / "Applications" / "Excerpts.app")
    macos = dest / "Contents" / "MacOS"
    res = dest / "Contents" / "Resources"
    macos.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    (dest / "Contents" / "Info.plist").write_text(PLIST)
    exe = macos / "Excerpts"
    exe.write_text(LAUNCHER.format(port=port, python=shlex.quote(sys.executable),
                                   script=shlex.quote(str(E.HERE / "excerpts.py"))))
    exe.chmod(0o755)
    make_icon(res / "Excerpts.icns")
    subprocess.run(["touch", str(dest)])  # nudge Finder to pick up the icon
    E.info(f"installed {dest}")
    return dest
