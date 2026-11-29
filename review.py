"""Checking a tempo map against the scans: the data behind the app's Check page.

  - an index of every tempo mark and time signature read in each part, with where it is
    (part, page, box) and at which bar, so each map entry can show its evidence
  - the map's entries, parsed from its lines, with how sure the draft was
  - line-level edits (confirm, change, delete, add) that leave the rest of the file alone
"""
import re
import shutil
from pathlib import Path

import excerpts as E
import tempo_ocr as T

KEY_RE = r"(start|[A-Z]{1,2}(?:\s*[+-]\s*\d+)?|b\d+)"
TEMPO_LINE = re.compile(rf"^{KEY_RE}\s*:\s*(.*?)\s*(#.*)?$")
TIME_LINE = re.compile(rf"^(\s+){KEY_RE}\s*:\s*(.*?)\s*(#.*)?$")
CHECKED = "✓ checked"


# --------------------------------------------------------------------------- evidence

def readings(parts, marks):
    """Every tempo mark and time signature read in the parts.

    parts: [(name, pdf Path)]. Returns {"tempo": [...], "time": [...]}, each reading a dict
    with part, pdf, page, box (page px), bar (corrected against the letter table)."""
    out = {"tempo": [], "time": []}
    for name, pdf in parts:
        meta = E.ensure_prepped(pdf)
        cdir = E.cache_dir(pdf)
        lay = T.bar_layout(cdir, meta)
        lpages = {p["index"]: p for p in lay["pages"]}
        for page in meta["pages"]:
            lp = lpages.get(page["index"])
            if not lp:
                continue
            pitch = page["staff_pitch"]
            for s in lp["systems"]:
                for t in s.get("time", []):
                    bar = t["bar"] if s.get("printed") else T.align_bar(t["bar"], lay["letters"], marks)
                    out["time"].append({"part": name, "pdf": str(pdf), "page": page["index"], "bar": bar,
                                        "value": f"{t['num']}/{t['den']}",
                                        "box": [t["x0"] - 2 * pitch, s["band"][0], t["x1"] + 8 * pitch, s["band"][1]]})
            for text, words, box in T.text_lines(T.ocr_page(cdir, page)):
                m = T.NUM_RE.search(text)
                if not m:
                    continue
                cy = (box[1] + box[3]) / 2
                k = next((k for k, sy in enumerate(page["systems"]) if sy["band"][0] <= cy < sy["staves"][0]["top"]), None)
                if k is None or k >= len(lp["systems"]):
                    continue
                s = lp["systems"][k]
                bar = T.bar_at(s, box[0] + 0.5 * pitch, pitch)
                if not s.get("printed"):
                    bar = T.align_bar(bar, lay["letters"], marks)
                sy = page["systems"][k]
                out["tempo"].append({"part": name, "pdf": str(pdf), "page": page["index"], "bar": bar,
                                     "value": int(m[1]), "text": T._clean_words(text[:m.start()]) or "",
                                     "box": [max(0, box[0] - 4 * pitch), box[1] - pitch,
                                             box[2] + 4 * pitch, sy["staves"][-1]["bottom"] + pitch]})
    return out


def score_at(parts, bar, marks):
    """Where bar `bar` is in each part: [{part, pdf, page, box}] (whole system band)."""
    out = []
    for name, pdf in parts:
        meta = E.ensure_prepped(pdf)
        lay = T.bar_layout(E.cache_dir(pdf), meta)
        for lp in lay["pages"]:
            for s in lp["systems"]:
                a = s["start"] if s.get("printed") else T.align_bar(s["start"], lay["letters"], marks)
                if a <= bar <= a + s["count"] - 1:
                    out.append({"part": name, "pdf": str(pdf), "page": lp["index"],
                                "box": [max(0, s["x0"] - 60), s["band"][0], s["x1"] + 20, s["band"][1]]})
    return out


# --------------------------------------------------------------------------- the map's entries

def entries(path):
    """The tempo and time-signature entries of a map file, from its lines:
    [{kind, line, key, value, comment, bar, checked, doubt}]."""
    tmap = E.TempoMap.load(path)
    lines = Path(path).read_text().split("\n")
    out = []
    in_time = False
    for i, line in enumerate(lines):
        if re.match(r"^time\s*:", line):
            in_time = True
            continue
        if in_time and line and not line[0].isspace():
            in_time = False
        if in_time:
            m = TIME_LINE.match(line)
            if m and E.parse_time(m[3]):
                out.append(_entry("time", i, m[2], m[3], m[4] or "", tmap))
            continue
        m = TEMPO_LINE.match(line)
        if m and m[1] not in ("piece", "unit", "marks", "time"):
            out.append(_entry("tempo", i, m[1], m[2], m[3] or "", tmap))
    return out


def _entry(kind, i, key, value, comment, tmap):
    pos = ("bar", 1) if key == "start" else E.parse_pos(key)
    k = tmap.key(pos) if pos else None
    bar = k[1] if k and k[0] == "bar" else None
    doubt = bool(re.search(r"unit\?|check|only \d+ read|part\b(?!s)", comment)) and CHECKED not in comment
    return {"kind": kind, "line": i, "key": key, "value": value.strip(), "comment": comment.lstrip("# ").strip(),
            "bar": bar, "checked": CHECKED in comment, "doubt": doubt}


def evidence(entry, idx, near=3, limit=4):
    """Readings that back an entry (same value near its bar), and other readings near it."""
    if entry["bar"] is None:
        return [], []
    pool = idx["time"] if entry["kind"] == "time" else idx["tempo"]
    if entry["kind"] == "time":
        want = E.parse_time(entry["value"])
        same = lambda r: E.parse_time(r["value"]) == want
    else:
        tv = re.match(r"\{?\s*(?:tempo\s*:\s*)?(\d+(?:\.\d+)?)", entry["value"])
        want = float(tv[1]) if tv else None
        same = lambda r: want is not None and abs(r["value"] - want) < 0.5
    close = [r for r in pool if abs(r["bar"] - entry["bar"]) <= near]
    backing, other, seen = [], [], set()
    for r in sorted(close, key=lambda r: abs(r["bar"] - entry["bar"])):
        target = backing if same(r) else other
        if r["part"] in seen or len(target) >= limit:
            continue
        seen.add(r["part"])
        target.append(r)
    return backing, other


# --------------------------------------------------------------------------- edits

def backup(path):
    """Keep one copy of the map from before the first edit in a session."""
    bak = Path(str(path) + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _write(path, lines):
    text = "\n".join(lines)
    E.write_atomic(Path(path), text)
    E.TempoMap.load(path)  # still a valid map


def _comment(comment, checked):
    c = comment.replace(CHECKED, "").strip(" ·")
    if checked:
        c = f"{c} · {CHECKED}" if c else CHECKED
    return f"# {c}" if c else ""


def tempo_value(text, unit=None):
    """'120', '120 crotchet' or a unit name → YAML value for a tempo entry."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-z-]*)\s*", text or "")
    if not m:
        raise ValueError(f"not a tempo: {text!r} (e.g. 120, or 120 crotchet)")
    t = m[1].rstrip("0").rstrip(".") if "." in m[1] else m[1]
    u = E.norm_unit(m[2] or unit) if (m[2] or unit) else None
    return f"{{tempo: {t}, unit: {u}}}" if u else t


def edit(path, line, kind, key=None, value=None, unit=None, checked=None, delete=False):
    """Change one entry's line in place."""
    lines = Path(path).read_text().split("\n")
    old = lines[line]
    m = (TIME_LINE if kind == "time" else TEMPO_LINE).match(old)
    if not m:
        raise ValueError("the map changed on disk; reload and try again")
    if delete:
        del lines[line]
        _write(path, lines)
        return
    if kind == "time":
        indent, k0, v0, c0 = m[1], m[2], m[3], m[4] or ""
    else:
        indent, k0, v0, c0 = "", m[1], m[2], m[3] or ""
    k = (key or k0).strip()
    if k != "start" and not E.parse_pos(k):
        raise ValueError(f"not a position: {k!r} (e.g. C, C+4, b34)")
    if kind == "time":
        v = (value or v0).strip()
        if not E.parse_time(v):
            raise ValueError(f"not a time signature: {v!r} (e.g. 3/4)")
    else:
        v = tempo_value(value, unit) if (value is not None or unit) else v0
    ch = (CHECKED in c0) if checked is None else checked
    if value is not None or key or unit:
        ch = True if checked is None else checked  # an edit by hand is checked by definition
    body = f"{indent}{k}: {v}"
    cm = _comment(c0.lstrip("#").strip(), ch)
    lines[line] = (body.ljust(max(len(body) + 2, 40)) + cm) if cm else body
    _write(path, lines)


def add(path, kind, key, value, unit=None):
    """A new entry: tempos after the last tempo line, time signatures in the time: section."""
    if key != "start" and not E.parse_pos(key):
        raise ValueError(f"not a position: {key!r} (e.g. C, C+4, b34)")
    lines = Path(path).read_text().split("\n")
    if kind == "time":
        if not E.parse_time(value):
            raise ValueError(f"not a time signature: {value!r} (e.g. 3/4)")
        body = f"  {key}: {value.strip()}"
        at = next((i for i, l in enumerate(lines) if re.match(r"^time\s*:", l)), None)
        if at is None:
            lines += ["", "time:"]
            at = len(lines) - 1
        elif re.match(r"^time\s*:\s*\{\s*\}", lines[at]):
            lines[at] = "time:"
        j = at + 1
        while j < len(lines) and (lines[j].startswith((" ", "\t"))):
            j += 1
        lines.insert(j, body.ljust(40) + f"# added by hand · {CHECKED}")
    else:
        body = f"{key}: {tempo_value(value, unit)}"
        last = max((i for i, l in enumerate(lines) if TEMPO_LINE.match(l) and not l.startswith(("piece", "unit", "marks"))),
                   default=None)
        at = (last + 1) if last is not None else next((i + 1 for i, l in enumerate(lines) if l.startswith("unit")), len(lines))
        lines.insert(at, body.ljust(40) + f"# added by hand · {CHECKED}")
    _write(path, lines)
