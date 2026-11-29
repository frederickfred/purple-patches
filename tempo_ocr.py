"""Draft a tempo map by reading the parts: local Tesseract OCR plus image analysis.

Used by `excerpts.py draft-tempo`. Nothing leaves the machine: Tesseract runs as a
local program on the cached, cleaned page images that `prep` made.

Per page it finds:
  - barlines on each system, and multi-bar rests with their bar counts
  - the bar number printed at the start of each system
  - boxed rehearsal letters
  - tempo marks ("Agitato ♩ = c.120") and their beat unit, read from the note glyph
  - tempo words with no number (rit., Stringendo, …), kept as comments

then places each mark at a bar. Results from every part are voted together, since a
marking that OCR misses or misreads in one part is usually clean in another.
"""
import collections
import concurrent.futures
import csv
import io
import os
import re
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OCR_VERSION = 1
TEMPO_WORDS = [
    "maestoso", "agitato", "allegro", "allegretto", "andante", "andantino", "moderato", "lento",
    "largo", "larghetto", "grave", "adagio", "vivace", "presto", "mosso", "tempo", "grandioso",
    "energico", "cantabile", "appassionata", "appassionato", "allargando", "freely", "cadenza",
    "stringendo", "accel", "rit", "rall", "ritenuto", "slent", "rubato", "meno", "più", "piu",
    "doppio", "misterioso", "tranquillo", "moto", "largamente", "giocoso", "marziale", "pesante",
]
WORD_RE = re.compile(r"\b(" + "|".join(TEMPO_WORDS) + r")\b", re.I)
# "= 60", "= c.120", "=c 86", "« = 120": an equals sign then an optional "c." and 2-3 digits
NUM_RE = re.compile(r"=\s*(?:[c¢e]\s*\.?\s*|ca\.?\s*)?(\d{2,3})\b")


def tesseract_path():
    """Tesseract's location. Apps opened from Finder get a bare PATH without Homebrew,
    so look in the usual install places too."""
    for cand in (shutil.which("tesseract"), "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if cand and os.access(cand, os.X_OK):
            return cand
    return None


def have_tesseract():
    return tesseract_path() is not None


def _tess(img, psm, whitelist=None, tsv=False):
    """Run tesseract on a PIL image; returns text (or TSV rows)."""
    buf = io.BytesIO()
    img.save(buf, "PNG")
    cmd = [tesseract_path() or "tesseract", "stdin", "stdout", "--psm", str(psm), "-l", "eng"]
    if whitelist:
        cmd += ["-c", f"tessedit_char_whitelist={whitelist}"]
    if tsv:
        cmd.append("tsv")
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    out = subprocess.run(cmd, input=buf.getvalue(), capture_output=True, env=env).stdout.decode("utf-8", "replace")
    if not tsv:
        return out.strip()
    return list(csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE))


def _crop_ocr(arr, box, psm, whitelist, scale=3):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = arr.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return ""
    im = Image.fromarray(arr[y0:y1, x0:x1])
    im = im.resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.LANCZOS)
    pad = Image.new("L", (im.width + 40, im.height + 40), 255)
    pad.paste(im, (20, 20))
    return _tess(pad, psm, whitelist)


# --------------------------------------------------------------------------- geometry

def _line_y(staff, k, x):
    return staff["lines"][k] + staff.get("slope", 0.0) * (x - staff.get("xc", 0.0))


def find_barlines(ink, system, pitch, thick=3):
    """x positions of barlines inside the system (not the opening one, not the last)."""
    staff = system["staves"][0]
    multi = len(system["staves"]) > 1
    h, w = ink.shape
    x0, x1 = staff["x0"], staff["x1"]
    xs = np.arange(max(0, x0), min(w, x1 + 1))
    # tolerate a 1px wobble sideways
    dil = ink.copy()
    dil[:, 1:] |= ink[:, :-1]
    dil[:, :-1] |= ink[:, 1:]
    cs = np.vstack([np.zeros((1, w), np.int32), np.cumsum(dil, axis=0, dtype=np.int32)])

    def cover(ya, yb):
        ya = np.clip(np.round(ya).astype(int), 0, h - 1)
        yb = np.clip(np.round(yb).astype(int), 0, h - 1)
        n = np.maximum(yb - ya, 1)
        return (cs[yb + 1, xs] - cs[ya, xs]) / (n + 1)

    if len(staff["lines"]) == 5:
        top = np.array([_line_y(staff, 0, x) for x in xs])
        bot = np.array([_line_y(staff, 4, x) for x in xs])
        ok = cover(top, bot) >= 0.9
        # a barline stops at the staff; stems and clefs carry on past it (a note head)
        above = cover(top - 0.9 * pitch, top - 0.4 * pitch) > 0.05
        below = cover(bot + 0.4 * pitch, bot + 0.9 * pitch) > 0.05
        ok &= ~above & (~below | multi)  # in a divisi pair the barline may run on down
    else:
        y = np.array([_line_y(staff, 0, x) for x in xs])
        # percussion barlines are short but cross the line both ways; stems go one way only
        ok = (cover(y - 1.0 * pitch, y - 0.45 * pitch) >= 0.9) & (cover(y + 0.45 * pitch, y + 1.0 * pitch) >= 0.9)
    segs = []
    run = None
    for i, flag in enumerate(ok):
        if flag:
            run = [i, i] if run is None else [run[0], i]
        elif run is not None:
            segs.append(run)
            run = None
    if run is not None:
        segs.append(run)
    five = len(staff["lines"]) == 5
    bars = []
    for a, b in segs:
        if (b - a + 1) > 0.8 * pitch:  # too wide for a barline (a clef, a block of beams)
            continue
        x = float(xs[(a + b) // 2])
        if five and not _stands_alone(ink, staff, x, pitch, thick):
            continue
        if bars and x - bars[-1] < 1.3 * pitch:  # double / final barline: one barline
            continue
        bars.append(x)
    return [x for x in bars if x0 + 1.5 * pitch < x < x1 - 1.5 * pitch]


def _stands_alone(ink, staff, x, pitch, thick):
    """A barline is a thin vertical standing on its own once the staff lines are gone;
    a stem stays joined to its note head or beam. Accidentals and time signatures
    beside a barline don't touch it.

    Staff lines are removed the classic way: only pixels near a line whose vertical
    run is about one line thick, so heads and beams crossing a line stay whole."""
    h, w = ink.shape
    ya = int(max(0, _line_y(staff, 0, x) - 0.6 * pitch))
    yb = int(min(h, _line_y(staff, 4, x) + 0.6 * pitch))
    xa, xb = int(max(0, x - 1.5 * pitch)), int(min(w, x + 1.5 * pitch))
    win = ink[ya:yb, xa:xb].copy()
    vlab, vn = ndimage.label(win, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], bool))
    vlen = np.bincount(vlab.ravel())
    short = (vlen[vlab] <= thick + 2) & win
    near = np.zeros_like(win)
    cols = np.arange(xa, xb)
    for k in range(5):
        ys = np.round(_line_y(staff, k, cols)).astype(int) - ya
        for o in range(-(thick + 3), thick + 4):
            r = ys + o
            okr = (r >= 0) & (r < win.shape[0])
            near[r[okr], np.nonzero(okr)[0]] = True
    win &= ~(short & near)
    lab, n = ndimage.label(win, structure=np.ones((3, 3), bool))
    cx = int(x) - xa
    t0, t1 = int(_line_y(staff, 0, x)) - ya, int(_line_y(staff, 4, x)) - ya
    ids = set(np.unique(lab[max(0, t0):t1, max(0, cx - 1):cx + 2])) - {0}
    if not ids:
        return False
    objs = ndimage.find_objects(lab)
    return all(objs[i - 1][1].stop - objs[i - 1][1].start <= 0.45 * pitch + 2 for i in ids)


def staff_line_mask(ink, staff):
    """Pixels on the staff lines themselves (so they don't count as clutter)."""
    h, w = ink.shape
    m = np.zeros_like(ink)
    xs = np.arange(w)
    for k in range(len(staff["lines"])):
        ys = np.round(_line_y(staff, k, xs)).astype(int)
        for o in (-2, -1, 0, 1, 2):
            m[np.clip(ys + o, 0, h - 1), xs] = True
    return m


def find_multirests(ink, arr, system, barlines, pitch):
    """{bar index within system: bar count} for multi-bar rests (thick bar on the middle line)."""
    staff = system["staves"][0]
    if len(staff["lines"]) != 5:
        mid_k, half = 0, 0.35 * pitch
    else:
        mid_k, half = 2, 0.35 * pitch
    edges = [staff["x0"]] + barlines + [staff["x1"]]
    out = {}
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        xs = np.arange(int(a + 0.3 * pitch), int(b - 0.3 * pitch))
        if len(xs) < 3 * pitch:
            continue
        yc = np.array([_line_y(staff, mid_k, x) for x in xs])
        filled = np.mean([ink[int(round(y - half)):int(round(y + half)) + 1, x].mean() >= 0.85 for x, y in zip(xs, yc)])
        if filled < 0.45:
            continue
        top = _line_y(staff, 0, (a + b) / 2)
        if len(staff["lines"]) == 1:
            top -= 2 * pitch
        n = read_digits(arr, (a, top - 4.5 * pitch, b, top - 2), pitch, "middle", skip_bottom=False)
        out[i] = n if n and 1 < n < 200 else None
    return out


def find_boxes(ink, arr, systems, pitch):
    """Boxed rehearsal letters: [(letter, x0, y0, x1, y1, system index)]."""
    h, w = ink.shape
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        bh, bw = y1 - y0, x1 - x0
        if not (1.5 * pitch <= bh <= 4.8 * pitch and 1.2 * pitch <= bw <= 7.0 * pitch):
            continue
        comp = lab[y0:y1, x0:x1] == i
        t = max(2, int(0.15 * pitch))
        border = np.concatenate([comp[:t].any(axis=0), comp[-t:].any(axis=0), comp[:, :t].any(axis=1), comp[:, -t:].any(axis=1)])
        if border.mean() < 0.75:  # box lines are often a little broken in scans
            continue
        c = max(t, int(0.2 * min(bh, bw)))
        corners = [comp[:c, :c].any(), comp[:c, -c:].any(), comp[-c:, :c].any(), comp[-c:, -c:].any()]
        if sum(corners) < 3:  # square corners: a box, not an O
            continue
        inner = comp[t:-t, t:-t]
        if inner.size == 0 or inner.mean() > 0.45:  # a box is mostly hollow
            continue
        # which system is it above?
        k = next((k for k, s in enumerate(systems) if s["band"][0] <= y1 <= s["staves"][0]["top"] + pitch), None)
        if k is None:
            continue
        txt = read_box_letter(arr, comp, x0, y0, x1, y1)
        if txt:
            found.append((txt, x0, y0, x1, y1, k))
    return found


def read_digits(arr, box, pitch, pick="left", skip_bottom=True):
    """Read a number from the small free-standing blobs in box (x0, y0, x1, y1).

    Blobs running into the bottom of the box (a clef, the staff) are ignored, and only
    the tight box around one run of digit-sized blobs is read: `pick` chooses the
    leftmost run or the one nearest the middle."""
    h, w = arr.shape
    xa, ya, xb, yb = [int(round(v)) for v in box]
    xa, ya, xb, yb = max(0, xa), max(0, ya), min(w, xb), min(h, yb)
    if xb - xa < 5 or yb - ya < 5:
        return None
    reg = arr[ya:yb, xa:xb] < 200
    lab, n = ndimage.label(reg, structure=np.ones((3, 3), bool))
    blobs = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if skip_bottom and sl[0].stop >= reg.shape[0] - 1:
            continue
        if 0.7 * pitch <= bh <= 2.6 * pitch and bw <= 2.2 * pitch and (lab[sl] == i).sum() >= 0.06 * bh * bw:
            blobs.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop))
    if not blobs:
        return None
    blobs.sort()
    groups = [[blobs[0]]]
    for bb in blobs[1:]:
        g = groups[-1]
        if bb[0] - g[-1][1] <= 0.8 * pitch and abs(bb[3] - g[-1][3]) <= 0.5 * pitch:
            g.append(bb)
        else:
            groups.append([bb])
    if pick == "left":
        group = groups[0]
    else:
        mid = (xb - xa) / 2
        group = min(groups, key=lambda g: abs((g[0][0] + g[-1][1]) / 2 - mid))
    x0 = min(g[0] for g in group) + xa
    x1 = max(g[1] for g in group) + xa
    y0 = min(g[2] for g in group) + ya
    y1 = max(g[3] for g in group) + ya
    for psm in (7, 8):
        txt = _crop_ocr(arr, (x0 - 2, y0 - 2, x1 + 2, y1 + 2), psm, "0123456789")
        if txt.isdigit():
            return int(txt)
    return None


def read_box_letter(arr, comp, x0, y0, x1, y1):
    """The letter(s) inside a rehearsal box, with the box's own edges kept out of the
    crop (they read as I, J or a doubled letter)."""
    bh, bw = y1 - y0, x1 - x0
    # border thickness: how far in from each edge the box line runs
    def depth(profile):
        d = 0
        while d < len(profile) and profile[d] > 0.6:
            d += 1
        return d
    rows, cols = comp.mean(axis=1), comp.mean(axis=0)
    t = max(depth(rows), depth(rows[::-1]), depth(cols), depth(cols[::-1]), 1) + 2
    txt = _crop_ocr(arr, (x0 + t, y0 + t, x1 - t, y1 - t), 8, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    txt = re.sub(r"[^A-Z]", "", txt)
    single = bw < 1.0 * bh  # a one-letter box is taller than wide
    if single and len(txt) == 2:
        if txt[0] == txt[1]:
            txt = txt[0]
        else:
            txt = txt.strip("IJL") or txt
    if single and len(txt) > 1:
        return None
    return txt if 1 <= len(txt) <= 2 else None


def read_bar_number(arr, system, pitch, left):
    """The bar number printed above the start of a system (above the clef), or None.
    `left` is the page's leftmost staff start, since one staff's x0 can be mis-measured."""
    staff = system["staves"][0]
    top = _line_y(staff, 0, left)
    if len(staff["lines"]) == 1:
        top -= 2 * pitch
    n = read_digits(arr, (left - 2 * pitch, top - 6.5 * pitch, left + 9 * pitch, top - 0.8 * pitch), pitch, "left")
    return n if n and 0 < n < 2000 else None


def eq_x(words, at=None):
    """x of an '=' on a line, from Tesseract's word boxes (chars spread evenly).

    `at` is the '=' character's index in the line text (words joined by spaces), for
    lines like "♬ = ♪ (♪ = c.172)" where the number belongs to the second one."""
    pos = 0
    first = None
    for wd, x0, y0, x1, y1 in words:
        for i, ch in enumerate(wd):
            if ch == "=":
                x = x0 + (x1 - x0) * i / max(len(wd), 1)
                if at is None or pos + i == at:
                    return x
                first = first if first is not None else x
        pos += len(wd) + 1
    return first


def find_equals(ink, ex, line_box, th):
    """Left edge of the '=' sign near ex: two short horizontal bars, one above the other."""
    h, w = ink.shape
    ya, yb = int(max(0, line_box[1] - 0.3 * th)), int(min(h, line_box[3] + 0.3 * th))
    xa, xb = int(max(0, ex - 1.5 * th)), int(min(w, ex + 1.5 * th))
    if xb - xa < 4 or yb - ya < 4:
        return None
    lab, n = ndimage.label(ink[ya:yb, xa:xb], structure=np.ones((3, 3), bool))
    bars = []
    for sl in ndimage.find_objects(lab):
        bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if bw >= 2.2 * bh and 0.35 * th <= bw <= 1.6 * th:
            bars.append((sl[1].start + xa, sl[1].stop + xa, (sl[0].start + sl[0].stop) / 2 + ya))
    best = None
    for i, a in enumerate(bars):
        for b in bars[i + 1:]:
            overlap = min(a[1], b[1]) - max(a[0], b[0])
            if overlap > 0.6 * min(a[1] - a[0], b[1] - b[0]) and 0.15 * th <= abs(a[2] - b[2]) <= 0.8 * th:
                x = min(a[0], b[0])
                if best is None or abs(x - ex) < abs(best - ex):
                    best = x
    return best


def note_unit(ink, gray, words, line_box, pitch, at=None):
    """Beat unit from the note glyph just left of '=': (unit, sure).

    Scanned stems are often broken, so this reads the note head: hollow means a minim,
    filled a crotchet (a quaver only if a flag survives), and a small blob between
    the head and the '=' means dotted."""
    ex = eq_x(words, at)
    if ex is None:
        return "crotchet", False
    alpha = [w for w in words if re.fullmatch(r"[A-Za-z]{3,}\.?", w[0])]
    th = np.median([w[4] - w[2] for w in alpha]) if alpha else (line_box[3] - line_box[1])
    h, w = ink.shape
    ya, yb = int(line_box[1] - 1.8 * th), int(line_box[3] + 0.4 * th)
    ex = find_equals(ink, ex, line_box, th) or ex - 0.2 * th
    xa, xb = int(ex - 2.6 * th), int(ex - 1)
    ya, yb, xa, xb = max(0, ya), min(h, yb), max(0, xa), min(w, xb)
    if xb - xa < 4 or yb - ya < 4:
        return "crotchet", False
    reg = ink[ya:yb, xa:xb].copy()
    for wd in alpha:  # the tempo word's letters are not the note
        reg[max(0, wd[2] - ya):max(0, wd[4] - ya), max(0, wd[1] - xa):max(0, wd[3] - xa)] = False
    lab, n = ndimage.label(reg, structure=np.ones((3, 3), bool))
    objs = ndimage.find_objects(lab)
    sizes = [(lab[sl] == i).sum() if sl else 0 for i, sl in enumerate(objs, 1)]
    # the note is the nearest real blob left of the '='
    cands = [(objs[k][1].stop, k + 1) for k in range(len(objs)) if sizes[k] >= 0.08 * th * th]
    if not cands:
        return "crotchet", False
    i = max(cands)[1]
    # a broken stem splits the note in two (flag + stem top, head + stem bottom):
    # join blobs that overlap it sideways and nearly touch it vertically
    group = {i}
    gy0, gy1 = objs[i - 1][0].start, objs[i - 1][0].stop
    gx0, gx1 = objs[i - 1][1].start, objs[i - 1][1].stop
    grew = True
    while grew:
        grew = False
        for k, sk in enumerate(objs, 1):
            if k in group or sk is None or sizes[k - 1] < 0.03 * th * th:
                continue
            xov = min(gx1, sk[1].stop) - max(gx0, sk[1].start)
            gap = max(sk[0].start - gy1, gy0 - sk[0].stop)
            if xov >= 1 and gap <= 0.35 * th:
                group.add(k)
                gy0, gy1 = min(gy0, sk[0].start), max(gy1, sk[0].stop)
                gx0, gx1 = min(gx0, sk[1].start), max(gx1, sk[1].stop)
                grew = True
    sl = (slice(gy0, gy1), slice(gx0, gx1))
    comp = np.isin(lab[sl], list(group))
    gh, gw = comp.shape
    widths = comp.sum(axis=1)
    third = max(1, gh // 3)
    # stem width from the narrowest middle rows (a quaver's flag hangs down beside the stem)
    stem_w = float(np.percentile(widths[third:gh - third], 20)) if gh >= 9 else 0.0
    tall = gh > 1.6 * gw and stem_w > 0
    if tall:
        # the head is at the heavier end; walk in from there while rows are wider than the stem
        bottom = widths[-third:].sum() >= widths[:third].sum()
        order = range(gh - 1, -1, -1) if bottom else range(gh)
        rows = []
        for r in order:
            if widths[r] > stem_w + 2:
                rows.append(r)
            elif rows:
                break
        if not rows:
            rows = list(range(gh - third, gh)) if bottom else list(range(third))
        r0, r1 = min(rows), max(rows)
    else:
        bottom, r0, r1 = True, 0, gh - 1
    head = comp[r0:r1 + 1]
    cols = np.nonzero(head.any(axis=0))[0]
    head = head[:, cols[0]:cols[-1] + 1]
    hr = np.arange(r0, r1 + 1)
    filled = ndimage.binary_fill_holes(head)
    gain = filled.sum() / max(head.sum(), 1)
    hy0, hx0 = sl[0].start + r0 + ya, sl[1].start + cols[0] + xa
    hh, hw = head.shape
    core = gray[hy0 + hh // 3: hy0 + hh - hh // 3, hx0 + hw // 3: hx0 + hw - hw // 3]
    hollow = gain > 1.2 or (core.size and float(core.mean()) > 140)
    # a flag: the far end of the stem is wider than the stem itself
    flag = False
    if tall:
        far = widths[:max(1, gh // 4)] if bottom else widths[-max(1, gh // 4):]
        flag = far.max() >= stem_w + max(2, 0.35 * hw)
    # dot: a small roundish blob right of the head, at head height, before the '='
    dotted = False
    for j, sj in enumerate(objs, 1):
        if j in group or sj is None:
            continue
        dh, dw = sj[0].stop - sj[0].start, sj[1].stop - sj[1].start
        cy = (sj[0].start + sj[0].stop) / 2 + ya
        cx0 = sj[1].start + xa
        if dh <= 0.55 * hh + 1 and dw <= 0.55 * hw + 1 and sizes[j - 1] >= 2 \
                and cx0 >= hx0 + 0.6 * hw and hy0 - 0.3 * hh <= cy <= hy0 + 1.3 * hh:
            dotted = True
    base = "minim" if hollow else ("quaver" if flag else "crotchet")
    return ("dotted-" if dotted else "") + base, True


# --------------------------------------------------------------------------- per page

def ocr_page(cdir, page):
    """Tesseract word boxes for a cached page image (cached as TSV)."""
    tsv = cdir / "ocr" / (page["image"].rsplit(".", 1)[0] + ".tsv")
    png = cdir / page["image"]
    if tsv.exists() and tsv.stat().st_mtime >= png.stat().st_mtime:
        text = tsv.read_text()
        return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
    tsv.parent.mkdir(exist_ok=True)
    rows = _tess(Image.open(png), 11, tsv=True)
    out = io.StringIO()
    if rows:
        wr = csv.DictWriter(out, fieldnames=list(rows[0].keys()), delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        wr.writeheader()
        wr.writerows(rows)
    tsv.write_text(out.getvalue())
    return rows


def text_lines(rows):
    """Group TSV words into lines: [(text, [(word, x0, y0, x1, y1)], (x0, y0, x1, y1))]."""
    lines = collections.OrderedDict()
    for r in rows:
        try:
            if r.get("level") != "5" or not (r.get("text") or "").strip():
                continue
            key = (r["block_num"], r["par_num"], r["line_num"])
            x, y, w_, h_ = int(r["left"]), int(r["top"]), int(r["width"]), int(r["height"])
        except (KeyError, ValueError, TypeError):
            continue
        lines.setdefault(key, []).append((r["text"].strip(), x, y, x + w_, y + h_))
    out = []
    for words in lines.values():
        words.sort(key=lambda t: t[1])
        # sparse mode can lump distant words into one line; split on big gaps
        group = [words[0]]
        for wd in words[1:]:
            if wd[1] - group[-1][3] > 3 * max(1, group[-1][4] - group[-1][2]):
                out.append(_mk_line(group))
                group = []
            group.append(wd)
        out.append(_mk_line(group))
    return out


def _mk_line(words):
    text = " ".join(w[0] for w in words)
    box = (min(w[1] for w in words), min(w[2] for w in words), max(w[3] for w in words), max(w[4] for w in words))
    return text, words, box


# --------------------------------------------------------------------------- time signatures

def unlined_staff(arr, staff, pitch, thick):
    """(ink inside the staff with the staff lines taken out, top row of the crop).

    Only pixels near a line whose vertical run is about one line thick are removed, so
    digits and note heads crossing a line stay whole."""
    L = staff["lines"]
    h, w = arr.shape
    ya, yb = max(0, int(L[0] - 0.7 * pitch)), min(h, int(L[-1] + 0.7 * pitch))
    reg = arr[ya:yb] < 200
    vl, _ = ndimage.label(reg, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], bool))
    ln = np.bincount(vl.ravel())
    short = (ln[vl] <= thick + 2) & reg
    near = np.zeros_like(reg)
    cols = np.arange(w)
    for k in range(len(L)):
        ys = np.round(_line_y(staff, k, cols)).astype(int) - ya
        for o in range(-(thick + 2), thick + 3):
            r = ys + o
            ok = (r >= 0) & (r < reg.shape[0])
            near[r[ok], cols[ok]] = True
    return reg & ~(short & near), ya


_DIGITS = None
_DN = 24


def _norm_shape(mask):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    a = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((_DN, _DN), Image.BILINEAR), np.float32) / 255
    return (a - a.mean()) / (a.std() + 1e-6)


def _digit_templates():
    """0-9 drawn in a few bold faces and in Bravura's time-signature digits."""
    global _DIGITS
    if _DIGITS is None:
        from PIL import ImageFont
        out = []
        sup = "/System/Library/Fonts/Supplemental/"
        for f in (sup + "Times New Roman Bold.ttf", sup + "Georgia Bold.ttf", sup + "Arial Bold.ttf",
                  sup + "Arial Black.ttf", "/Library/Fonts/Bravura.otf"):
            try:
                font = ImageFont.truetype(f, 120)
            except OSError:
                continue
            for i, d in enumerate("0123456789"):
                ch = chr(0xE080 + i) if f.endswith("Bravura.otf") else d
                im = Image.new("L", (400, 400), 0)
                ImageDraw.Draw(im).text((200, 200), ch, font=font, fill=255, anchor="mm")
                t = _norm_shape(np.asarray(im) > 127)
                if t is not None:
                    out.append((d, t))
        _DIGITS = out
    return _DIGITS


def _read_half(mask, pitch):
    """(digits, score) for one half of a time signature: one digit, or two side by side (12, 16)."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    objs = [sl for sl in ndimage.find_objects(lab) if sl and (sl[0].stop - sl[0].start) > 0.5 * mask.shape[0]]
    if not objs:
        return "", 0.0
    x0, x1 = min(o[1].start for o in objs), max(o[1].stop for o in objs)
    if x1 - x0 <= 1.35 * pitch or len(objs) == 1:  # one digit (a broken 3 is still one digit)
        pieces = [np.isin(lab, [i + 1 for i, o in enumerate(ndimage.find_objects(lab)) if o in objs])]
    else:
        objs.sort(key=lambda o: o[1].start)
        pieces = [lab[o] > 0 for o in objs[:2]]
    out, scores = "", []
    for m in pieces:
        v = _norm_shape(m)
        if v is None:
            return "", 0.0
        score, d = max(((float((v * t).mean()), d) for d, t in _digit_templates()), key=lambda z: z[0])
        out += d
        scores.append(score)
    return out, min(scores)


def find_time_signatures(arr, staff, pitch, thick):
    """Time signatures on a 5-line staff: [{"x0", "x1", "num", "den"}].

    A time signature is two digits stacked in the staff, each two spaces tall; scanned,
    they often fuse through the middle line into one dense blob over the whole staff."""
    if len(staff["lines"]) != 5:
        return []
    L = staff["lines"]
    mask, ya = unlined_staff(arr, staff, pitch, thick)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    spans, ups, los = [], [], []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        y0, y1, x0, x1 = sl[0].start + ya, sl[0].stop + ya, sl[1].start, sl[1].stop
        bh, bw = y1 - y0, x1 - x0
        fill = (lab[sl] == i).mean()
        inside = y0 > L[0] - 0.7 * pitch and y1 < L[4] + 0.7 * pitch
        if 3.4 * pitch <= bh <= 5.2 * pitch and 0.8 * pitch <= bw <= 2.8 * pitch and fill >= 0.45 and inside:
            spans.append((x0, x1))
        elif 1.4 * pitch <= bh <= 2.5 * pitch and 0.35 * pitch <= bw <= 1.9 * pitch and fill >= 0.18:
            cy = (y0 + y1) / 2
            if abs(cy - L[1]) < 0.45 * pitch and inside:
                ups.append((x0, x1))
            elif abs(cy - L[3]) < 0.45 * pitch and inside:
                los.append((x0, x1))
    for u in ups:  # separate digits stacked one over the other
        for lo in los:
            if abs((u[0] + u[1]) / 2 - (lo[0] + lo[1]) / 2) < 0.6 * pitch:
                spans.append((min(u[0], lo[0]), max(u[1], lo[1])))
    mid = int(round(L[2])) - ya
    found = []
    for x0, x1 in sorted(set(spans)):
        if any(abs(x0 - f["x0"]) < pitch for f in found):
            continue
        sub = mask[:, max(0, x0 - 2):x1 + 3]
        num, sn = _read_half(sub[:mid + 1], pitch)
        den, sd = _read_half(sub[mid:], pitch)
        if min(sn, sd) < 0.33 or not num or not den:
            continue
        if not (1 <= int(num) <= 16) or int(den) not in (1, 2, 4, 8, 16):
            continue
        found.append({"x0": int(x0), "x1": int(x1), "num": int(num), "den": int(den)})
    return found


def page_layout(arr, page):
    """Barlines, multi-bar rests and printed bar numbers per system, and rehearsal boxes."""
    ink = arr < 200
    pitch = page["staff_pitch"]
    systems = page["systems"]
    sysinfo = []
    left = min((sy["staves"][0]["x0"] for sy in systems), default=0)
    for k, sy in enumerate(systems):
        bl = find_barlines(ink, sy, pitch, min(int(page.get("line_thickness", 3)), 4))
        mr = find_multirests(ink, arr, sy, bl, pitch)
        num = read_bar_number(arr, sy, pitch, left)
        ts = find_time_signatures(arr, sy["staves"][0], pitch, min(int(page.get("line_thickness", 3)), 4))
        sysinfo.append({"barlines": bl, "multirests": mr, "number": num, "time": ts})
    return sysinfo, find_boxes(ink, arr, systems, pitch)


def analyse_page(cdir, page):
    """Everything readable on one page, positioned by system and x."""
    arr = np.asarray(Image.open(cdir / page["image"]).convert("L"))
    ink = arr < 200
    pitch = page["staff_pitch"]
    systems = page["systems"]
    sysinfo, boxes = page_layout(arr, page)
    marks = []
    for text, words, box in text_lines(ocr_page(cdir, page)):
        cy = (box[1] + box[3]) / 2
        k = next((k for k, s in enumerate(systems) if s["band"][0] <= cy < s["staves"][0]["top"]), None)
        if k is None:
            continue
        m = NUM_RE.search(text)
        has_word = WORD_RE.search(text)
        if not m and not has_word:
            continue
        mark = {"system": k, "x": box[0], "box": box, "raw": text}
        if m:
            num = int(m[1])
            if not 30 <= num <= 260:
                continue
            # word box holding the number, for the glyph search
            unit, sure = note_unit(ink, arr, words, box, pitch, at=m.start())
            label = text[:m.start()].strip()
            mark.update(tempo=num, unit=unit, unit_sure=sure, words=_clean_words(label))
        else:
            words_ = _clean_words(text)
            if words_ and "=" in text:  # "Doppio Tempo 𝅗𝅥 = ♩": the beat unit changes
                words_ += " (note = note: the beat unit changes here)"
            mark.update(tempo=None, words=words_)
        if mark["words"] or mark.get("tempo"):
            marks.append(mark)
    return {"systems": sysinfo, "boxes": boxes, "marks": marks, "pitch": pitch}


QUALIFIERS = {"poco", "più", "piu", "meno", "molto", "a", "tempo", "con", "un", "e", "assai", "quasi",
              "doppio", "ma", "non", "troppo", "sempre", "subito", "primo", "l'istesso"}
FIXES = [(r"\b(pits|pit|plu|pili|piu|pi)\b", "più"), (r"\bPeco\b", "Poco"), (r"\bgrandiose\b", "grandioso"),
         (r"\b(sient|silent|slent)\.?", "slent."), (r"\bIl\b|\bIf\b", ""), (r"\bpocoa\b", "poco a")]


def _clean_words(text):
    """The musical words of a direction, from the first tempo word (and the qualifiers
    just before it, as in 'Poco meno mosso') to the end, without glyph debris."""
    toks = []
    for wd in text.split():
        wd2 = wd.strip("|[](){}<>«»;:,'\"/\\_-—=~©¢")
        if re.fullmatch(r"[A-Z]{1,2}", wd2):  # a rehearsal letter read along with the text
            continue
        if re.fullmatch(r"[A-Za-zÀ-ÿ.']{2,}", wd2) or wd2 in ("a", "e"):
            toks.append(wd2)
    s = " ".join(toks)
    for pat, rep in FIXES:
        s = re.sub(pat, rep, s, flags=re.I)
    toks = s.split()
    first = next((i for i, t in enumerate(toks) if WORD_RE.fullmatch(t.strip(".").lower()) or WORD_RE.search(t)), None)
    if first is None:
        return ""
    while first > 0 and toks[first - 1].lower() in QUALIFIERS:
        first -= 1
    out = " ".join(toks[first:])
    out = re.sub(r"\s+", " ", out).strip()
    return out[0].upper() + out[1:] if out else ""


def _norm(words):
    return re.sub(r"[^a-zà-ÿ ]", "", words.lower()).strip()


# --------------------------------------------------------------------------- bars

def number_bars(pages_info):
    """Give each system its first bar number.

    The printed numbers are the anchors, but OCR misreads some (112 → 142) or drops a
    digit (158 → 18). Pick the longest chain of printed numbers that rises in step with
    the counted bars: counting comes up short more often than long (a missed barline
    or rest count), so a gap may run ahead of the count, but not behind it or wildly."""
    systems = [s for pinfo in pages_info for s in pinfo["systems"]]
    for s in systems:
        s["count"] = len(s["barlines"]) + 1 + sum((n or 1) - 1 for n in s["multirests"].values())
    n = len(systems)
    if not n:
        return
    nums = [s["number"] for s in systems]
    if nums[0] is None:
        nums[0] = 1  # the first system starts at bar 1
    cum = np.concatenate([[0], np.cumsum([s["count"] for s in systems])])
    best = [1 if v is not None else 0 for v in nums]
    prev = [-1] * n
    for j in range(n):
        if nums[j] is None:
            continue
        for i in range(j):
            if nums[i] is None or best[i] == 0:
                continue
            gap, counted = nums[j] - nums[i], cum[j] - cum[i]
            if counted - 2 <= gap <= 3 * counted + 20 and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    j = int(np.argmax(best))
    anchors = {}
    while j >= 0:
        anchors[j] = nums[j]
        j = prev[j]
    nxt = None
    starts = [None] * n
    run = 0
    for k, s in enumerate(systems):
        if k in anchors:
            starts[k] = anchors[k]
        else:
            starts[k] = run + 1
        run = starts[k] + s["count"] - 1
    # an estimate must not run into the next anchor
    for k in range(n - 2, -1, -1):
        if k not in anchors and starts[k + 1] is not None:
            starts[k] = min(starts[k], starts[k + 1] - 1)
    for k, s in enumerate(systems):
        s["start"] = starts[k]
        s["agree"] = k in anchors


def bar_at(s, x, pitch):
    """Bar number at x within a numbered system."""
    bar = s["start"]
    for i, bl in enumerate(s["barlines"]):
        if bl < x:
            bar += (s["multirests"].get(i) or 1) if i in s["multirests"] else 1
    return bar


def part_events(pages_info):
    """Letters (with bars), marks (with bars) and the last bar, for one part."""
    number_bars(pages_info)
    letters, marks = [], []
    for pg, pinfo in enumerate(pages_info):
        p = pinfo["pitch"]
        for (txt, x0, y0, x1, y1, k) in pinfo["boxes"]:
            s = pinfo["systems"][k]
            letters.append({"letter": txt, "bar": bar_at(s, (x0 + x1) / 2 + 0.6 * p, p), "page": pg + 1, "box": (x0, y0, x1, y1)})
        for m in pinfo["marks"]:
            s = pinfo["systems"][m["system"]]
            bar = m["bar"] = bar_at(s, m["x"] + 0.5 * p, p)
            # a mark beside a rehearsal letter belongs to it
            near = [b for b in pinfo["boxes"] if b[5] == m["system"] and -4 * p <= m["x"] - b[3] <= 3 * p
                    and abs((b[1] + b[3]) / 2 - (m["box"][1] + m["box"][3]) / 2) < 4.5 * p]
            marks.append(dict(m, bar=bar, page=pg + 1, letter=near[0][0] if near else None))
    systems = [s for pinfo in pages_info for s in pinfo["systems"]]
    end = systems[-1]["start"] + systems[-1]["count"] - 1 if systems else 0
    return letters, marks, end


# --------------------------------------------------------------------------- bar layout

LAYOUT_VERSION = 3


def bar_layout(cdir, meta, threads=None):
    """Where every bar is in one part: per system its first bar, barline x positions and
    multi-bar rests, plus the rehearsal letters. Cached as bars.json beside the page images."""
    import json
    path = cdir / "bars.json"
    key = {"layout": LAYOUT_VERSION, "sha1": meta.get("sha1"), "cache": meta.get("version")}
    if path.exists():
        try:
            d = json.loads(path.read_text())
            if d.get("key") == key:
                for pg in d["pages"]:
                    for s in pg["systems"]:
                        s["multirests"] = {int(k): v for k, v in s["multirests"].items()}
                return d
        except (OSError, ValueError, KeyError):
            pass
    threads = threads or max(2, (os.cpu_count() or 4) - 1)

    def one(page):
        arr = np.asarray(Image.open(cdir / page["image"]).convert("L"))
        sysinfo, boxes = page_layout(arr, page)
        return {"systems": sysinfo, "boxes": boxes, "pitch": page["staff_pitch"], "marks": []}

    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        infos = list(ex.map(one, meta["pages"]))
    letters, _, end = part_events(infos)
    pages = []
    for page, info in zip(meta["pages"], infos):
        pages.append({"index": page["index"], "pitch": page["staff_pitch"], "systems": [
            {"start": s["start"], "count": s["count"], "barlines": s["barlines"], "multirests": s["multirests"],
             "printed": bool(s.get("agree")), "x0": sy["x0"], "x1": sy["x1"], "band": sy["band"],
             "time": [dict(t, bar=time_bar(s, t, sy["x1"], page["staff_pitch"])) for t in s.get("time", [])]}
            for s, sy in zip(info["systems"], page["systems"])]})
    d = {"key": key, "pages": pages, "end": end,
         "letters": [{"letter": l["letter"], "bar": l["bar"]} for l in letters]}
    path.write_text(json.dumps(d))
    return d


def time_bar(s, t, x1, pitch):
    """The bar a time signature starts. One at the very end of a line (x1 is the line's
    right end) is the courtesy signature for the next line's first bar."""
    if t["x0"] > x1 - 3 * pitch:
        return s["start"] + s["count"]
    return bar_at(s, t["x0"] + 1, pitch)


def clip_bars(layout, clips, marks=None):
    """(first bar, last bar) an excerpt covers, from where its clips sit on the page.

    With the tempo map's letter→bar table, bars in systems whose number was estimated
    (not read off the page) are corrected against it; a printed number is trusted."""
    pages = {p["index"]: p for p in layout["pages"]}

    def systems_in(clip):
        p = pages.get(int(clip["page"]))
        if not p or not p["systems"]:
            return p, []
        x0, y0, x1, y1 = clip["rect_px"]
        hit = []
        for s in p["systems"]:
            a, b = s["band"]
            if min(b, y1) - max(a, y0) > 0.4 * (b - a):
                hit.append(s)
        if not hit:  # a thin clip: the system it sits in
            cy = (y0 + y1) / 2
            hit = [min(p["systems"], key=lambda s: abs((s["band"][0] + s["band"][1]) / 2 - cy))]
        return p, hit

    p, ss = systems_in(clips[0])
    if not ss:
        return None
    s, pitch = ss[0], p["pitch"]
    x0 = clips[0]["rect_px"][0]
    first = s["start"] if x0 <= s["x0"] + 2 * pitch else bar_at(s, x0 + 0.8 * pitch, pitch)
    if not s.get("printed"):
        first = align_bar(first, layout["letters"], marks)
    p, ss = systems_in(clips[-1])
    if not ss:
        return None
    s, pitch = ss[-1], p["pitch"]
    x1 = clips[-1]["rect_px"][2]
    last_bar = s["start"] + s["count"] - 1
    last = last_bar if x1 >= s["x1"] - 2 * pitch else bar_at(s, x1 - 0.8 * pitch, pitch)
    if not s.get("printed"):
        last = align_bar(last, layout["letters"], marks)
    return first, max(first, last)


def locate_bar(layout, bar, marks=None):
    """Where map bar `bar` starts in one part: [{page, x, band}]. The inverse of clip_bars:
    printed system numbers are trusted, elsewhere the bar is counted from this part's own
    nearest rehearsal letter. A bar the part has no line for (inside a multi-bar rest, or
    an unread line) goes at the end of the last line before it."""
    def own(b):
        prev = [(marks[l["letter"]], l["bar"]) for l in layout["letters"]
                if marks and l["letter"] in marks and marks[l["letter"]] <= b]
        if not prev:
            return b
        mb, pb = max(prev)
        return pb + (b - mb)

    def place(lp, s, b):
        x, cur = s["x0"], s["start"]
        for i, bl in enumerate(s["barlines"]):
            if cur >= b:
                break
            cur += (s["multirests"].get(i) or 1) if i in s["multirests"] else 1
            x = bl
        return {"page": lp["index"], "x": x, "band": s["band"], "first": x == s["x0"]}

    systems = [(lp, s) for lp in layout["pages"] for s in lp["systems"]]
    hits = []
    for lp, s in systems:
        b = bar if s.get("printed") else own(bar)
        if s["start"] <= b <= s["start"] + s["count"] - 1:
            hits.append(place(lp, s, b))
    if hits:
        return hits[:1]
    b = own(bar)
    before = [(lp, s) for lp, s in systems if s["start"] <= b]
    if not before:
        return []
    lp, s = before[-1]
    return [place(lp, s, b)]


def map_bar_at(layout, page, x, y, marks=None):
    """The map's bar number at a point on a page of one part (None off the music)."""
    lp = next((p for p in layout["pages"] if p["index"] == page), None)
    if not lp or not lp["systems"]:
        return None
    s = min(lp["systems"], key=lambda s: 0 if s["band"][0] <= y < s["band"][1] else min(abs(y - s["band"][0]), abs(y - s["band"][1])))
    bar = bar_at(s, x, lp["pitch"])
    return bar if s.get("printed") else align_bar(bar, layout["letters"], marks)


def align_bar(bar, letters, marks):
    """Correct a part's own bar count against the tempo map's letter→bar table, measuring
    from this part's nearest letter before the bar (cancels the part's counting drift)."""
    if not marks or bar is None:
        return bar
    prev = [(l["bar"], l["letter"]) for l in letters if l["letter"] in marks and l["bar"] <= bar]
    if not prev:
        return bar
    pb, L = max(prev)
    return marks[L] + (bar - pb)


# --------------------------------------------------------------------------- voting

def vote(parts):
    """Combine per-part letters and marks into one draft."""
    letter_bars = collections.defaultdict(list)
    for name, (letters, _, _) in parts.items():
        for l in letters:
            letter_bars[l["letter"]].append(l["bar"])
    table = {}
    for letter, bars in letter_bars.items():
        bar, cnt = collections.Counter(bars).most_common(1)[0]
        # the mode can be thin when parts disagree by a bar; use the median of the near ones
        near = [b for b in bars if abs(b - bar) <= 2]
        bar = int(np.median(near))
        if len(near) >= 2 or len(parts) == 1:
            table[letter] = {"bar": bar, "votes": len(near), "seen": len(bars)}
    clean = {}
    for L in sorted(table, key=lambda L: (len(L), L)):  # letters must rise with bar number
        if clean and table[L]["bar"] <= max(v["bar"] for v in clean.values()):
            continue
        clean[L] = table[L]
    table = clean

    piece_end = int(np.median([end for _, _, end in parts.values()])) if parts else 10 ** 6
    evs = []
    for name, (letters, marks, _) in parts.items():
        # this part's own letters, in order, that agree with the voted list
        own = sorted(((l["bar"], l["letter"]) for l in letters if l["letter"] in table), key=lambda t: t[0])
        mono, last = [], None
        for bar, L in own:
            if last is None or table[L]["bar"] > table[last]["bar"]:
                mono.append((bar, L))
                last = L
        for m in marks:
            if m.get("letter") in table:
                g = table[m["letter"]]["bar"]
            else:
                prev = [(bar, L) for bar, L in mono if bar <= m["bar"]]
                if prev:
                    # measure from this part's nearest letter: cancels its counting drift
                    bar, L = prev[-1]
                    g = table[L]["bar"] + (m["bar"] - bar)
                else:
                    g = m["bar"]
            if g <= piece_end + 2:  # past the end: a part whose counting ran away
                evs.append(dict(m, part=name, gbar=g))

    def summarise(c, letter_first=True):
        bars = [e["gbar"] for e in c]
        bar = collections.Counter(bars).most_common(1)[0][0]
        if letter_first:
            on_letter = [table[e["letter"]]["bar"] for e in c if e.get("letter") in table]
            if on_letter:
                lb = collections.Counter(on_letter).most_common(1)[0][0]
                if len(on_letter) >= 0.4 * len(c) and abs(lb - bar) <= 2:
                    bar = lb
        words = collections.Counter(e["words"] for e in c if e["words"]).most_common(1)
        return bar, (words[0][0] if words else ""), len({e["part"] for e in c})

    # tempo marks: the same number within a few bars is one marking
    tempo_evs = sorted((e for e in evs if e.get("tempo") is not None), key=lambda e: e["gbar"])
    clusters = []
    for e in tempo_evs:
        for c in clusters:
            if c[0]["tempo"] == e["tempo"] and abs(c[0]["gbar"] - e["gbar"]) <= 3:
                c.append(e)
                break
        else:
            clusters.append([e])
    tempos = []
    for c in clusters:
        bar, words, nparts = summarise(c)
        weights = collections.Counter()
        for e in c:
            weights[e["unit"]] += 2 if e.get("unit_sure") else 1
        unit, uw = weights.most_common(1)[0]
        tempos.append({"bar": bar, "tempo": c[0]["tempo"], "unit": unit, "unit_share": uw / sum(weights.values()),
                       "units": dict(weights), "words": words, "parts": nparts, "n": len(c)})
    tempos.sort(key=lambda t: t["bar"])

    # directions without a number: same words within a few bars are one direction
    dir_evs = sorted((e for e in evs if e.get("tempo") is None and e["words"]), key=lambda e: e["gbar"])
    dclusters = []
    for e in dir_evs:
        for c in dclusters:
            if _norm(c[0]["words"]) == _norm(e["words"]) and abs(np.median([x["gbar"] for x in c]) - e["gbar"]) <= 3:
                c.append(e)
                break
        else:
            dclusters.append([e])
    directions = []
    for c in dclusters:
        bar, words, nparts = summarise(c)
        # already said by a tempo mark there
        if any(abs(t["bar"] - bar) <= 2 and _norm(t["words"]) and _norm(t["words"]) in _norm(words) for t in tempos):
            continue
        directions.append({"bar": bar, "words": words, "parts": nparts})
    directions.sort(key=lambda d: d["bar"])

    # one marking split by OCR into two lines: "Agitato e poco a" + "poco accel. ♩ = 63",
    # or "Cantabile e un" + "♩ = 63"
    used = set()
    for t in tempos:
        for k, d in enumerate(directions):
            if k in used or abs(d["bar"] - t["bar"]) > 2 or d["parts"] < 2:
                continue
            dw = d["words"]
            plain = _norm(dw) in ("rit", "rall", "accel", "slent", "ritenuto", "poco rit", "poco accel")
            if not t["words"] and not plain:
                t["words"], t["parts"] = dw + " …", max(t["parts"], d["parts"])
                used.add(k)
            elif t["words"] and dw.split()[-1].lower() in QUALIFIERS and \
                    t["words"].split()[0].lower().strip(".") in ("poco", "accel", "a", "mesto", "più"):
                # "Agitato e poco a" + "poco accel." -> one marking
                t["words"] = dw + " " + t["words"][0].lower() + t["words"][1:]
                used.add(k)
    directions = [d for k, d in enumerate(directions) if k not in used]
    return table, tempos, directions


def position_label(bar, marks_table):
    """'C' if a letter falls on the bar, 'C+4' inside a letter's section, else 'b34'."""
    best = None
    for L, v in marks_table.items():
        if v["bar"] <= bar and (best is None or v["bar"] > marks_table[best]["bar"]):
            best = L
    if best is None:
        return f"b{bar}"
    off = bar - marks_table[best]["bar"]
    return best if off == 0 else f"{best}+{off}"


# --------------------------------------------------------------------------- time signatures across parts

def vote_times(layouts, marks):
    """Time signature changes agreed across parts: [{"bar", "num", "den", "parts"}].

    layouts: {part name: bar_layout}. Each part's bars are corrected against the letter
    table (as for tempo marks), the same signature within two bars is one reading, and a
    change needs enough parts behind it; restating the signature in force is not a change."""
    evs = []
    for name, lay in layouts.items():
        for pg in lay["pages"]:
            for s in pg["systems"]:
                for t in s.get("time", []):
                    bar = t["bar"] if s.get("printed") else align_bar(t["bar"], lay["letters"], marks)
                    evs.append((bar, t["num"], t["den"], name))
    evs.sort()
    # group by position first: one printed signature is often misread (3/4 as 4/4 or 13/4)
    # or placed a bar out in some parts, so the value is voted within each group
    clusters = []
    for e in evs:
        if clusters and e[0] - clusters[-1][-1][0] <= 2:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    with_any = len({e[3] for e in evs}) or 1
    need = max(2, round(0.2 * with_any)) if with_any > 2 else 1
    out = []
    for c in clusters:
        parts = {e[3] for e in c}
        if len(parts) < need:
            continue
        # one vote per part: its most common reading here
        per_part = {}
        for e in c:
            per_part.setdefault(e[3], []).append(e)
        votes = collections.Counter()
        bars = collections.Counter()
        for es in per_part.values():
            sig = collections.Counter((e[1], e[2]) for e in es).most_common(1)[0][0]
            votes[sig] += 1
            bars[es[0][0]] += 1
        (num, den), n = votes.most_common(1)[0]
        out.append({"bar": bars.most_common(1)[0][0], "num": num, "den": den, "parts": len(parts),
                    "agree": n})
    kept = []
    for t in out:
        if kept and (t["num"], t["den"]) == (kept[-1]["num"], kept[-1]["den"]):
            continue  # restating the signature in force is not a change
        kept.append(t)
    return kept


def time_yaml(times, marks):
    """The `time:` section of a tempo map. marks: letter → bar (or the draft's letter records)."""
    marks = {L: (v if isinstance(v, dict) else {"bar": v}) for L, v in (marks or {}).items()}
    if not times:
        return ["time: {}   # no time signatures were read; add them as e.g.  b23: 3/4"]
    lines = ["time:   # time signatures read from the parts (position: signature); check against the score"]
    body = []
    for i, t in enumerate(times):
        key = "start" if i == 0 and t["bar"] <= 2 else position_label(t["bar"], marks)
        note = f"# bar {t['bar']} · {t['parts']} part{'s' if t['parts'] != 1 else ''}"
        if t.get("agree", t["parts"]) < 0.6 * t["parts"]:
            note += f" · only {t['agree']} read it as {t['num']}/{t['den']}: check"
        body.append((f"  {key}: {t['num']}/{t['den']}", note))
    if times[0]["bar"] > 2:
        lines.append("  # start: ?   (no time signature read at bar 1)")
    w = max(len(a) for a, _ in body) + 2
    return lines + [a.ljust(w) + b for a, b in body]


def splice_time(text, block):
    """Replace (or add) the top-level `time:` section of a tempo map's text, leaving the rest as written."""
    lines = text.rstrip("\n").split("\n")
    out, i = [], 0
    while i < len(lines):
        if re.match(r"^time\s*:", lines[i]):
            i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                i += 1
            continue
        out.append(lines[i])
        i += 1
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out + [""] + block) + "\n"


# --------------------------------------------------------------------------- output

NOTE = {"crotchet": "♩", "dotted-crotchet": "♩.", "minim": "𝅗𝅥", "dotted-minim": "𝅗𝅥.", "quaver": "♪", "dotted-quaver": "♪."}


def render_yaml(piece, nparts, marks_table, tempos, directions):
    lines = [
        f"# Draft tempo map for {piece}, read from {nparts} part{'s' if nparts != 1 else ''} by local OCR",
        "# (excerpts.py draft-tempo). Check it against the score before relying on it:",
        "# each line says what was read, where, and in how many parts; 'unit?' means the",
        "# parts disagreed on the beat unit. Add, fix or delete entries freely.",
        f"piece: {piece}",
    ]
    need = max(1, min(3, round(0.15 * nparts)))
    if nparts >= 6 and tempos:
        # a marking every part shares is read in many of them; a stray reading in three
        # parts is usually one drifting part plus misreads
        typical = float(np.median(sorted(t["parts"] for t in tempos)[-max(1, len(tempos) // 2):]))
        need = max(need, int(round(0.3 * typical)))
    solid, weak = [], []
    for t in tempos:
        if t["parts"] < need:
            weak.append(t)
        elif solid and solid[-1]["tempo"] == t["tempo"] and t["bar"] - solid[-1]["bar"] <= 12 and \
                (not t["words"] or not solid[-1]["words"] or _norm(t["words"]) == _norm(solid[-1]["words"])):
            # the same marking read at two nearby bars: keep the first, pool the votes
            prev = solid[-1]
            prev["parts"] += t["parts"]
            prev["words"] = prev["words"] or t["words"]
            for u, wgt in t["units"].items():
                prev["units"][u] = prev["units"].get(u, 0) + wgt
            prev["unit"] = max(prev["units"], key=prev["units"].get)
            prev["unit_share"] = prev["units"][prev["unit"]] / sum(prev["units"].values())
        else:
            solid.append(t)
    if not solid:
        lines.append(f"# no metronome mark was read in {need} or more parts")
    else:
        lines.append(f"unit: {solid[0]['unit']}")
        running = solid[0]["unit"]
        body = []
        for i, t in enumerate(solid):
            key = "start" if (i == 0 and t["bar"] <= 2) else position_label(t["bar"], marks_table)
            tv = fmt_num(t["tempo"])
            if t["unit"] != running and key != "start":
                val = f"{{tempo: {tv}, unit: {t['unit']}}}"
                running = t["unit"]
            else:
                val = tv
            doubt = []
            if t["unit_share"] < 0.7:
                alts = ", ".join(f"{u} {w}" for u, w in sorted(t["units"].items(), key=lambda kv: -kv[1]))
                doubt.append(f"unit? ({alts})")
            note = f"{t['words'] + ' ' if t['words'] else ''}{NOTE.get(t['unit'], '')} = {tv}"
            cm = f"# {note} · bar {t['bar']} · {t['parts']} part{'s' if t['parts'] != 1 else ''}" + (f" · {'; '.join(doubt)}" if doubt else "")
            body.append((f"{key}: {val}", cm))
        if solid[0]["bar"] > 2:
            lines.append("# start: ?   (no marking read at bar 1)")
        w = max(len(a) for a, _ in body) + 2
        lines += [a.ljust(w) + b for a, b in body]
    if weak:
        lines.append("")
        lines.append(f"# Read in fewer than {need} parts (often a misplaced or misread copy of a mark above):")
        for t in weak:
            lines.append(f"#   {position_label(t['bar'], marks_table)}: {fmt_num(t['tempo'])}   "
                         f"# {t['words'] + ' ' if t['words'] else ''}{NOTE.get(t['unit'], '')} · bar {t['bar']}")
    dirs = [d for d in directions if d["parts"] >= need]
    if dirs:
        lines.append("")
        lines.append("# Directions with no metronome number (decide whether to practise these at a tempo):")
        for d in dirs:
            lines.append(f"#   {position_label(d['bar'], marks_table):<8} {d['words']}   (bar {d['bar']}, {d['parts']} parts)")
    if marks_table:
        lines.append("")
        lines.append("# rehearsal letter → bar, voted across parts")
        items = ", ".join(f"{L}: {v['bar']}" for L, v in sorted(marks_table.items(), key=lambda kv: kv[1]["bar"]))
        lines.append(f"marks: {{{items}}}")
    return "\n".join(lines) + "\n"


def fmt_num(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def debug_png(cdir, page, pinfo, path):
    """Annotated page: barlines, multi-rests, bar numbers, letters, tempo marks."""
    img = Image.open(cdir / page["image"]).convert("RGB")
    d = ImageDraw.Draw(img)
    p = pinfo["pitch"]
    for sy, s in zip(page["systems"], pinfo["systems"]):
        st = sy["staves"][0]
        top, bot = st["top"], sy["staves"][-1]["bottom"]
        for i, x in enumerate(s["barlines"]):
            d.line([x, top - 6, x, bot + 6], fill=(0, 170, 0), width=3)
        for i, n in s["multirests"].items():
            edges = [st["x0"]] + s["barlines"] + [st["x1"]]
            d.text(((edges[i] + edges[i + 1]) / 2, bot + 4), f"×{n or '?'}", fill=(230, 120, 0))
        lab = f"b{s.get('start', '?')}" + ("" if s.get("agree", True) else "!") + f" ({s['count'] if 'count' in s else '?'} bars)"
        d.text((st["x0"], bot + 6), lab, fill=(0, 60, 220))
    for (txt, x0, y0, x1, y1, k) in pinfo["boxes"]:
        d.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=(150, 0, 200), width=3)
        d.text((x1 + 6, y0), txt, fill=(150, 0, 200))
    for m in pinfo["marks"]:
        x0, y0, x1, y1 = m["box"]
        d.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(220, 0, 0), width=2)
        t = (f"{m['words']} {NOTE.get(m['unit'], '?')}={m['tempo']}" if m.get("tempo") else m["words"]) + f" @b{m.get('bar', '?')}"
        d.text((x0, y1 + 3), t, fill=(220, 0, 0))
    img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    img.save(path)


def draft(parts_meta, piece, threads=None, debug=True, progress=print):
    """parts_meta: [(name, cache_dir Path, cache meta)] -> (yaml text, report dict)."""
    threads = threads or max(2, (os.cpu_count() or 4) - 1)
    jobs = [(name, cdir, page) for name, cdir, meta in parts_meta for page in meta["pages"]]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(analyse_page, cdir, page): (name, cdir, page) for name, cdir, page in jobs}
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            name, cdir, page = futs[f]
            results[(name, page["index"])] = f.result()
            if n % 10 == 0 or n == len(jobs):
                progress(f"  read {n}/{len(jobs)} pages")
    parts = {}
    for name, cdir, meta in parts_meta:
        pinfos = [results[(name, p["index"])] for p in meta["pages"]]
        parts[name] = part_events(pinfos)
        if debug:
            (cdir / "ocr").mkdir(exist_ok=True)
            for page, pinfo in zip(meta["pages"], pinfos):
                debug_png(cdir, page, pinfo, cdir / "ocr" / ("tempo_" + page["image"]))
    marks_table, tempos, directions = vote(parts)
    text = render_yaml(piece, len(parts_meta), marks_table, tempos, directions)
    try:  # time signatures, from the same parts
        layouts = {name: bar_layout(cdir, meta) for name, cdir, meta in parts_meta}
        text = splice_time(text, time_yaml(vote_times(layouts, {L: v["bar"] for L, v in marks_table.items()}), marks_table))
    except Exception as e:
        progress(f"warning: couldn't read time signatures: {e}")
    return text, {"parts": parts, "marks": marks_table, "tempos": tempos, "directions": directions}
