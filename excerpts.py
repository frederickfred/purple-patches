#!/usr/bin/env python3
"""Excerpt book builder for scanned band parts.

    excerpts.py prep  part.pdf [...]                 render, deskew, clean, find systems
    excerpts.py pick  part.pdf [--tempo map.yaml]    browser picker -> part.excerpts.json
    excerpts.py build parts/*.pdf --tempo piece.tempo.yaml -o book.pdf
    excerpts.py draft-tempo parts/*.pdf              draft piece.tempo.yaml from the parts (local OCR)
    excerpts.py app [folder]                         the whole workflow in one window
    excerpts.py install-app                          put Excerpts.app in ~/Applications

Source PDFs are only ever opened read-only. Page images and detection results
are cached in .excerpts_cache/<pdf stem>/ next to each PDF; picks are stored in
<pdf stem>.excerpts.json next to it.
"""
import argparse
import hashlib
import http.server
import io
import json
import math
import os
import re
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

CACHE_VERSION = 14
MM = 72 / 25.4
A4 = (210 * MM, 297 * MM)
# where the pages and fonts are: next to this file, or inside the built app bundle
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))

METRONOME = [40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 63, 66, 69, 72, 76, 80, 84, 88,
             92, 96, 100, 104, 108, 112, 116, 120, 126, 132, 138, 144, 152, 160, 168,
             176, 184, 192, 200, 208]


_LOG = threading.local()  # the app sets .sink to capture a background job's messages


def _emit(line):
    sink = getattr(_LOG, "sink", None)
    if sink is not None:
        sink(line)
    print(line, file=sys.stderr)


def warn(msg):
    _emit(f"warning: {msg}")


def info(msg):
    _emit(msg)


# --------------------------------------------------------------------------- paths

def cache_dir(pdf):
    return pdf.parent / ".excerpts_cache" / pdf.stem


def sidecar_path(pdf):
    return pdf.with_name(pdf.stem + ".excerpts.json")


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- prep: image

def native_dpi(page):
    """dpi of the scan image filling the page, or None if there isn't one."""
    infos = page.get_image_info()
    if not infos:
        return None
    big = max(infos, key=lambda i: i["width"] * i["height"])
    x0, y0, x1, y1 = big["bbox"]
    bw, bh = abs(x1 - x0), abs(y1 - y0)
    if bw * bh < 0.5 * page.rect.width * page.rect.height:
        return None
    iw, ih = big["width"], big["height"]
    if (iw > ih) != (bw > bh):  # image stored rotated
        iw, ih = ih, iw
    dpi = (iw / (bw / 72) + ih / (bh / 72)) / 2
    for common in (150, 200, 240, 300, 360, 400, 600):
        if abs(dpi - common) / common < 0.02:
            return common
    return round(dpi)


def render_gray(page, dpi):
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)
    return a[:, :pix.width].copy()


def otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return int(np.argmax(sigma))


def estimate_skew(ink, max_deg=3.0):
    """Angle (degrees) maximising the variance of the horizontal projection.

    Shears ink pixel coordinates instead of rotating the image, which keeps
    the search cheap: coarse 0.1° steps over ±max_deg, then 0.01° steps.
    """
    ys, xs = np.nonzero(ink)
    if len(ys) < 2000:
        return 0.0
    stride = max(1, len(ys) // 600_000)
    ys = ys[::stride].astype(np.float64)
    xs = xs[::stride].astype(np.float64)
    xs -= xs.mean()

    def score(deg):
        t = math.tan(math.radians(deg))
        yy = np.round(ys - xs * t).astype(np.int64)
        h = np.bincount(yy - yy.min()).astype(np.float64)
        return float(np.dot(h, h))

    best = max(np.arange(-max_deg, max_deg + 1e-9, 0.1), key=score)
    best = max(np.arange(best - 0.1, best + 0.1 + 1e-9, 0.01), key=score)
    return round(float(best), 2)


def clean_page(gray, dpi):
    """Whiten the background, stretch contrast and drop specks, without thinning ink."""
    t = otsu(gray)
    bg0 = float(np.median(gray[gray >= t])) if (gray >= t).any() else 255.0
    # Lenient threshold: faint staff lines on real scans sit well above Otsu's cut
    # and would otherwise break into dashes (in detection and in the print).
    ink = gray < t + 0.7 * max(0.0, bg0 - t)
    labels, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
    if n:
        sizes = np.bincount(labels.ravel())
        min_area = max(3, round(8 * (dpi / 300) ** 2))
        small = sizes < min_area
        small[0] = False
        ink &= ~small[labels]
    keep = ndimage.binary_dilation(ink, iterations=1)  # keep anti-aliased edges
    bg = float(np.median(gray[~ink])) if (~ink).any() else 255.0
    fg = float(np.percentile(gray[ink], 10)) if ink.any() else 0.0
    if bg - fg < 10:
        fg, bg = 0.0, 255.0
    out = (gray.astype(np.float32) - fg) * (255.0 / (bg - fg))
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~keep] = 255
    return out, ink


# --------------------------------------------------------------------------- prep: staves

def staff_metrics(ink, step=6):
    """(line thickness, line pitch) from the commonest vertical black/white runs."""
    cols = ink[:, ::step].T
    padded = np.pad(cols, ((0, 0), (1, 1))).astype(np.int8)
    d = np.diff(padded, axis=1)
    rs, s = np.nonzero(d == 1)
    _, e = np.nonzero(d == -1)
    black = e - s
    same = rs[1:] == rs[:-1]
    white = (s[1:] - e[:-1])[same]
    bh = np.bincount(black[(black > 0) & (black < 40)], minlength=40)
    wh = np.bincount(white[(white >= 3) & (white < 150)], minlength=150)
    thick = int(np.argmax(bh)) if bh.any() else 3
    space = int(np.argmax(wh)) if wh.any() else 18
    return max(1, thick), float(thick + space)


def long_runs(ink, length):
    """Mask of pixels lying on horizontal ink runs at least `length` long (1px wobble allowed)."""
    m = ink.copy()
    m[1:] |= ink[:-1]
    m[:-1] |= ink[1:]
    h, w = m.shape
    if w <= length:
        return np.zeros_like(m)
    c = np.zeros((h, w + 1), np.int32)
    np.cumsum(m, axis=1, out=c[:, 1:])
    full = (c[:, length:] - c[:, :-length]) == length  # window [j, j+length) all ink
    f = np.zeros((h, w + 1), np.int32)
    np.cumsum(np.pad(full, ((0, 0), (0, length - 1))), axis=1, out=f[:, 1:])
    lo = np.clip(np.arange(w) - length + 1, 0, None)
    covered = (f[:, np.arange(w) + 1] - f[:, lo]) > 0
    return covered & ink


def find_peaks(proj, pitch, thick, floor):
    """Staff-line candidates: local peaks of a row projection, as (y centre, first row, last row).

    Peaks rather than a threshold, because dense beams fill the spaces between
    lines and a threshold merges all five into one blob."""
    h = len(proj)
    ps = ndimage.uniform_filter1d(proj, 3)
    r = max(2, int(pitch * 0.35))
    peak = (ps == ndimage.maximum_filter1d(ps, 2 * r + 1)) & (ps >= floor)
    lines = []
    last = -10 ** 9
    for y in np.nonzero(peak)[0]:
        if y - last <= r:  # flat-topped peak: keep the first row
            continue
        last = y
        y0, y1 = max(0, y - thick), min(h - 1, y + thick)
        rows = np.arange(y0, y1 + 1)
        wts = proj[rows]
        lines.append((float((rows * wts).sum() / max(wts.sum(), 1e-9)), int(y0), int(y1)))
    return lines


def chain_staves(lines, pitch):
    """Group line candidates into 5-line staves (lists of 5 y values).

    One interior line may be missing (broken in the scan); its position is interpolated."""
    out = []
    used = set()
    tol = 0.25 * pitch + 1.5
    i = 0
    while i < len(lines):
        if i in used:
            i += 1
            continue
        chain = [i]  # indices into lines; None = an interior line missing from the scan
        ys = [lines[i][0]]
        p = None
        while len(ys) < 5:
            want = p if p else pitch
            nxt = None
            for k in (1, 2):  # k=2 bridges one broken line, at most once and never at the edges
                if k == 2 and (None in chain or len(ys) > 3):
                    break
                cand = [j for j in range(i + 1, len(lines))
                        if j not in used and abs(lines[j][0] - ys[-1] - k * want) <= tol * k]
                if cand:
                    nxt = (k, min(cand, key=lambda j: abs(lines[j][0] - ys[-1] - k * want)))
                    break
            if not nxt:
                break
            k, j = nxt
            step = (lines[j][0] - ys[-1]) / k
            if k == 2:
                chain.append(None)
                ys.append(ys[-1] + step)
            p = p or step
            chain.append(j)
            ys.append(lines[j][0])
        if len(ys) == 5:
            real = [j for j in chain if j is not None]
            out.append(ys)
            used.update(real)
            i = real[-1] + 1
        else:
            i += 1
    return out


def find_staves(ink, pitch, thick):
    """Staves found in narrow vertical strips, then linked across the page.

    Scanned pages curl, so a staff can drift several pixels across the width;
    within a strip ~20 spaces wide its lines are straight enough to give sharp
    projection peaks. Each staff gets a straight-line fit: y = lines[k] + slope * (x - xc)."""
    h, w = ink.shape
    runs = long_runs(ink, max(12, int(pitch * 1.5)))
    sw = max(int(pitch * 20), 120)
    nstrips = max(1, round(w / sw))
    edges = np.linspace(0, w, nstrips + 1).astype(int)
    cands = []  # (strip centre x, ys)
    for a, b in zip(edges, edges[1:]):
        proj = runs[:, a:b].sum(axis=1).astype(np.float64)
        for ys in chain_staves(find_peaks(proj, pitch, thick, 0.4 * (b - a)), pitch):
            cands.append(((a + b) / 2, ys))
    # link: candidates whose middle lines agree to half a space are one staff. A strip
    # can also yield a staff shifted by a line (a ledger line or beam taken as the top
    # line); those form weaker rival clusters, so keep the best-supported staff first
    # and drop any rival that overlaps it.
    cands.sort(key=lambda c: c[1][2])
    groups = []
    for c in cands:
        if groups and c[1][2] - groups[-1][-1][1][2] <= 0.5 * pitch:
            groups[-1].append(c)
        else:
            groups.append([c])
    fits = []
    for g in groups:
        uniq = {}
        for c in g:
            uniq.setdefault(c[0], c)  # one candidate per strip
        uniq = list(uniq.values())
        if len(uniq) < 2:  # a single strip could be text or a beam group
            continue
        xs = np.array([c[0] for c in uniq])
        mids = np.array([c[1][2] for c in uniq])
        slope = float(np.polyfit(xs, mids, 1)[0]) if np.ptp(xs) > 0 else 0.0
        if abs(slope) > 0.02:  # > ~1.1°: not a staff
            continue
        xc = float(xs.mean())
        offs = np.median([[y - c[1][2] for y in c[1]] for c in uniq], axis=0)
        mid = float(np.mean(mids - slope * (xs - xc)))
        fits.append((len(uniq), mid, slope, xc, offs))
    fits.sort(key=lambda f: -f[0])
    kept = []
    for f in fits:
        if all(abs((f[1] + f[2] * (w / 2 - f[3])) - (k[1] + k[2] * (w / 2 - k[3]))) > 3 * pitch for k in kept):
            kept.append(f)
    staves = []
    for _, mid, slope, xc, offs in kept:
        ys = [mid + o for o in offs]
        x0, x1 = staff_extent(ink, runs, ys, slope, xc, pitch, thick)
        dy = [slope * (x0 - xc), slope * (x1 - xc)]
        staves.append({
            "lines": [round(v, 1) for v in ys], "slope": round(slope, 5), "xc": round(xc, 1),
            "top": int(math.floor(ys[0] + min(dy) - thick)), "bottom": int(math.ceil(ys[-1] + max(dy) + thick)),
            "x0": x0, "x1": x1,
            "pitch": round((ys[-1] - ys[0]) / 4, 2),
        })
    staves += single_line_staves(ink, runs, edges, staves, pitch, thick)
    staves.sort(key=lambda s: s["top"])
    return staves


def single_line_staves(ink, runs, edges, staves, pitch, thick):
    """1-line percussion staves: straight, unbroken lines found in at least half the strips,
    well clear of any 5-line staff."""
    h, w = ink.shape
    cands = []
    for a, b in zip(edges, edges[1:]):
        proj = runs[:, a:b].sum(axis=1).astype(np.float64)
        for y, _, _ in find_peaks(proj, pitch, thick, 0.4 * (b - a)):
            cands.append(((a + b) / 2, y))
    cands.sort(key=lambda c: c[1])
    groups = []
    for c in cands:
        if groups and c[1] - groups[-1][-1][1] <= max(3, 0.6 * pitch):
            groups[-1].append(c)
        else:
            groups.append([c])
    nstrips = len(edges) - 1
    half = (edges[1] - edges[0]) / 2
    band = max(1, round(0.12 * pitch))  # not `thick`: beams skew it on percussion pages
    fits = []
    for g in groups:
        uniq = {}
        for c in g:
            uniq.setdefault(c[0], c)
        if len(uniq) < max(3, nstrips / 2):
            continue
        xs = np.array([c[0] for c in uniq.values()])
        ys = np.array([c[1] for c in uniq.values()])
        slope = float(np.polyfit(xs, ys, 1)[0]) if np.ptp(xs) > 0 else 0.0
        if abs(slope) > 0.02:
            continue
        xc = float(xs.mean())
        yc = float(np.mean(ys - slope * (xs - xc)))
        # a staff line runs unbroken across every strip it was seen in; tuplet brackets,
        # voltas and rows of beams have gaps. Follow the measured curl strip by strip.
        order = np.argsort(xs)
        px, py = xs[order], ys[order]
        cols = np.arange(max(0, int(px[0] - half)), min(w, int(px[-1] + half)))
        rows = np.round(np.interp(cols, px, py)).astype(int)
        along = np.zeros(len(cols), bool)
        for o in range(-band, band + 1):
            along |= ink[np.clip(rows + o, 0, h - 1), cols]
        cover = float(along.mean())
        if cover < 0.6:
            continue
        fits.append((len(uniq), cover, yc, slope, xc))
    # best first, so a staff line beats the beams or brackets above it
    fits.sort(key=lambda f: (-f[0], -f[1]))
    out = []
    for _, _, y, slope, xc in fits:
        if any(st["top"] - 7 * pitch < y < st["bottom"] + 7 * pitch for st in staves + out):
            continue
        x0, x1 = staff_extent(ink, runs, [y], slope, xc, pitch, thick)
        dy = [slope * (x0 - xc), slope * (x1 - xc)]
        out.append({
            "lines": [round(y, 1)], "slope": round(slope, 5), "xc": round(xc, 1),
            "top": int(math.floor(y + min(dy) - thick)), "bottom": int(math.ceil(y + max(dy) + thick)),
            "x0": x0, "x1": x1, "pitch": None,
        })
    return out


def staff_extent(ink, runs, ys, slope, xc, pitch, thick):
    """Left/right ends of a staff: columns where at least 4 of the 5 lines have ink,
    gaps of up to 2 spaces bridged, taking the stretch that holds the staff's long runs."""
    h, w = ink.shape
    cols = np.arange(w)
    shift = slope * (cols - xc)
    cnt = np.zeros(w, np.int32)
    core = np.zeros(w, np.int32)
    tol = thick + 1
    for y in ys:
        rows = np.round(y + shift).astype(int)
        hit = np.zeros(w, bool)
        hcore = np.zeros(w, bool)
        for o in range(-tol, tol + 1):
            rr = np.clip(rows + o, 0, h - 1)
            hit |= ink[rr, cols]
            if abs(o) <= thick:
                hcore |= runs[rr, cols]
        cnt += hit
        core += hcore
    on = cnt >= max(1, len(ys) - 1)
    gap = max(3, int(2 * pitch))
    on = ndimage.binary_dilation(on, np.ones(gap, bool))
    on = ndimage.binary_erosion(on, np.ones(gap, bool), border_value=1)
    lab, n = ndimage.label(on)
    hot = np.nonzero(core >= min(3, len(ys)))[0]
    if not n or not len(hot):
        return (int(hot[0]), int(hot[-1])) if len(hot) else (0, w - 1)
    counts = np.bincount(lab[hot], minlength=n + 1)
    counts[0] = 0
    xs = np.nonzero(lab == int(np.argmax(counts)))[0]
    return int(xs[0]), int(xs[-1])


def connected(ink, a, b, pitch):
    """True if a vertical ink line joins staff a to staff b near their left edge."""
    y0, y1 = a["bottom"], b["top"]
    if y1 - y0 > 12 * pitch:
        return False
    # anywhere from the page margin to just inside the staff start: brackets and
    # system barlines live there, stems and slurs don't
    left = min(a["x0"], b["x0"])
    c0, c1 = 0, int(left + 2 * pitch)
    seg = ink[y0:y1 + 1, c0:c1 + 1]
    if seg.size == 0:
        return False
    # allow a column to wobble by one pixel
    s = seg.copy()
    s[:, 1:] |= seg[:, :-1]
    s[:, :-1] |= seg[:, 1:]
    return bool((s.mean(axis=0) > 0.95).any())


def cut_near(rowink, target, lo, hi):
    """Least-inked row in [lo, hi], ties broken towards target."""
    lo, hi = max(0, int(lo)), min(len(rowink) - 1, int(hi))
    if hi <= lo:
        return int(round(min(max(target, 0), len(rowink) - 1)))
    seg = rowink[lo:hi + 1]
    best = seg.min()
    cands = np.nonzero(seg <= best + max(1, 0.02 * best))[0] + lo
    return int(cands[np.argmin(np.abs(cands - target))])


def find_systems(ink, staves, pitch):
    systems = []
    for s in staves:
        if systems and connected(ink, systems[-1]["staves"][-1], s, pitch):
            systems[-1]["staves"].append(s)
        else:
            systems.append({"staves": [s]})
    for sy in systems:
        sy["top"] = sy["staves"][0]["top"]
        sy["bottom"] = sy["staves"][-1]["bottom"]
        sy["x0"] = min(s["x0"] for s in sy["staves"])
        sy["x1"] = max(s["x1"] for s in sy["staves"])
    if not systems:
        return systems, []
    h, w = ink.shape
    xa = min(s["x0"] for s in systems)
    xb = max(s["x1"] for s in systems)
    rowink = ndimage.uniform_filter1d(ink[:, xa:xb + 1].sum(axis=1).astype(np.float64), 3)
    gaps = [b["top"] - a["bottom"] for a, b in zip(systems, systems[1:])]
    g = float(np.median(gaps)) if gaps else 8 * pitch
    cuts = [cut_near(rowink, systems[0]["top"] - g / 2, systems[0]["top"] - 0.75 * g, systems[0]["top"] - 0.3 * g)]
    for a, b in zip(systems, systems[1:]):
        gap = b["top"] - a["bottom"]
        mid = (a["bottom"] + b["top"]) / 2
        cuts.append(cut_near(rowink, mid, mid - 0.3 * gap, mid + 0.3 * gap))
    last = systems[-1]["bottom"]
    cuts.append(cut_near(rowink, last + g / 2, last + 0.3 * g, last + 0.75 * g))
    for k, sy in enumerate(systems):
        sy["band"] = [cuts[k], cuts[k + 1]]
    return systems, cuts


# --------------------------------------------------------------------------- prep: driver

def debug_png(clean, page_info, path):
    img = Image.fromarray(clean).convert("RGB")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w = img.size[0]
    tints = [(255, 210, 0, 45), (0, 140, 255, 40)]
    fnt = _pil_font(int(28 * page_info["dpi"] / 300))
    for k, sy in enumerate(page_info["systems"]):
        a, b = sy["band"]
        d.rectangle([0, a, w, b], fill=tints[k % 2])
        for st in sy["staves"]:
            sl, xc = st.get("slope", 0.0), st.get("xc", 0.0)
            for y in st["lines"]:
                d.line([st["x0"], y + sl * (st["x0"] - xc), st["x1"], y + sl * (st["x1"] - xc)], fill=(230, 0, 0, 255), width=2)
            d.line([st["x0"], st["top"], st["x0"], st["bottom"]], fill=(230, 0, 0, 255), width=4)
            d.line([st["x1"], st["top"], st["x1"], st["bottom"]], fill=(230, 0, 0, 255), width=4)
        tag = f"S{k + 1}" + (f" ×{len(sy['staves'])}" if len(sy["staves"]) > 1 else "")
        d.text((8, sy["top"]), tag, fill=(200, 0, 0, 255), font=fnt)
    for y in page_info["cuts"]:
        for x in range(0, w, 40):
            d.line([x, y, x + 24, y], fill=(0, 70, 220, 255), width=3)
    hdr = (f"page {page_info['index']}  dpi {page_info['dpi']}  deskew {page_info['angle']:+.2f}°  "
           f"staff space {page_info['staff_pitch']:.1f}px  systems {len(page_info['systems'])}")
    d.rectangle([0, 0, w, 44 * page_info["dpi"] / 300], fill=(255, 255, 255, 220))
    d.text((8, 4), hdr, fill=(0, 0, 0, 255), font=fnt)
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    img = img.resize((img.size[0] // 2, img.size[1] // 2), Image.LANCZOS)
    img.save(path)


def _pil_font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def prep(pdf, force=False, dpi=None, debug=True):
    pdf = Path(pdf).resolve()
    cdir = cache_dir(pdf)
    meta_path = cdir / "cache.json"
    digest = sha1_file(pdf)
    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("version") == CACHE_VERSION and meta.get("sha1") == digest and (dpi is None or meta.get("dpi_request") == dpi):
            return meta
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "debug").mkdir(exist_ok=True)
    doc = pymupdf.open(pdf)  # read-only; never saved
    pages = []
    for i, page in enumerate(doc):
        nd = native_dpi(page)
        pdpi = dpi or (nd if nd and 150 <= nd <= 600 else 300)
        gray = render_gray(page, pdpi)
        ink0 = gray < otsu(gray)
        angle = estimate_skew(ink0)
        if abs(angle) >= 0.02:
            gray = np.asarray(Image.fromarray(gray).rotate(angle, resample=Image.BICUBIC, fillcolor=255))
        clean, ink = clean_page(gray, pdpi)
        thick, pitch = staff_metrics(ink)
        if not 1.0 <= pitch / pdpi * 25.4 <= 2.2:  # no 5-line staves to measure (e.g. 1-line percussion)
            pitch = 1.4 / 25.4 * pdpi
        staves = find_staves(ink, pitch, thick)
        five = [s["pitch"] for s in staves if s["pitch"]]
        if five:
            pitch = float(np.median(five))
        systems, cuts = find_systems(ink, staves, pitch)
        name = f"p{i + 1:03d}.png"
        Image.fromarray(clean).save(cdir / name, dpi=(pdpi, pdpi))
        pinfo = {
            "index": i + 1, "image": name, "dpi": pdpi, "native_dpi": nd,
            "angle": angle, "size_px": [int(clean.shape[1]), int(clean.shape[0])],
            "size_pt": [round(page.rect.width, 2), round(page.rect.height, 2)],
            "line_thickness": thick, "staff_pitch": round(pitch, 2),
            "systems": systems, "cuts": cuts,
        }
        pages.append(pinfo)
        if debug:
            debug_png(clean, pinfo, cdir / "debug" / name)
        nst = sum(len(s["staves"]) for s in systems)
        info(f"  {pdf.name} p{i + 1}: {pdpi} dpi, deskew {angle:+.2f}°, "
             f"space {pitch:.1f}px ({pitch / pdpi * 25.4:.2f} mm), {nst} staves in {len(systems)} systems")
    doc.close()
    meta = {"version": CACHE_VERSION, "source": pdf.name, "sha1": digest, "dpi_request": dpi, "pages": pages}
    write_atomic(meta_path, json.dumps(meta, indent=1))
    return meta


def ensure_prepped(pdf):
    pdf = Path(pdf).resolve()
    meta_path = cache_dir(pdf) / "cache.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("version") == CACHE_VERSION and meta.get("sha1") == sha1_file(pdf):
            return meta
    info(f"prepping {pdf.name} …")
    return prep(pdf)


# --------------------------------------------------------------------------- tempo

UNITS = {
    "crotchet": ("crotchet", False), "quarter": ("crotchet", False),
    "dotted-crotchet": ("crotchet", True), "dotted-quarter": ("crotchet", True),
    "minim": ("minim", False), "half": ("minim", False),
    "dotted-minim": ("minim", True), "dotted-half": ("minim", True),
    "quaver": ("quaver", False), "eighth": ("quaver", False),
    "dotted-quaver": ("quaver", True), "dotted-eighth": ("quaver", True),
}
RESERVED = {"unit", "start", "marks", "piece", "title", "time"}


def parse_time(v):
    """(numerator, denominator) from "3/4" (or "C" = 4/4, "cut" = 2/2); None if not a time signature."""
    t = str(v).strip().lower()
    if t in ("c", "common"):
        return (4, 4)
    if t in ("cut", "¢", "alla breve"):
        return (2, 2)
    m = re.fullmatch(r"(\d{1,2})\s*/\s*(\d{1,2})", t)
    if m and int(m[2]) in (1, 2, 4, 8, 16, 32):
        return (int(m[1]), int(m[2]))
    return None
POS_RE = re.compile(r"^(?:(?:b|bar|m)\s*\.?\s*(?P<bar>\d+)|(?P<letter>[A-Z]{1,2})(?:\s*(?P<sign>[+-])\s*(?P<off>\d+))?)$")


def norm_unit(u):
    if u is None:
        return None
    key = str(u).strip().lower().replace(" ", "-").replace("_", "-")
    if key not in UNITS:
        raise ValueError(f"unknown beat unit {u!r} (use one of: {', '.join(sorted(UNITS))})")
    base, dotted = UNITS[key]
    return ("dotted-" if dotted else "") + base


def parse_pos(text):
    """'C', 'C+4', 'C-2', 'b34', 34 -> ('letter', 'C', 4) / ('bar', 34); None if not a position."""
    if isinstance(text, bool):
        return None
    if isinstance(text, int):
        return ("bar", text)
    m = POS_RE.match(str(text).strip())
    if not m:
        return None
    if m["bar"]:
        return ("bar", int(m["bar"]))
    off = int(m["off"] or 0) * (-1 if m["sign"] == "-" else 1)
    return ("letter", m["letter"], off)


def start_label(label):
    """The start of a range label: 'C–D' -> 'C'; 'b34-b50' -> 'b34'; 'C-2' stays 'C-2'."""
    s = str(label).strip()
    for dash in ("–", "—"):
        if dash in s:
            return s.split(dash, 1)[0].strip()
    m = re.match(r"^(.+?)\s*-\s*(.+)$", s)
    if m and parse_pos(m[1].strip()):
        left, right = parse_pos(m[1].strip()), m[2].strip()
        # "b34-b50", "C-D", and "b.12-13" (a bar range with a bare end number)
        if parse_pos(right) or (left[0] == "bar" and right.isdigit()):
            return m[1].strip()
    return s


class TempoMap:
    def __init__(self, data, path=None):
        self.path = path
        self.piece = data.get("piece") or data.get("title")
        self.unit = norm_unit(data.get("unit", "crotchet"))
        self.start = data.get("start")
        self.marks = {str(k): int(v) for k, v in (data.get("marks") or {}).items()}
        self._warned = set()
        self.entries = []  # (pos, tempo, unit or None)
        self.times = []    # (pos, (num, den)) from the `time:` section
        self.time_start = None
        for k, v in (data.get("time") or {}).items():
            sig = parse_time(v)
            if sig is None:
                warn(f"{path or 'tempo map'}: time {k}: {v!r} isn't a time signature like 3/4")
            elif str(k) == "start":
                self.time_start = sig
            elif parse_pos(k):
                self.times.append((parse_pos(k), sig))
        for k, v in data.items():
            if isinstance(k, str) and k in RESERVED:
                continue
            pos = parse_pos(k)
            if pos is None:
                warn(f"{path or 'tempo map'}: ignoring entry {k!r} (not a position like C, C+4, b34)")
                continue
            if isinstance(v, dict):
                self.entries.append((pos, v.get("tempo"), norm_unit(v.get("unit"))))
            else:
                self.entries.append((pos, v, None))
        if isinstance(self.start, dict):
            self.unit = norm_unit(self.start.get("unit")) or self.unit
            self.start = self.start.get("tempo")

    @classmethod
    def load(cls, path):
        try:
            import yaml
        except ImportError:
            sys.exit("PyYAML is needed for tempo maps: pip install pyyaml")
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls(data, path=str(path))

    def key(self, pos):
        """Comparable key in a domain: ('bar', n) when marks allow, else ('letter', ...) / ('bar', n)."""
        if pos[0] == "bar":
            return ("bar", pos[1])
        _, letter, off = pos
        if self.marks:
            if letter not in self.marks:
                bar = self._between(letter)
                if bar is None:
                    return None
                return ("bar", bar + off)
            return ("bar", self.marks[letter] + off)
        return ("letter", (len(letter), letter, off))

    def _between(self, letter):
        """Estimated bar for a letter missing from `marks`: midway between its neighbours."""
        rank = lambda L: (len(L), L)
        before = [(rank(L), b) for L, b in self.marks.items() if rank(L) < rank(letter)]
        after = [(rank(L), b) for L, b in self.marks.items() if rank(L) > rank(letter)]
        if not before or not after:
            return None
        lo, hi = max(before)[1], min(after)[1]
        if letter not in self._warned:
            self._warned.add(letter)
            warn(f"{self.path or 'tempo map'}: letter {letter} isn't in marks; placing it between its "
                 f"neighbours (bar ~{(lo + hi) // 2}). Add it to marks to be exact")
        return (lo + hi) // 2

    def lookup(self, pos):
        """(tempo, unit) in force at pos, or None if pos can't be placed."""
        k = self.key(pos)
        if k is None:
            return None
        placed = []
        for epos, tempo, unit in self.entries:
            ek = self.key(epos)
            if ek is not None and ek[0] == k[0]:
                placed.append((ek[1], tempo, unit))
        if not placed and any(self.key(e[0]) for e in self.entries):
            warn(f"can't compare {k[0]} positions with this tempo map's entries without a `marks:` table")
        placed.sort(key=lambda e: e[0])
        tempo, unit = self.start, self.unit
        for ek, t, u in placed:
            if ek > k[1]:
                break
            tempo = t
            unit = u or unit
        return (tempo, unit) if tempo is not None else None


    def time_at(self, pos):
        """(num, den) in force at pos from the `time:` section, or None."""
        k = self.key(pos) if pos else None
        sig = self.time_start
        if k is None:
            return sig
        placed = sorted((self.key(p)[1], t) for p, t in self.times if self.key(p) and self.key(p)[0] == k[0])
        for ek, t in placed:
            if ek > k[1]:
                break
            sig = t
        return sig


def explicit_tempo(ex):
    t = ex.get("tempo")
    if t in (None, ""):
        return None
    unit = norm_unit(ex.get("unit"))
    if isinstance(t, dict):
        unit = norm_unit(t.get("unit")) or unit
        t = t.get("tempo")
    return float(t), unit


def resolve_tempos(excerpts, tmap, positions=None):
    """[(tempo, unit, source)] for each excerpt, in order. tempo is None if unknown.

    positions: the first bar of each excerpt as worked out from the page (or None), used
    when its label doesn't say where it is."""
    out = []
    prev = None
    # a bar from the page can only be placed if the map speaks in bars (or can convert letters)
    bars_ok = bool(tmap and (tmap.marks or any(e[0][0] == "bar" for e in tmap.entries)))
    for i, ex in enumerate(excerpts):
        pos = parse_pos(start_label(ex.get("label", "")))
        if pos is None and bars_ok and positions and positions[i] is not None:
            pos = ("bar", int(positions[i]))
        hit = tmap.lookup(pos) if (tmap and pos) else None
        exp = explicit_tempo(ex)
        res, src = None, None
        if exp:
            # an explicit tempo without a unit takes the unit in force at that point
            unit = exp[1] or (hit[1] if hit else None) or (prev[1] if prev else None) or (tmap.unit if tmap else None)
            res, src = (exp[0], unit), "explicit"
        elif hit:
            res, src = hit, "map"
        if res is None and prev:
            res, src = prev, "inherited"
        if res is None and tmap and tmap.start is not None:
            res, src = (tmap.start, tmap.unit), "map start"
        if res is None:
            out.append((None, None, None))
            continue
        prev = (float(res[0]), res[1] or "crotchet")
        out.append((prev[0], prev[1], src))
    return out


CURVES = {
    "metronome": "Every metronome mark",
    "even": "Even BPM steps",
    "percent": "Even % steps",
    "gentle-start": "Small steps at the slow end",
    "gentle-finish": "Small steps near full tempo",
}


def ladder_steps(target, start_pct=0.6, steps=None, curve="metronome", snap=True):
    """Tempos for the ladder, slowest first, ending at the target.

    curve "metronome" uses every standard marking from start_pct of the target up (steps is
    ignored). The others place `steps` tempos (both ends included) along a curve:
    even BPM jumps, even percentage jumps, or bunched at the slow or the fast end. With
    snap, each tempo but the target is rounded to the nearest metronome marking."""
    lo = target * start_pct
    if curve == "metronome" or not steps:
        return [s for s in METRONOME if s >= lo - 1e-9 and s < target - 1e-9] + [target]
    n = max(2, int(steps))
    out = []
    for i in range(n):
        t = i / (n - 1)
        if curve == "percent":
            v = lo * (target / lo) ** t
        else:
            f = {"gentle-start": t * t, "gentle-finish": 1 - (1 - t) ** 2}.get(curve, t)
            v = lo + (target - lo) * f
        if i == n - 1:
            v = target
        elif snap and METRONOME[0] <= v <= METRONOME[-1]:
            v = min(METRONOME, key=lambda m: abs(m - v))
        else:
            v = round(v)
        if i < n - 1 and v >= target:  # an in-between step must stay below the target
            lower = [m for m in METRONOME if m < target] if snap else [target - 1]
            v = lower[-1] if lower else v
        if out and v <= out[-1] and i < n - 1:
            # rounding made it equal its neighbour: take the next marking up instead
            higher = [m for m in METRONOME if m > out[-1]] if snap else [out[-1] + 1]
            v = higher[0] if higher and higher[0] < target else None
        if v is not None and (not out or v > out[-1]):
            out.append(v)
    if out[-1] != target:
        out[-1] = target
    return out


def ladder_cells(target, unit, start_pct=0.6, steps=None, curve="metronome", snap=True, below=0):
    """[(tempo, unit)] for the ladder. Steps slower than `below` are given in the next smaller
    note instead (𝅗𝅥 = 36 → ♩ = 72), as often as needed; full tempo stays as marked."""
    unit = unit or "crotchet"
    lo = target * start_pct
    if (curve == "metronome" or not steps) and below and lo < below and unit in SUBDIVIDE:
        # every marking, but the slow end in the smaller note (markings stop at 40)
        su, k = SUBDIVIDE[unit]
        slow = [(m, su) for m in METRONOME if lo * k - 1e-9 <= m < min(below, target) * k]
        fast = [(m, unit) for m in METRONOME if max(below, lo) - 1e-9 <= m < target - 1e-9]
        return slow + fast + [(target, unit)]
    vals = ladder_steps(target, start_pct, steps, curve, snap)
    out = []
    for i, v in enumerate(vals):
        u = unit or "crotchet"
        while below and i < len(vals) - 1 and v < below and u in SUBDIVIDE:
            u, k = SUBDIVIDE[u]
            v = v * k
        out.append((v, u))
    return out


BEATS = {"minim": 2, "dotted-minim": 3, "crotchet": 1, "dotted-crotchet": 1.5,
         "quaver": 0.5, "dotted-quaver": 0.75, "semiquaver": 0.25}


def in_unit(v, u, unit):
    """A tempo of v per u, expressed per `unit` (♩ = 72 is 𝅗𝅥 = 36)."""
    return v * BEATS[u] / BEATS[unit]


def fmt_tempo(t):
    return str(int(t)) if float(t).is_integer() else f"{t:g}"


# --------------------------------------------------------------------------- build: fonts

def _first(*paths):
    for p in paths:
        if p and Path(p).exists():
            return str(p)
    return None


class Fonts:
    """Fonts registered once per output page via insert_font (MuPDF dedupes the file)."""

    def __init__(self):
        sup = "/System/Library/Fonts/Supplemental/"
        self.files = {
            "reg": _first(sup + "Arial.ttf", "/Library/Fonts/Arial.ttf"),
            "bold": _first(sup + "Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"),
            "ital": _first(sup + "Arial Italic.ttf", "/Library/Fonts/Arial Italic.ttf"),
            "music": _first(HERE / "fonts" / "BravuraText.otf", "/Library/Fonts/BravuraText.otf",
                            Path.home() / "Library/Fonts/BravuraText.otf"),
            "sym": _first("/System/Library/Fonts/Apple Symbols.ttf", sup + "Arial Unicode.ttf"),
        }
        builtin = {"reg": "helv", "bold": "hebo", "ital": "heit"}
        self.objs = {}
        for k, f in self.files.items():
            if f:
                self.objs[k] = pymupdf.Font(fontfile=f)
            elif k in builtin:
                self.objs[k] = pymupdf.Font(builtin[k])
        if "music" not in self.objs:
            warn("Bravura Text not found; tempo ladder uses text note symbols")

    def name(self, k):
        return {"reg": "XR", "bold": "XB", "ital": "XI", "music": "XM", "sym": "XS"}[k]

    def register(self, page):
        for k, f in self.files.items():
            if f:
                page.insert_font(fontname=self.name(k), fontfile=f)

    def runs(self, k, text):
        """Split text into (font key, chunk) runs, sending characters the font lacks
        (♭ ♯ ♮ in part names, say) to the symbol font."""
        out = []
        for ch in text:
            fk = k
            if k != "music" and "sym" in self.objs and not self.objs[k].has_glyph(ord(ch)) \
                    and self.objs["sym"].has_glyph(ord(ch)):
                fk = "sym"
            if out and out[-1][0] == fk:
                out[-1][1] += ch
            else:
                out.append([fk, ch])
        return out

    def width(self, k, text, size):
        return sum(self.objs[fk].text_length(chunk, fontsize=size) for fk, chunk in self.runs(k, text))

    def text(self, page, xy, text, k="reg", size=9, color=(0, 0, 0)):
        x, y = xy
        for fk, chunk in self.runs(k, text):
            if self.files.get(fk):
                page.insert_text((x, y), chunk, fontname=self.name(fk), fontsize=size, color=color)
            else:
                page.insert_text((x, y), chunk, fontname={"reg": "helv", "bold": "hebo", "ital": "heit"}.get(fk, "helv"),
                                 fontsize=size, color=color)
            x += self.objs[fk].text_length(chunk, fontsize=size)

SMUFL = {"crotchet": "\uECA5", "minim": "\uECA3", "quaver": "\uECA7", "semiquaver": "\uECA9", "dot": "\uECB7"}
TEXT_NOTE = {"crotchet": "♩", "minim": "𝅗𝅥", "quaver": "♪", "semiquaver": "𝅘𝅥𝅯"}
# the next smaller beat and how many of them make one of the bigger beat
SUBDIVIDE = {"minim": ("crotchet", 2), "dotted-minim": ("crotchet", 3), "crotchet": ("quaver", 2),
             "dotted-crotchet": ("quaver", 3), "quaver": ("semiquaver", 2), "dotted-quaver": ("semiquaver", 3)}


def note_glyph(fonts, unit):
    """(font key, text, size scale) for a beat unit."""
    dotted = unit.startswith("dotted-")
    base = unit.replace("dotted-", "")
    if "music" in fonts.objs:
        return "music", SMUFL[base] + (" " + SMUFL["dot"] if dotted else ""), 1.0
    sym = "sym" if "sym" in fonts.objs else "reg"
    return sym, TEXT_NOTE[base] + ("." if dotted else ""), 1.15


# --------------------------------------------------------------------------- build: layout

class Style:
    margin_x = 12 * MM
    margin_top = 12 * MM
    margin_bottom = 14 * MM
    header_h = 16          # pt, header line incl. gap below
    clip_gap = 1.5 * MM
    ladder_gap = 2.0 * MM
    ladder_row = 15.0
    excerpt_gap = 7 * MM
    section_h = 26         # pt, a section heading ("Important") and the space under it
    notes_size = 9
    notes_line = 11.5      # pt per line of an excerpt's notes
    notes_gap = 3          # pt between the notes and the music
    box = 7.0
    box_gap = 2.2
    cell_pad = 4.0
    font_size = 8.5


def trim_white(arr, pad, offset=False):
    """Crop white borders (keeping `pad` px); with offset=True also return the left crop."""
    ink = arr < 200
    rows = np.nonzero(ink.any(axis=1))[0]
    cols = np.nonzero(ink.any(axis=0))[0]
    if not len(rows):
        return (arr, 0, 0) if offset else arr
    y0, y1 = max(0, rows[0] - pad), min(arr.shape[0], rows[-1] + 1 + pad)
    x0, x1 = max(0, cols[0] - pad), min(arr.shape[1], cols[-1] + 1 + pad)
    return (arr[y0:y1, x0:x1], x0, y0) if offset else arr[y0:y1, x0:x1]


class Ladder:
    def __init__(self, fonts, tempo, unit, boxes, start_pct, width, st=Style, steps=None, curve="metronome",
                 snap=True, below=0):
        self.fonts, self.unit, self.boxes, self.st = fonts, unit, boxes, st
        self.cells = ladder_cells(tempo, unit, start_pct, steps, curve, snap, below)
        self.steps = [v for v, _ in self.cells]
        self.target = tempo
        self.glyphs = {}
        for _, u in self.cells:
            gk, gtxt, gscale = note_glyph(fonts, u)
            self.glyphs[u] = (gk, gtxt, st.font_size * 1.6 * gscale)
        widest = max(fonts.width("bold", f" = {fmt_tempo(s)}", st.font_size) for s in self.steps)
        self.gw = max(fonts.width(g[0], g[1], g[2]) for g in self.glyphs.values())
        # a step given in a smaller note also shows the marked note in brackets: ♩ = 72 (𝅗𝅥 = 36)
        self.small = st.font_size * 0.8
        gk, gtxt, gscale = note_glyph(fonts, unit)
        self.mark_glyph = (gk, gtxt, self.small * 1.6 * gscale)
        self.brackets = {}
        for v, u in self.cells:
            if u != unit:
                self.brackets[(v, u)] = f" = {fmt_tempo(round(in_unit(v, u, unit), 1))})"
        bw = max((fonts.width("reg", " (", self.small) + fonts.width(*self.mark_glyph) +
                  fonts.width("reg", b, self.small) for b in self.brackets.values()), default=0)
        boxes_w = boxes * st.box + (boxes - 1) * st.box_gap
        self.text_w = self.gw + widest + bw
        min_cell = st.cell_pad * 3 + self.text_w + boxes_w
        self.cols = max(1, min(len(self.steps), int(width // min_cell)))
        self.rows = math.ceil(len(self.steps) / self.cols)
        self.width = width
        self.cell_w = width / self.cols
        self.height = self.rows * st.ladder_row

    def draw(self, page, x, y):
        st, f = self.st, self.fonts
        grey = (0.55, 0.55, 0.55)
        # target cell fill goes down first so text and grid draw over it
        r, c = divmod(len(self.steps) - 1, self.cols)
        fill = page.new_shape()
        fill.draw_rect(pymupdf.Rect(x + c * self.cell_w, y + r * st.ladder_row,
                                    x + (c + 1) * self.cell_w, y + (r + 1) * st.ladder_row))
        fill.finish(fill=(0.88, 0.88, 0.88), color=None, width=0)
        fill.commit()
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(x, y, x + self.width, y + self.height))
        for r in range(1, self.rows):
            shape.draw_line((x, y + r * st.ladder_row), (x + self.width, y + r * st.ladder_row))
        for c in range(1, self.cols):
            shape.draw_line((x + c * self.cell_w, y), (x + c * self.cell_w, y + self.height))
        shape.finish(color=grey, width=0.5)
        boxes_w = self.boxes * st.box + (self.boxes - 1) * st.box_gap
        for i, (t, u) in enumerate(self.cells):
            r, c = divmod(i, self.cols)
            cx, cy = x + c * self.cell_w, y + r * st.ladder_row
            is_target = i == len(self.steps) - 1
            base = cy + st.ladder_row / 2 + st.font_size * 0.36
            gk, gtxt, gsize = self.glyphs[u]
            f.text(page, (cx + st.cell_pad, base), gtxt, k=gk, size=gsize)
            label = f" = {fmt_tempo(t)}"
            tx = cx + st.cell_pad + self.gw
            f.text(page, (tx, base), label, k="bold" if is_target else "reg", size=st.font_size)
            if (t, u) in self.brackets:
                grey = (0.4, 0.4, 0.4)
                tx += f.width("bold" if is_target else "reg", label, st.font_size)
                f.text(page, (tx, base), " (", size=self.small, color=grey)
                tx += f.width("reg", " (", self.small)
                gk2, gt2, gs2 = self.mark_glyph
                f.text(page, (tx, base), gt2, k=gk2, size=gs2, color=grey)
                tx += f.width(gk2, gt2, gs2)
                f.text(page, (tx, base), self.brackets[(t, u)], size=self.small, color=grey)
            bx = cx + self.cell_w - st.cell_pad - boxes_w
            by = cy + (st.ladder_row - st.box) / 2
            for b in range(self.boxes):
                x0 = bx + b * (st.box + st.box_gap)
                shape.draw_rect(pymupdf.Rect(x0, by, x0 + st.box, by + st.box))
            shape.finish(color=(0, 0, 0), width=0.6)
        shape.commit()


class Block:
    """One excerpt laid out: header, clips, ladder. Measured before placing."""

    def __init__(self, part, ex, tempo, clips, fonts, args, printable_w):
        self.part, self.ex, self.tempo, self.fonts = part, ex, tempo, fonts
        st = Style
        scale = 1.0
        for c in clips:
            if c["w_pt"] > printable_w:
                scale = min(scale, printable_w / c["w_pt"])
        if scale < 1:
            warn(f"{part['part']} {display_label(ex)}: clip is {max(c['w_pt'] for c in clips) / MM:.1f} mm wide, "
                 f"wider than the {printable_w / MM:.1f} mm printable width; scaled to {scale:.1%}")
        self.scale = scale
        self.clips = [dict(c, w=c["w_pt"] * scale, h=c["h_pt"] * scale, dx=c.get("x_pt", 0.0) * scale) for c in clips]
        self.width = max(c["dx"] + c["w"] for c in self.clips)
        if self.width > printable_w:  # offsets pushed a line past the margin: pull them in
            over = self.width - printable_w
            for c in self.clips:
                c["dx"] = max(0.0, c["dx"] - over)
        self.printable_w = printable_w
        self._place()
        self.ladder = None
        if tempo[0] is not None:
            lw = max(self.width, min(printable_w, 105 * MM))
            steps, curve = getattr(args, "steps", None), getattr(args, "curve", "metronome")
            own = ex.get("steps")
            if own:  # this excerpt's own number of tempos overrides the book's
                steps = int(own)
                if curve == "metronome":  # that curve picks its own count; climb in even % steps instead
                    curve = "percent"
            self.ladder = Ladder(fonts, tempo[0], tempo[1], args.boxes, args.start_pct, lw,
                                 steps=steps, curve=curve,
                                 snap=getattr(args, "snap", True), below=getattr(args, "subdivide", 0) or 0)
        self.notes = self._wrap_notes(max(self.width, self.ladder.width if self.ladder else 0))
        self.notes_h = len(self.notes) * st.notes_line + (st.notes_gap if self.notes else 0)
        self.height = st.header_h + self.notes_h + self.music_h
        if self.ladder:
            self.height += st.ladder_gap + self.ladder.height

    def _wrap_notes(self, width):
        """The excerpt's notes as printed lines, wrapped to the excerpt's width."""
        text = str(self.ex.get("notes") or "").strip()
        lines = []
        for para in text.splitlines():
            words, line = para.split(), ""
            for w in words:
                trial = f"{line} {w}".strip()
                if line and self.fonts.width("ital", trial, Style.notes_size) > width:
                    lines.append(line)
                    line = w
                else:
                    line = trial
            lines.append(line)
        while lines and not lines[-1]:
            lines.pop()
        return lines

    def _place(self):
        """Position the clips. An excerpt whose lines are short enough to sit side by side
        goes on one line, with their staves lined up; otherwise one line under another,
        each where it sat across the page."""
        n, gap = len(self.clips), 5 * MM
        self.row = False
        if n > 1 and all(c.get("staff_pt") is not None for c in self.clips) and \
                sum(c["w"] for c in self.clips) + gap * (n - 1) <= self.printable_w:
            self.row = True
            base = max(c["staff_pt"] * self.scale for c in self.clips)
            x = 0.0
            for c in self.clips:
                c["dx"], c["dy"] = x, base - c["staff_pt"] * self.scale
                x += c["w"] + gap
        else:
            y = 0.0
            for c in self.clips:
                c["dy"] = y
                y += c["h"] + Style.clip_gap
        self.width = max(c["dx"] + c["w"] for c in self.clips)
        self.music_h = max(c["dy"] + c["h"] for c in self.clips)

    def fit(self, max_h):
        if self.height <= max_h:
            return
        fixed = Style.header_h + self.notes_h + (Style.ladder_gap + self.ladder.height if self.ladder else 0)
        gaps = 0 if self.row else Style.clip_gap * (len(self.clips) - 1)
        k = (max_h - fixed - gaps) / (self.music_h - gaps)
        warn(f"{self.part['part']} {display_label(self.ex)}: excerpt is taller than a page; scaled to {k * self.scale:.1%}")
        for c in self.clips:
            c["w"] *= k
            c["h"] *= k
            c["dx"] *= k
        self.scale *= k
        self._place()
        self.height = fixed + self.music_h

    def draw(self, page, x, y):
        f, st = self.fonts, Style
        label = display_label(self.ex)
        base = y + 11
        lw = f.width("bold", label, 11)
        r = pymupdf.Rect(x - 0.5, y, x + lw + 6, y + 14)
        sh = page.new_shape()
        sh.draw_rect(r)
        sh.finish(color=(0, 0, 0), width=0.9)
        sh.commit()
        f.text(page, (x + 2.75, base), label, k="bold", size=11)
        tx = r.x1 + 6
        piece = self.part.get("piece") or ""
        f.text(page, (tx, base), piece, k="bold", size=10)
        tx += f.width("bold", piece, 10)
        if not self.ex.get("label") and bars_text(self.ex):  # unlabelled: say where it is
            t = "  ·  " + bars_text(self.ex)
            f.text(page, (tx, base), t, k="reg", size=9.5)
            tx += f.width("reg", t, 9.5)
        if self.ex.get("title"):
            t = "  ·  " + str(self.ex["title"])
            f.text(page, (tx, base), t, k="ital", size=9.5)
        part = self.part.get("part") or ""
        right = x + max(self.width, self.ladder.width if self.ladder else 0)
        f.text(page, (right - f.width("reg", part, 9), base), part, k="reg", size=9, color=(0.35, 0.35, 0.35))
        ny = y + st.header_h + st.notes_size * 0.8
        for line in self.notes:  # the excerpt's notes, under its header
            f.text(page, (x, ny), line, k="ital", size=st.notes_size, color=(0.2, 0.2, 0.2))
            ny += st.notes_line
        top = y + st.header_h + self.notes_h
        for c in self.clips:
            cx, cy = x + c["dx"], top + c["dy"]
            page.insert_image(pymupdf.Rect(cx, cy, cx + c["w"], cy + c["h"]), stream=c["png"])
        if self.ladder:
            self.ladder.draw(page, x, top + self.music_h + st.ladder_gap)


def load_clips(pdf, meta, ex, add_time=True):
    pages = {p["index"]: p for p in meta["pages"]}
    out = []
    for n, c in enumerate(ex.get("clips", [])):
        p = pages.get(int(c["page"]))
        if not p:
            raise SystemExit(f"{pdf.name}: excerpt {ex.get('label')!r} clip {n + 1} refers to page {c['page']}, which doesn't exist")
        img = _page_image(pdf, p)
        x0, y0, x1, y1 = [int(round(v)) for v in c["rect_px"]]
        x0, x1 = sorted((max(0, x0), min(img.shape[1], x1)))
        y0, y1 = sorted((max(0, y0), min(img.shape[0], y1)))
        arr, dx, dy = trim_white(img[y0:y1, x0:x1], pad=round(1.0 / 25.4 * p["dpi"]), offset=True)
        top = _staff_top(p, (x0, y0, x1, y1))
        if n == 0 and add_time and ex.get("_time") and not ex.get("_time_shown") and top is not None:
            at_start = x0 <= _staff_left(p) + 2 * p["staff_pitch"]
            arr = add_time_signature(arr, ex["_time"], top - y0 - dy, p["staff_pitch"], at_start)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "PNG", compress_level=9)
        dpi = p["dpi"]
        out.append({"png": buf.getvalue(), "w_pt": arr.shape[1] / dpi * 72, "h_pt": arr.shape[0] / dpi * 72,
                    "page": p["index"], "dpi": dpi,
                    # where it sat across the page, measured from the staff start, in pt
                    "x_pt": (x0 + dx - _staff_left(p)) / dpi * 72,
                    # the top staff line, measured down from the clip's top, in pt (for lining clips up)
                    "staff_pt": (top - y0 - dy) / dpi * 72 if top is not None else None})
    if len(out) > 1:
        # keep each line where it sat on the page: a line that starts halfway across stays
        # halfway across, so the excerpt reads on from line to line as in the part
        lo = min(c["x_pt"] for c in out)
        for c in out:
            c["x_pt"] = max(0.0, c["x_pt"] - lo)
    else:
        out[0]["x_pt"] = 0.0
    return out


_TS_FONT = {}


def _ts_glyph(d, height):
    """Bravura's time-signature digit d, as an ink mask `height` px tall."""
    from PIL import ImageFont
    f = _first(HERE / "fonts" / "Bravura.otf", "/Library/Fonts/Bravura.otf", Path.home() / "Library/Fonts/Bravura.otf")
    key = (f, d)
    if key not in _TS_FONT:
        if f:
            font = ImageFont.truetype(f, 400)
            im = Image.new("L", (900, 900), 0)
            ImageDraw.Draw(im).text((450, 450), "".join(chr(0xE080 + int(c)) for c in d), font=font, fill=255, anchor="mm")
        else:  # no Bravura: a bold text face
            font = ImageFont.truetype(Fonts().files["bold"] or "Arial Bold.ttf", 400)
            im = Image.new("L", (900, 900), 0)
            ImageDraw.Draw(im).text((450, 450), d, font=font, fill=255, anchor="mm")
        a = np.asarray(im)
        ys, xs = np.nonzero(a > 127)
        _TS_FONT[key] = Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    g = _TS_FONT[key]
    w = max(1, round(g.width * height / g.height))
    return np.asarray(g.resize((w, max(1, int(height))), Image.LANCZOS)) / 255.0


def add_time_signature(arr, sig, top, pitch, at_line_start=None):
    """Put a time signature in front of a clip's first line: the two digits, each two spaces
    tall, level with the staff, then a small gap, then the line exactly as scanned. Nothing
    goes inside the staff, so the music is never cut into. (at_line_start is unused.)"""
    h, w = arr.shape
    num, den = (str(v) for v in sig)
    gt, gb = _ts_glyph(num, 2 * pitch * 0.96), _ts_glyph(den, 2 * pitch * 0.96)
    gw = max(gt.shape[1], gb.shape[1])
    gap = int(round(0.8 * pitch))
    out = np.full((h, gw + gap + w), 255, np.uint8)
    out[:, gw + gap:] = arr
    for g, cy in ((gt, top + pitch), (gb, top + 3 * pitch)):  # centred on the 2nd and 4th lines
        gy0 = int(round(cy - g.shape[0] / 2))
        gx0 = (gw - g.shape[1]) // 2
        ya, yb = max(0, gy0), min(h, gy0 + g.shape[0])
        if yb <= ya:
            continue
        out[ya:yb, gx0:gx0 + g.shape[1]] = np.minimum(
            out[ya:yb, gx0:gx0 + g.shape[1]], (255 * (1 - g[ya - gy0:yb - gy0])).astype(np.uint8))
    return out


def _staff_top(page, rect):
    """Top line of the first staff wholly inside a clip, in page px (None if there isn't one)."""
    x0, y0, x1, y1 = rect
    tops = [st["lines"][0] for sy in page["systems"] for st in sy["staves"]
            if st["top"] >= y0 and st["bottom"] <= y1]
    return min(tops) if tops else None


def _staff_left(page):
    """The page's staff start (the leftmost; one staff's own x0 can be mis-measured)."""
    return min((s["x0"] for s in page["systems"]), default=0)


_IMG_CACHE = {}


def _page_image(pdf, p):
    key = (str(pdf), p["index"])
    if key not in _IMG_CACHE:
        _IMG_CACHE.clear()  # keep memory bounded: one page at a time
        _IMG_CACHE[key] = np.asarray(Image.open(cache_dir(pdf) / p["image"]).convert("L"))
    return _IMG_CACHE[key]


def load_sidecar(pdf):
    sp = sidecar_path(pdf)
    if not sp.exists():
        return None
    return json.loads(sp.read_text())


def default_sidecar(pdf, tmap=None):
    piece, part = pdf.parent.name, pdf.stem.replace("_", " ")
    m = re.match(r"^(.+?)\s+-\s+(?:\d+\s+)?(.+)$", part)  # "Ben-Hur 1925 - 02 Solo Cornet B♭"
    if m:
        piece, part = m[1], m[2]
    return {"source": pdf.name, "piece": (tmap.piece if tmap and tmap.piece else piece),
            "part": part, "excerpts": []}


def find_tempo_map(sidecar, pdf, maps):
    if sidecar.get("tempo_map"):
        return TempoMap.load(pdf.parent / sidecar["tempo_map"])
    piece = (sidecar.get("piece") or "").strip().lower()
    named = [m for m in maps if m.piece and m.piece.strip().lower() == piece]
    if named:
        return named[0]
    if len(maps) == 1:
        return maps[0]
    for cand in sorted(pdf.parent.glob("*.tempo.yaml")):
        m = TempoMap.load(cand)
        if not m.piece or m.piece.strip().lower() == piece:
            return m
    return None


def excerpt_bars(pdf, meta, excerpts, tmap):
    """(first bar, last bar) for each excerpt, read from where its clips sit on the page,
    or None where that can't be worked out (no Tesseract, no systems found)."""
    if not any(ex.get("clips") for ex in excerpts):
        return [None] * len(excerpts)
    try:
        import tempo_ocr
        if not tempo_ocr.have_tesseract():
            warn(f"{pdf.name}: Tesseract not found, so bar numbers can't be read; unlabelled excerpts "
                 f"inherit the previous tempo (install it with: brew install tesseract)")
            return [None] * len(excerpts)
        layout = tempo_ocr.bar_layout(cache_dir(pdf), meta)
    except Exception as e:  # bar numbers are a convenience; never stop a build for them
        warn(f"{pdf.name}: couldn't work out bar numbers ({e})")
        return [None] * len(excerpts)
    marks = tmap.marks if tmap else {}
    out = []
    for ex in excerpts:
        out.append(tempo_ocr.clip_bars(layout, ex["clips"], marks) if ex.get("clips") else None)
    return out


def excerpt_times(pdf, meta, excerpts, tmap, bars):
    """For each excerpt: (time signature in force at its start, whether its first box already
    shows one). The signature comes from the excerpt's own setting ("3/4", or "none"), else
    the tempo map's `time:` section, else the last one read in this part before it."""
    try:
        import tempo_ocr
        layout = tempo_ocr.bar_layout(cache_dir(pdf), meta) if tempo_ocr.have_tesseract() else None
    except Exception:
        layout = None
    pages = {pg["index"]: pg for pg in layout["pages"]} if layout else {}
    seen = sorted((t["bar"], (t["num"], t["den"])) for pg in pages.values() for sy in pg["systems"]
                  for t in sy.get("time", []))
    has_map = bool(tmap and (tmap.time_start or tmap.times))
    out = []
    for ex, b in zip(excerpts, bars):
        own = str(ex.get("time") or "").strip()
        if own.lower() == "none":
            out.append((None, False))
            continue
        sig = parse_time(own) if own else None
        if sig is None:
            pos = parse_pos(start_label(ex.get("label", ""))) or (("bar", b[0]) if b else None)
            if has_map:
                sig = tmap.time_at(pos)
            elif b:
                before = [t for bar, t in seen if bar <= b[0]]
                sig = before[-1] if before else None
        out.append((sig, _shows_time(pages, ex.get("clips") or [])))
    return out


def _shows_time(pages, clips):
    """True if the excerpt's first box already has a time signature near its start."""
    if not clips or not pages:
        return False
    c = clips[0]
    pg = pages.get(int(c["page"]))
    if not pg:
        return False
    x0, y0, x1, y1 = c["rect_px"]
    pitch = pg["pitch"]
    for sy in pg["systems"]:
        if min(y1, sy["band"][1]) - max(y0, sy["band"][0]) <= 0:
            continue
        window = 12 * pitch if x0 <= sy["x0"] + 2 * pitch else 4 * pitch  # clef and key come first
        for t in sy.get("time", []):
            if x0 - 2 <= t["x0"] <= x0 + window and t["x1"] <= x1:
                return True
    return False


def display_label(ex):
    """The excerpt's label, or its number in the part when it has none."""
    return str(ex.get("label") or ex.get("_n") or "?")


def bars_text(ex):
    b = ex.get("_bars")
    if not b:
        return ""
    return f"bar {b[0]}" if b[0] == b[1] else f"bars {b[0]}–{b[1]}"


def gather_parts(pdfs, maps, quiet=False):
    parts = []
    for pdf in pdfs:
        pdf = Path(pdf).resolve()
        sc = load_sidecar(pdf)
        if not sc:
            warn(f"{pdf.name}: no {sidecar_path(pdf).name}; skipping (run `excerpts.py pick {pdf.name}`)")
            continue
        meta = ensure_prepped(pdf)
        tmap = find_tempo_map(sc, pdf, maps)
        exs = sc.get("excerpts", [])
        bars = excerpt_bars(pdf, meta, exs, tmap)
        for n, (ex, b) in enumerate(zip(exs, bars), 1):
            ex["_n"], ex["_bars"] = n, b
        for ex, (sig, shown) in zip(exs, excerpt_times(pdf, meta, exs, tmap, bars)):
            ex["_time"] = sig            # the signature in force where it starts
            ex["_time_shown"] = shown    # the box already shows one
        tempos = resolve_tempos(exs, tmap, [b[0] if b else None for b in bars])
        for ex, t in zip(exs, tempos):
            if t[0] is None:
                warn(f"{pdf.name} {display_label(ex)}: no tempo (none set, no map entry, nothing to inherit); no ladder")
        parts.append({"pdf": pdf, "meta": meta, "sidecar": sc, "tmap": tmap, "tempos": tempos,
                      "piece": sc.get("piece", ""), "part": sc.get("part", pdf.stem)})
    return parts


def split_names(sidecar):
    """What the two players of a split-stave part are called (default top / bottom)."""
    names = [str(n).strip() for n in (sidecar.get("split_names") or []) if str(n).strip()]
    return (names + ["top", "bottom"][len(names):])[:2]


def line_variants(part):
    """A part as its players see it. With no split excerpts that's the part itself; with
    some, it's a top version and a bottom version: split excerpts are cropped to the
    upper or lower staff at each box's split line, everything else is in both."""
    sc = part["sidecar"]
    exs = sc.get("excerpts", [])
    if not any(ex.get("split") for ex in exs):
        return [part]
    names = split_names(sc)
    out = []
    for k, line in enumerate(("top", "bottom")):
        new_exs = []
        for ex in exs:
            if not ex.get("split"):
                new_exs.append(ex)
                continue
            clips = []
            for c in ex.get("clips", []):
                r, y = list(c["rect_px"]), c.get("split_y")
                if y is not None and r[1] < y < r[3]:  # a box over one staff stays whole
                    if line == "top":
                        r[3] = y
                    else:
                        r[1] = y
                clips.append(dict(c, rect_px=r))
            new_exs.append(dict(ex, clips=clips))
        out.append(dict(part, sidecar=dict(sc, excerpts=new_exs), part=f"{part['part']} ({names[k]})",
                        line=line, line_name=names[k]))
    return out


def lines_of(parts):
    """Group part versions for a combined book: [(suffix, parts)], one book per line if any part is split."""
    variants = [v for p in parts for v in line_variants(p)]
    if all(v.get("line") is None for v in variants):
        return [("", variants)]
    names = next(split_names(p["sidecar"]) for p in parts if any(ex.get("split") for ex in p["sidecar"].get("excerpts", [])))
    return [(f" ({names[k]})", [v for v in variants if v.get("line") in (None, line)])
            for k, line in enumerate(("top", "bottom"))]


def build_book(parts, out, args):
    fonts = Fonts()
    W, H = A4
    st = Style
    printable_w = W - 2 * st.margin_x
    printable_h = H - st.margin_top - st.margin_bottom
    blocks = []
    for part in parts:
        for ex, t in zip(part["sidecar"].get("excerpts", []), part["tempos"]):
            if not ex.get("clips"):
                warn(f"{part['pdf'].name} {ex.get('label', '?')}: no clips; skipped")
                continue
            clips = load_clips(part["pdf"], part["meta"], ex, add_time=getattr(args, "time_signatures", True))
            b = Block(part, ex, t, clips, fonts, args, printable_w)
            b.fit(printable_h)
            blocks.append(b)
    if not blocks:
        raise SystemExit("nothing to build: no excerpts with clips")

    # Excerpts marked important come first, in their own section; everything else follows
    # from a fresh page. Each keeps score order (parts in the order given).
    important = [b for b in blocks if b.ex.get("important")]
    others = [b for b in blocks if not b.ex.get("important")]
    if important:
        sections = [("Important", important)] + ([("Other excerpts", others)] if others else [])
    else:
        sections = [(None, others)]
    blocks = important + others

    # pack top to bottom; an excerpt never splits across pages; each section starts a page
    pages = []  # each page: [(kind, item, y)] with kind "block" or "heading"
    for heading, group in sections:
        cur, y = [], 0.0
        if heading:
            cur.append(("heading", heading, st.margin_top))
            y = st.section_h
            group[0].fit(printable_h - st.section_h)  # the first excerpt shares a page with the heading
        first = True
        for b in group:
            need = b.height if first else st.excerpt_gap + b.height
            if not first and y + need > printable_h:
                pages.append(cur)
                cur, y = [], 0.0
                need = b.height
            cur.append(("block", b, st.margin_top + y + (need - b.height)))
            y += need
            first = False
        pages.append(cur)

    title = args.title or _book_title(parts)
    doc = pymupdf.open()
    cover_pages = 0
    if args.cover:
        cover_pages = _cover(doc, fonts, parts, blocks, pages, title)
    total = cover_pages + len(pages)
    for n, placed in enumerate(pages):
        page = doc.new_page(width=W, height=H)
        fonts.register(page)
        for kind, item, y in placed:
            if kind == "heading":
                fonts.text(page, (st.margin_x, y + 12), item, k="bold", size=14)
                sh = page.new_shape()
                sh.draw_line((st.margin_x, y + 17), (W - st.margin_x, y + 17))
                sh.finish(color=(0.6, 0.6, 0.6), width=0.6)
                sh.commit()
            else:
                item.draw(page, st.margin_x, y)
        foot = f"{title}  ·  {cover_pages + n + 1} / {total}"
        fonts.text(page, ((W - fonts.width("reg", foot, 8)) / 2, H - 7 * MM), foot, size=8, color=(0.45, 0.45, 0.45))
    doc.set_metadata({"title": title, "creator": "excerpts.py", "producer": "excerpts.py",
                      "creationDate": "", "modDate": ""})
    doc.subset_fonts()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = doc.tobytes(garbage=4, deflate=True, no_new_id=True)
    doc.close()
    write_atomic(out, data)
    info(f"wrote {out}: {len(blocks)} excerpts on {len(pages)} pages" + (" + cover" if cover_pages else ""))
    return out


def _book_title(parts):
    names = sorted({p["part"] for p in parts})
    return names[0] if len(names) == 1 else "Excerpts"


def _cover(doc, fonts, parts, blocks, pages, title):
    W, H = A4
    st = Style
    page_of = {}
    for n, placed in enumerate(pages):
        for kind, b, _ in placed:
            if kind == "block":
                page_of[id(b)] = n
    rows = []
    has_important = any(b.ex.get("important") for b in blocks)
    last_piece, last_section = None, None
    for b in blocks:
        section = ("Important" if b.ex.get("important") else "Other excerpts") if has_important else None
        if section != last_section:
            rows.append(("section", section))
            last_section, last_piece = section, None
        if b.part["piece"] != last_piece:
            rows.append(("piece", b.part["piece"]))
            last_piece = b.part["piece"]
        rows.append(("ex", b))
    per_page = int((H - st.margin_top - st.margin_bottom - 60) // 15)
    chunks = [rows[i:i + per_page] for i in range(0, len(rows), per_page)] or [[]]
    ncover = len(chunks)
    for ci, chunk in enumerate(chunks):
        page = doc.new_page(width=W, height=H)
        fonts.register(page)
        x, y = st.margin_x, st.margin_top + 24
        if ci == 0:
            fonts.text(page, (x, y), title, k="bold", size=20)
            fonts.text(page, (x, y + 20), "Excerpts", k="reg", size=12, color=(0.35, 0.35, 0.35))
            y += 50
        for kind, item in chunk:
            if kind == "section":
                y += 10
                fonts.text(page, (x, y), item, k="bold", size=13)
                y += 6
                continue
            if kind == "piece":
                y += 6
                fonts.text(page, (x, y), item or "—", k="bold", size=11)
                y += 15
                continue
            b = item
            fonts.text(page, (x + 8, y), display_label(b.ex), k="bold", size=9.5)
            if bars_text(b.ex) and not b.ex.get("label"):
                fonts.text(page, (x + 34, y), bars_text(b.ex), size=9.5, color=(0.35, 0.35, 0.35))
            if b.ex.get("title"):
                fonts.text(page, (x + 120, y), str(b.ex["title"]), k="ital", size=9.5)
            if b.tempo[0] is not None:
                gk, gtxt, gs = note_glyph(fonts, b.tempo[1])
                tx = W - st.margin_x - 120
                fonts.text(page, (tx, y), gtxt, k=gk, size=9.5 * 1.25 * gs)
                fonts.text(page, (tx + fonts.width(gk, gtxt, 9.5 * 1.25 * gs), y), f" = {fmt_tempo(b.tempo[0])}", size=9.5)
            pn = str(ncover + page_of[id(b)] + 1)
            fonts.text(page, (W - st.margin_x - fonts.width("reg", pn, 9.5), y), pn, size=9.5)
            y += 15
    return ncover


# --------------------------------------------------------------------------- pick

def sort_score_order(excerpts):
    def key(ex):
        if not ex.get("clips"):
            return (10 ** 9, 0)
        c = ex["clips"][0]
        return (int(c["page"]), float(c["rect_px"][1]))
    return sorted(excerpts, key=key)


def pick(pdf, tempo_path=None, port=0, open_browser=True):
    """Open the picker for one part (the app server, opened straight at that part)."""
    import urllib.parse
    import excerpts_app
    pdf = Path(pdf).resolve()
    if tempo_path:
        warn("--tempo is no longer needed: the picker uses the *.tempo.yaml beside the part")
    ensure_prepped(pdf)
    excerpts_app.serve(pdf.parent, port=port, open_path="/pick?pdf=" + urllib.parse.quote(str(pdf)),
                       open_browser=open_browser)


# --------------------------------------------------------------------------- draft-tempo

def draft_tempo(args):
    import tempo_ocr
    if not tempo_ocr.have_tesseract():
        raise SystemExit("draft-tempo needs Tesseract (local OCR): brew install tesseract")
    pdfs = [Path(f).resolve() for f in args.pdfs]
    first = pdfs[0]
    piece = args.piece or (load_sidecar(first) or default_sidecar(first))["piece"]
    parts_meta = []
    for pdf in pdfs:
        meta = ensure_prepped(pdf)
        name = (load_sidecar(pdf) or default_sidecar(pdf))["part"]
        parts_meta.append((name, cache_dir(pdf), meta))
    info(f"reading {sum(len(m['pages']) for _, _, m in parts_meta)} pages from {len(pdfs)} parts …")
    text, rep = tempo_ocr.draft(parts_meta, piece, progress=info)
    out = Path(args.out) if args.out else first.parent / f"{piece}.tempo.yaml"
    if out.exists() and not args.force:
        alt = out.with_name(out.name.replace(".tempo.yaml", ".tempo.draft.yaml"))
        warn(f"{out.name} exists; not overwriting it (use --force). Writing {alt.name} instead")
        out = alt
    write_atomic(out, text)
    TempoMap.load(out)  # it must load as a tempo map
    solid = sum(1 for line in text.splitlines() if re.match(r"^[A-Za-z0-9+]+:\s", line) and not line.startswith(("piece", "unit", "marks")))
    info(f"wrote {out}: {solid} tempo entries, {len(rep['marks'])} rehearsal letters placed")
    info(f"  check it against the score; annotated pages are in .excerpts_cache/<part>/ocr/tempo_p*.png")
    return out


def draft_time(args):
    """Read the time signatures from the parts and write them into the piece's tempo map's
    `time:` section, leaving everything else in the map as it is."""
    import tempo_ocr
    if not tempo_ocr.have_tesseract():
        raise SystemExit("reading time signatures needs Tesseract (local OCR): brew install tesseract")
    pdfs = [Path(f).resolve() for f in args.pdfs]
    first = pdfs[0]
    base = load_sidecar(first) or default_sidecar(first)
    piece = args.piece or base["piece"]
    tmap = TempoMap.load(args.out) if args.out and Path(args.out).exists() else find_tempo_map(base, first, [])
    out = Path(args.out) if args.out else (Path(tmap.path) if tmap and tmap.path else first.parent / f"{piece}.tempo.yaml")
    marks = tmap.marks if tmap else {}
    info(f"reading time signatures in {len(pdfs)} parts …")
    layouts = {}
    for pdf in pdfs:
        layouts[pdf.stem] = tempo_ocr.bar_layout(cache_dir(pdf), ensure_prepped(pdf))
    times = tempo_ocr.vote_times(layouts, marks)
    block = tempo_ocr.time_yaml(times, marks)
    text = out.read_text() if out.exists() else f"piece: {piece}\n"
    write_atomic(out, tempo_ocr.splice_time(text, block))
    TempoMap.load(out)  # it must still load
    info(f"wrote {len(times)} time signature{'s' if len(times) != 1 else ''} into {out.name}")
    return out


# --------------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(prog="excerpts.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prep", help="render, deskew, clean and detect systems (writes debug PNGs)")
    p.add_argument("pdfs", nargs="+")
    p.add_argument("--force", action="store_true", help="redo even if the cache is current")
    p.add_argument("--dpi", type=int, help="render dpi (default: scan's native dpi, else 300)")

    p = sub.add_parser("pick", help="open the browser picker for one part")
    p.add_argument("pdf")
    p.add_argument("--tempo", help="tempo map, to show resolved tempos while picking")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")

    p = sub.add_parser("app", help="the whole workflow in one browser window")
    p.add_argument("folder", nargs="?", help="folder of parts (default: the last one used)")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")

    p = sub.add_parser("install-app", help="put a double-clickable Excerpts.app in ~/Applications")
    p.add_argument("--dest", help="where to put Excerpts.app (default ~/Applications/Excerpts.app)")

    p = sub.add_parser("draft-time", help="read time signatures from the parts into the tempo map's time: section")
    p.add_argument("pdfs", nargs="+", help="every part of one piece")
    p.add_argument("-o", "--out", help="tempo map to update (default: the piece's *.tempo.yaml)")
    p.add_argument("--piece", help="piece name (default: from the sidecars or file names)")

    p = sub.add_parser("draft-tempo", help="draft a tempo map by reading the parts (local Tesseract OCR)")
    p.add_argument("pdfs", nargs="+", help="every part of one piece (more parts = better votes)")
    p.add_argument("-o", "--out", help="output YAML (default: <piece>.tempo.yaml beside the parts)")
    p.add_argument("--force", action="store_true", help="overwrite an existing tempo map")
    p.add_argument("--piece", help="piece name (default: from the sidecars or file names)")

    p = sub.add_parser("build", help="build an excerpt book")
    p.add_argument("pdfs", nargs="+")
    p.add_argument("--tempo", action="append", default=[], help="tempo map(s); matched to parts by `piece:`")
    p.add_argument("-o", "--out", required=True, help="output PDF (a folder with --per-part)")
    p.add_argument("--per-part", action="store_true", help="one book per input PDF")
    p.add_argument("--cover", action="store_true", help="add a cover page listing the excerpts")
    p.add_argument("--title", help="book title (default: the part name)")
    p.add_argument("--boxes", type=int, default=3, help="tick boxes per tempo step (default 3)")
    p.add_argument("--start-pct", type=float, default=60, help="ladder starts at this %% of target (default 60)")
    p.add_argument("--curve", choices=sorted(CURVES), default="metronome",
                   help="how the ladder climbs: every metronome mark (default), even, percent, gentle-start, gentle-finish")
    p.add_argument("--steps", type=int, help="number of tempos in the ladder, both ends included (not for --curve metronome)")
    p.add_argument("--no-snap", dest="snap", action="store_false", help="don't round tempos to metronome markings")
    p.add_argument("--no-time-signatures", dest="time_signatures", action="store_false",
                   help="don't add a time signature to excerpts that start without one")
    p.add_argument("--subdivide-below", dest="subdivide", type=int, default=40,
                   help="give ladder steps slower than this in the next smaller note, e.g. 𝅗𝅥=36 as ♩=72 (default 40; 0 = never)")

    args = ap.parse_args(argv)
    if args.cmd == "prep":
        for f in args.pdfs:
            pdf = Path(f).resolve()
            prep(pdf, force=args.force, dpi=args.dpi)
            info(f"  cache: {cache_dir(pdf)}  (debug PNGs in debug/)")
    elif args.cmd == "pick":
        pick(args.pdf, args.tempo, args.port, not args.no_browser)
    elif args.cmd == "app":
        import excerpts_app
        excerpts_app.serve(args.folder, port=args.port, open_browser=not args.no_browser)
    elif args.cmd == "install-app":
        import excerpts_app
        excerpts_app.install_app(args.dest)
    elif args.cmd == "draft-time":
        draft_time(args)
    elif args.cmd == "draft-tempo":
        draft_tempo(args)
    elif args.cmd == "build":
        if args.start_pct > 1:
            args.start_pct /= 100
        maps = [TempoMap.load(t) for t in args.tempo]
        if args.per_part:
            outdir = Path(args.out)
            for f in args.pdfs:
                parts = gather_parts([f], maps)
                for v in (line_variants(parts[0]) if parts else []):
                    suffix = f" ({v['line_name']})" if v.get("line") else ""
                    build_book([v], outdir / f"{Path(f).stem}{suffix}.excerpts.pdf", args)
        else:
            parts = gather_parts(args.pdfs, maps)
            if not parts:
                raise SystemExit("no parts with excerpts")
            out = Path(args.out)
            for suffix, group in lines_of(parts):  # split-stave parts make a top and a bottom book
                build_book(group, out.with_name(out.stem + suffix + out.suffix), args)


if __name__ == "__main__":
    main()
