#!/usr/bin/env python3
"""Make a synthetic 'scanned' band part for testing excerpts.py.

Draws staves with noteheads, stems, ledger lines, dynamics and rehearsal
letters, then skews, adds noise and specks, JPEG-compresses each page and
wraps it in an A4 PDF (one raster image per page, like a real scan).

    python tests/make_fake_scan.py out.pdf [--dpi 300] [--seed 1]
"""
import argparse
import io
import math
import random
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

A4_MM = (210.0, 297.0)
FONT_DIR = "/System/Library/Fonts/Supplemental/"


def font(name, size):
    try:
        return ImageFont.truetype(FONT_DIR + name, size)
    except OSError:
        return ImageFont.load_default()


def draw_staff(d, rnd, x0, x1, top, pitch, lw, letter=None, ledgers=True, dyn=True):
    for i in range(5):
        y = top + i * pitch
        d.rectangle([x0, y - lw // 2, x1, y - lw // 2 + lw - 1], fill=0)
    bottom = top + 4 * pitch
    # barlines
    bars = list(range(x0 + int(pitch * 18), x1 - int(pitch * 4), int(pitch * 21)))
    for bx in bars + [x1 - lw]:
        d.rectangle([bx, top, bx + lw, bottom], fill=0)
    d.rectangle([x0, top, x0 + lw, bottom], fill=0)
    # clef-ish blob
    d.ellipse([x0 + pitch * 0.6, top - pitch * 0.8, x0 + pitch * 2.0, bottom + pitch * 0.8], outline=0, width=lw + 1)
    # notes
    x = x0 + pitch * 4
    while x < x1 - pitch * 3:
        step = rnd.randint(-6, 14)  # half-spaces from bottom line; >8 goes above
        y = bottom - step * pitch / 2
        w, h = pitch * 1.3, pitch * 0.95
        d.ellipse([x - w / 2, y - h / 2, x + w / 2, y + h / 2], fill=0)
        up = step < 4
        sx = x + w / 2 - lw if up else x - w / 2
        sy = y - pitch * 3.5 if up else y + pitch * 3.5
        d.rectangle([sx, min(y, sy), sx + lw - 1, max(y, sy)], fill=0)
        if ledgers:
            for k in range(10, step + 1, 2):  # ledger lines above the staff
                ly = bottom - k * pitch / 2
                d.rectangle([x - w, ly - lw // 2, x + w, ly - lw // 2 + lw - 1], fill=0)
            for k in range(-2, step - 1, -2):  # below
                ly = bottom - k * pitch / 2
                d.rectangle([x - w, ly - lw // 2, x + w, ly - lw // 2 + lw - 1], fill=0)
        if rnd.random() < 0.15:  # staccato dot
            dy = -pitch if up else pitch
            r = pitch * 0.18
            d.ellipse([x - r, y + dy - r, x + r, y + dy + r], fill=0)
        x += pitch * rnd.choice([1.8, 2.4, 3.0, 3.6])
    if dyn and rnd.random() < 0.7:
        f = font("Times New Roman Bold Italic.ttf", int(pitch * 1.9))
        d.text((x0 + pitch * rnd.randint(5, 40), bottom + pitch * 2.2), rnd.choice(["ff", "mp", "p", "sfz", "cresc."]), font=f, fill=0)
    if letter:
        f = font("Times New Roman Bold.ttf", int(pitch * 1.9))
        lx, ly = x0 + pitch * 1, top - pitch * 4.2
        d.rectangle([lx - 8, ly - 4, lx + pitch * 1.9, ly + pitch * 2.3], outline=0, width=lw)
        d.text((lx, ly), letter, font=f, fill=0)


def make_page(rnd, dpi, page_no, letters, braced=False):
    W = round(A4_MM[0] / 25.4 * dpi)
    H = round(A4_MM[1] / 25.4 * dpi)
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    pitch = round(1.75 / 25.4 * dpi)  # staff space ≈ 1.75 mm (7 mm staff)
    lw = max(2, round(0.13 / 25.4 * dpi))
    x0, x1 = round(14 / 25.4 * dpi), W - round(14 / 25.4 * dpi)
    y = round(22 / 25.4 * dpi)
    if page_no == 1:
        d.text((W / 2 - 300 * dpi / 300, y - 40), "Américaine", font=font("Times New Roman Bold.ttf", int(70 * dpi / 300)), fill=0)
        d.text((x0, y + 60), "Solo Cornet", font=font("Times New Roman.ttf", int(40 * dpi / 300)), fill=0)
        y += round(18 / 25.4 * dpi)
    gap = pitch * 9
    first = True
    while y + 4 * pitch + gap < H - round(15 / 25.4 * dpi):
        indent = round(10 / 25.4 * dpi) if (page_no == 1 and first) else 0
        letter = letters.pop(0) if (letters and rnd.random() < 0.5) else None
        draw_staff(d, rnd, x0 + indent, x1, y, pitch, lw, letter)
        if braced:
            y2 = y + 4 * pitch + pitch * 5
            draw_staff(d, rnd, x0 + indent, x1, y2, pitch, lw, None, dyn=False)
            d.rectangle([x0 + indent, y, x0 + indent + lw, y2 + 4 * pitch], fill=0)  # system barline
            y = y2
        y += 4 * pitch + gap
        first = False
    return img


def degrade(img, rnd, angle, dpi):
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
    a = np.asarray(img, dtype=np.float32)
    nprnd = np.random.default_rng(rnd.randint(0, 2**31))
    a = 232 * (a / 255.0) + 8  # paper isn't white, ink isn't black
    a += nprnd.normal(0, 9, a.shape)
    # specks
    n = int(a.size * 0.00004)
    ys = nprnd.integers(0, a.shape[0], n)
    xs = nprnd.integers(0, a.shape[1], n)
    for yy, xx in zip(ys, xs):
        s = nprnd.integers(1, 3)
        a[yy:yy + s, xx:xx + s] = 30
    a = np.clip(a, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=72, dpi=(dpi, dpi))
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pages", type=int, default=3)
    args = ap.parse_args()
    rnd = random.Random(args.seed)
    angles = [1.3, -0.8, 0.45, -2.1, 0.0]
    letters = list("ABCDEFGHJKLM")
    doc = pymupdf.open()
    for p in range(1, args.pages + 1):
        img = make_page(rnd, args.dpi, p, letters, braced=(p == 3))
        jpg = degrade(img, rnd, angles[(p - 1) % len(angles)], args.dpi)
        page = doc.new_page(width=A4_MM[0] / 25.4 * 72, height=A4_MM[1] / 25.4 * 72)
        page.insert_image(page.rect, stream=jpg)
    doc.save(args.out)
    print(f"wrote {args.out}: {args.pages} pages at {args.dpi} dpi", file=sys.stderr)


if __name__ == "__main__":
    main()
