#!/usr/bin/env python3
"""Acceptance checks for excerpts.py. Run: .venv/bin/python tests/test_excerpts.py

Builds a synthetic skewed scan in a temp folder, preps it, builds books and
checks staff size, tempo inheritance, page packing, determinism and that the
source PDF is untouched.
"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import excerpts as E  # noqa: E402

PY = sys.executable
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def test_tempo():
    tmap = E.TempoMap({"unit": "crotchet", "start": 132, "F": 72,
                       "H": {"tempo": 92, "unit": "dotted-crotchet"},
                       "marks": {"A": 9, "C": 41, "E": 73, "F": 89, "H": 121}})
    exs = [{"label": "A"}, {"label": "C–D"}, {"label": "E+15"}, {"label": "b89"}, {"label": "cadenza"},
           {"label": "F", "tempo": 66}, {"label": "Coda"}, {"label": "H-1"}, {"label": "H+4"}, {"label": "b140", "tempo": 100}]
    got = [(t, u) for t, u, _ in E.resolve_tempos(exs, tmap)]
    want = [(132, "crotchet"), (132, "crotchet"), (132, "crotchet"), (72, "crotchet"), (72, "crotchet"),
            (66, "crotchet"), (66, "crotchet"), (72, "crotchet"), (92, "dotted-crotchet"), (100, "dotted-crotchet")]
    check("tempo inheritance across changes", got == want, f"got {got}")

    letters = E.TempoMap({"start": 120, "B": 80, "AA": 60})
    got = [t for t, _, _ in E.resolve_tempos([{"label": "A"}, {"label": "B+2"}, {"label": "Z"}, {"label": "AB"}], letters)]
    check("letter order without marks (A < B < Z < AA)", got == [120, 80, 80, 60], f"got {got}")

    check("range label start", [E.start_label(s) for s in ["C–D", "b34-b50", "C-2", "C+4"]] == ["C", "b34", "C-2", "C+4"])


def test_ladder():
    check("ladder 132 @60%", E.ladder_steps(132, 0.6) == [80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 126, 132])
    check("ladder keeps non-standard target", E.ladder_steps(90, 0.6) == [54, 56, 58, 60, 63, 66, 69, 72, 76, 80, 84, 88, 90])
    for curve in ("even", "percent", "gentle-start", "gentle-finish"):
        st = E.ladder_steps(120, 0.6, 6, curve)
        check(f"ladder {curve}: rising, 72→120, ≤6 steps", st[0] == 72 and st[-1] == 120 and len(st) <= 6 and len(st) >= 5
              and all(a < b for a, b in zip(st, st[1:])), f"{st}")
    check("ladder even, unsnapped", E.ladder_steps(100, 0.5, 6, "even", snap=False) == [50, 60, 70, 80, 90, 100])
    cells = E.ladder_cells(60, "minim", 0.6, None, "metronome", True, 40)
    check("slow steps in the smaller note", cells[:3] == [(72, "crotchet"), (76, "crotchet"), (40, "minim")] and cells[-1] == (60, "minim"), f"{cells[:4]}")
    check("dotted beat subdivides in threes", E.ladder_cells(86, "dotted-crotchet", 0.4, 5, "even", True, 40)[0] == (102, "quaver"))
    check("subdivide off", all(u == "minim" for _, u in E.ladder_cells(60, "minim", 0.5, 5, "even", True, 0)))


def test_tempo_draft():
    import tempo_ocr as T
    got = [T._clean_words(t) for t in ["IF agitato", "PART Il Grave", "c Poco meno mosso", "Poco pits mosso", "[BB] tempo primo", "E Stringendo"]]
    check("OCR direction cleanup", got == ["Agitato", "Grave", "Poco meno mosso", "Poco più mosso", "Tempo primo", "Stringendo"], f"got {got}")
    table = {"A": {"bar": 9}, "C": {"bar": 30}}
    check("position labels", [T.position_label(b, table) for b in (5, 9, 13, 30)] == ["b5", "A", "A+4", "C"])
    # two parts that agree, counted with a bar of drift in one, must vote to one entry each
    parts = {
        "a": ([{"letter": "A", "bar": 9}, {"letter": "C", "bar": 30}],
              [{"bar": 1, "tempo": 60, "unit": "minim", "unit_sure": True, "words": "Maestoso", "page": 1},
               {"bar": 30, "tempo": 56, "unit": "minim", "unit_sure": True, "words": "Poco meno mosso", "page": 1}], 40),
        "b": ([{"letter": "A", "bar": 9}, {"letter": "C", "bar": 31}],
              [{"bar": 1, "tempo": 60, "unit": "minim", "unit_sure": True, "words": "Maestoso", "page": 1},
               {"bar": 31, "tempo": 56, "unit": "minim", "unit_sure": False, "words": "Poco meno mosso", "page": 1}], 41),
    }
    table, tempos, dirs = T.vote(parts)
    text = T.render_yaml("Test", 2, table, tempos, dirs)
    with tempfile.NamedTemporaryFile("w", suffix=".tempo.yaml", delete=False) as f:
        f.write(text)
    m = E.TempoMap.load(f.name)
    os.unlink(f.name)
    res = [t[:2] for t in E.resolve_tempos([{"label": "A"}, {"label": "C+2"}], m)]
    check("drafted map loads and resolves", m.start == 60 and res == [(60, "minim"), (56, "minim")], f"{res}\n{text}")


def test_split_lines():
    part = {"part": "Solo Cornet", "piece": "X", "sidecar": {"split_names": ["1st", ""], "excerpts": [
        {"label": "A", "split": True, "clips": [{"page": 1, "rect_px": [0, 100, 500, 400], "split_y": 250},
                                                 {"page": 1, "rect_px": [0, 400, 500, 600]}]},
        {"label": "B", "clips": [{"page": 1, "rect_px": [0, 600, 500, 800]}]}]}}
    vs = E.line_variants(part)
    top, bot = vs
    check("split part makes two versions", [v["part"] for v in vs] == ["Solo Cornet (1st)", "Solo Cornet (bottom)"])
    check("top/bottom crop at the split line",
          top["sidecar"]["excerpts"][0]["clips"][0]["rect_px"] == [0, 100, 500, 250]
          and bot["sidecar"]["excerpts"][0]["clips"][0]["rect_px"] == [0, 250, 500, 400])
    check("unsplit boxes and excerpts are in both",
          top["sidecar"]["excerpts"][0]["clips"][1]["rect_px"] == [0, 400, 500, 600]
          and bot["sidecar"]["excerpts"][1] is part["sidecar"]["excerpts"][1])
    check("no split, one version", len(E.line_variants({"part": "P", "sidecar": {"excerpts": [{"clips": []}]}})) == 1)


def test_time_signatures():
    import numpy as np
    import tempo_ocr as T
    check("parse time signatures", [E.parse_time(x) for x in ["3/4", "12/8", "C", "cut", "3/5", "x"]]
          == [(3, 4), (12, 8), (4, 4), (2, 2), None, None])
    m = E.TempoMap({"start": 60, "marks": {"A": 9}, "time": {"start": "4/2", "b20": "3/2", "A": "2/2"}})
    got = [m.time_at(E.parse_pos(x)) for x in ["b1", "A", "A+3", "b20", "b25"]]
    check("time signature in force", got == [(4, 2), (2, 2), (2, 2), (3, 2), (3, 2)], f"{got}")
    text = "piece: X\nstart: 60\ntime:\n  start: 3/4\n  b9: 2/4\nmarks: {A: 9}\n"
    new = T.splice_time(text, ["time:", "  start: 4/4"])
    check("time: section replaced, rest kept", "b9: 2/4" not in new and "marks: {A: 9}" in new and new.count("time:") == 1, new)
    # printing one into a clip: a blank staff 13 px a space, music starting mid-line
    pitch, top = 13.0, 40.0
    arr = np.full((140, 400), 255, np.uint8)
    for k in range(5):
        arr[int(top + k * pitch) - 1:int(top + k * pitch) + 1, :] = 0
    arr[60:75, 200:212] = 0  # a "note"
    out = E.add_time_signature(arr, (3, 4), top, pitch, at_line_start=False)
    added = out.shape[1] - arr.shape[1]
    lines_only = 5 * 2 * added  # what the carried-through staff lines alone would add
    check("time signature printed into the clip", added > 0 and (out < 128).sum() - (arr < 128).sum() > lines_only + 50,
          f"added {added} px, ink +{(out < 128).sum() - (arr < 128).sum()}")


def test_review_edits():
    import review as R
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "x.tempo.yaml"
        f.write_text("# my notes\npiece: X\nunit: crotchet\nstart: 120   # Allegro · unit?\nmarks: {A: 9}\n\ntime:\n  start: 4/4\n")
        ents = R.entries(f)
        check("review lists entries", [(e["kind"], e["key"]) for e in ents] == [("tempo", "start"), ("time", "start")]
              and ents[0]["doubt"])
        R.edit(f, ents[0]["line"], "tempo", checked=True)
        R.add(f, "time", "A", "3/4")
        R.add(f, "tempo", "b20", "92", "dotted-crotchet")
        e2 = {(e["kind"], e["key"]): e for e in R.entries(f)}
        m = E.TempoMap.load(f)
        check("review edits keep the file", f.read_text().startswith("# my notes") and e2[("tempo", "start")]["checked"]
              and m.time_at(E.parse_pos("A+1")) == (3, 4) and m.lookup(E.parse_pos("b21")) == (92, "dotted-crotchet"))
        try:
            R.add(f, "time", "b5", "3/5")
            check("review refuses a bad time signature", False)
        except ValueError:
            check("review refuses a bad time signature", True)


def staff_pitches(pdf_path, page_no, dpi=300):
    doc = pymupdf.open(pdf_path)
    gray = E.render_gray(doc[page_no], dpi)
    ink = gray < 128
    thick, pitch = E.staff_metrics(ink)
    staves = E.find_staves(ink, pitch, thick)
    return [s["pitch"] for s in staves if s["pitch"]]


def build(pdfs, tempo, out, cover=False):
    args = ["build", *map(str, pdfs), "--tempo", str(tempo), "-o", str(out)] + (["--cover"] if cover else [])
    r = subprocess.run([PY, str(ROOT / "excerpts.py"), *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
    return r


def test_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pdf = td / "Solo_Cornet.pdf"
        subprocess.run([PY, str(ROOT / "tests/make_fake_scan.py"), str(pdf), "--seed", "7"], check=True, capture_output=True)
        before = E.sha1_file(pdf)
        meta = E.prep(pdf)
        p1 = meta["pages"][0]
        check("deskew recovers +1.3° scan rotation", abs(p1["angle"] + 1.3) <= 0.05, f"{p1['angle']}")
        nstaves = [sum(len(s["staves"]) for s in p["systems"]) for p in meta["pages"]]
        nsys = [len(p["systems"]) for p in meta["pages"]]
        check("all staves found, braced pairs grouped", nsys[2] * 2 == nstaves[2] and min(nstaves) >= 8, f"staves {nstaves}, systems {nsys}")
        src_pitch = float(np.median([s["pitch"] for p in meta["pages"] for sy in p["systems"] for s in sy["staves"]]))

        b1 = meta["pages"][0]["systems"]
        b2 = meta["pages"][1]["systems"]
        rect = lambda sy: [100, sy["band"][0], 2380, sy["band"][1]]
        sidecar = {"source": pdf.name, "piece": "Américaine", "part": "Solo Cornet", "excerpts": [
            {"label": "A", "clips": [{"page": 1, "rect_px": rect(b1[0])}, {"page": 1, "rect_px": rect(b1[1])}]},
            {"label": "C", "clips": [{"page": 1, "rect_px": rect(b1[3])}, {"page": 1, "rect_px": rect(b1[4])}]},
            {"label": "D", "clips": [{"page": 1, "rect_px": rect(b1[6])}, {"page": 1, "rect_px": rect(b1[7])}]},
            {"label": "F", "clips": [{"page": 2, "rect_px": rect(b2[0])}, {"page": 2, "rect_px": rect(b2[1])}, {"page": 2, "rect_px": rect(b2[2])}]},
            {"label": "cadenza", "clips": [{"page": 2, "rect_px": rect(b2[4])}]},
        ]}
        (td / "Solo_Cornet.excerpts.json").write_text(json.dumps(sidecar, ensure_ascii=False))
        tempo = td / "piece.tempo.yaml"
        tempo.write_text("unit: crotchet\nstart: 132\nF: 72\n")
        out1, out2 = td / "a.pdf", td / "b.pdf"
        r = build([pdf], tempo, out1)
        check("build runs", r.returncode == 0, r.stderr.strip()[-200:])
        fit_warned = "scaled" in r.stderr
        build([pdf], tempo, out2)
        check("build is deterministic", out1.read_bytes() == out2.read_bytes())
        check("source PDF untouched", E.sha1_file(pdf) == before)

        out_pitch = float(np.median(staff_pitches(out1, 0, dpi=600))) / 2  # 600 dpi: finer line centres
        err = abs(out_pitch - src_pitch) / src_pitch
        check("staff spacing in output within 2% of source", fit_warned or err <= 0.02,
              f"source {src_pitch:.2f}px, output {out_pitch:.2f}px @300dpi, {err:.2%}")

        # F (3 clips) follows three 2-clip excerpts, so it can't fit on page 1: all 3 must land on page 2
        doc = pymupdf.open(out1)
        per_page = [len(p.get_image_info()) for p in doc]
        check("3-clip excerpt kept on one page", per_page == [6, 4], f"images per page {per_page}")
        text2 = doc[1].get_text().replace("\xa0", " ")
        check("tempo inherited by unlabelled excerpt after a change", text2.count("= 72") == 2, "ladder targets on page 2")

        out3 = td / "cover.pdf"
        r = build([pdf], tempo, out3, cover=True)
        check("cover page", r.returncode == 0 and pymupdf.open(out3).page_count == 3)


if __name__ == "__main__":
    test_tempo()
    test_ladder()
    test_tempo_draft()
    test_split_lines()
    test_time_signatures()
    test_review_edits()
    test_end_to_end()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)
