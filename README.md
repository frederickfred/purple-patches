# Excerpts

Excerpt books from scanned band parts. Pick passages from a part, and Excerpts lays them out
on A4 at the printed staff size, each with a tempo ladder of tick boxes for working up to
speed. It reads the tempo marks, bar numbers and time signatures from the scans, so most of
the tempo work is done for you. Everything runs on your Mac; nothing is uploaded.

## Install

1. Download **Excerpts-macOS.zip** from this repository's **Releases** page (or, for the
   latest build, from the newest run under **Actions → Build Mac app → Artifacts**). Unzip it
   and drag **Excerpts.app** to Applications. It's built for Apple Silicon Macs.
2. The first time, **right-click Excerpts.app → Open → Open** (it isn't signed by an Apple
   developer account, so macOS asks once). If macOS still refuses, run
   `xattr -dr com.apple.quarantine /Applications/Excerpts.app` in Terminal.
3. Optional but recommended: install Tesseract, the open-source OCR program Excerpts uses to
   read bar numbers, tempo marks and time signatures: `brew install tesseract`
   ([Homebrew](https://brew.sh)). Picking and building work without it; the app says so if it's
   missing.

**Updating:** once a day Excerpts asks GitHub for the latest release; when there's a newer one,
the main page offers **Update and restart** (it downloads the new app, checks its signature,
swaps it in and reopens). Your picks, tempo maps, caches and books live beside the PDFs and are
never touched by an update; save in the picker before updating.

Excerpts opens in its own window. Closing the window, ⌘Q or **Quit** at the top right of the
page quits it. Its log is `~/Library/Logs/Excerpts.log`.

## Using it

1. **Choose folder…**: a folder with one piece's (or a set's) part PDFs side by side.
2. **Tempo map**: *Draft from the parts* reads every part and writes `<piece>.tempo.yaml`
   beside them; *Read time signatures* adds a `time:` section. Then **Check…** goes through each
   tempo and time signature with the scans where it was read beside it: confirm, correct,
   delete, or add what the scan missed.
3. **Pick** a part. The pages scroll; ← → jump page to page.
   - ⇧-drag draws an excerpt (drag across lines to go mid-line to mid-line, and on over the
     page turn: the view scrolls when you near its edge); click or drag a box to
     select and move it, drag its handles to resize; ⌫ deletes; ⌘Z / ⇧⌘Z undo and redo;
     Esc cancels a drag; ⌥ while dragging turns off snapping to the lines; ⌘⇧-drag adds a box to the
     selected excerpt (e.g. a later passage that belongs with it).
   - **Tempo map** (or M) lays the piece's tempo map over the pages: every tempo and time
     signature at its bar. Click one to change, confirm or delete it; double-click the music to
     add one there. It's the one map for the whole piece, so every part's book follows it.
   - Each excerpt can have a label (C, C+4, b34…; left blank it's numbered and shows its bars),
     a title, notes printed in the book, its own tempo, time signature or number of ladder steps,
     **I** to mark it important (important ones go first in the book), and **Split staves** for a
     part shared by two players (the book is made twice, top and bottom).
4. **Build** makes the book in `Excerpt books/` inside the folder; *Selected into one book…* makes
   one book from several parts. The Tempo ladder card sets how the ladder climbs (start %, steps,
   curve, rounding, when to switch to a smaller note value, tick boxes).

## Command line

Everything the app does is also a command (run from a clone of this repository):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python excerpts.py app "Areas 2027"             # the app, from source
.venv/bin/python excerpts.py prep parts/*.pdf              # check .excerpts_cache/<part>/debug/*.png
.venv/bin/python excerpts.py draft-tempo parts/*.pdf       # <piece>.tempo.yaml
.venv/bin/python excerpts.py draft-time parts/*.pdf        # its time: section
.venv/bin/python excerpts.py pick parts/Solo_Cornet.pdf
.venv/bin/python excerpts.py build parts/*.pdf --per-part --cover -o books/
```

`build` options include `--curve`, `--steps`, `--start-pct`, `--boxes`, `--subdivide-below`,
`--no-snap`, `--no-time-signatures` and `--title`. See `excerpts.py <command> --help`.

### Files it keeps

- `.excerpts_cache/<part>/`: page images, staff detection, OCR results (and debug pictures)
- `<part>.excerpts.json`: your picks for a part
- `<piece>.tempo.yaml`: the piece's tempos, rehearsal-letter bars (`marks:`) and time signatures
  (`time:`). Plain text; see `samples/americaine.tempo.yaml`. A beat unit set on an entry stays in
  force until another entry changes it.

None of these, nor the PDFs, are committed: scans are the publishers' copyright (see `.gitignore`).

## Development

```bash
.venv/bin/python tests/test_excerpts.py          # needs Tesseract; makes its own fake scan
PYTHON=python3.13 packaging/build_mac_app.sh     # dist/Excerpts.app and dist/Excerpts-macOS.zip
```

GitHub Actions (`.github/workflows/build-mac-app.yml`) runs the tests and builds the app on every
push to `main`; the zip is attached to the run. Pushing a tag like `v1.0.0` also publishes a
release with the zip:

```bash
git tag v1.0.0 && git push origin v1.0.0
```

| File | What it is |
| --- | --- |
| `excerpts.py` | the engine and command line: prep, staff detection, layout, ladders, builds |
| `tempo_ocr.py` | reading the scans: barlines, bar numbers, letters, tempo marks, time signatures |
| `review.py` | the Check page: evidence for each map entry, line-by-line map edits |
| `excerpts_app.py` | the local web app (server, jobs) |
| `excerpts_*.html` | its pages: parts list, picker, Check |
| `excerpts_launch.py`, `packaging/` | the Mac app: its window (pywebview), PyInstaller spec, build script |
| `fonts/` | Bravura and Bravura Text (SIL Open Font License, see `fonts/Bravura-LICENSE.txt`) |
| `tests/` | tests and the fake-scan maker |
