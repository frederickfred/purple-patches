# PyInstaller spec for Excerpts.app (built by packaging/build_mac_app.sh)
import os

root = os.path.abspath(os.path.join(SPECPATH, ".."))
version = os.environ.get("EXCERPTS_VERSION", "1.0.0")

a = Analysis(
    [os.path.join(root, "excerpts_launch.py")],
    pathex=[root],
    datas=[(os.path.join(root, f), ".") for f in ("excerpts_home.html", "excerpts_picker.html", "excerpts_review.html")]
    + [(os.path.join(root, "fonts"), "fonts")],
    hiddenimports=["excerpts", "excerpts_app", "tempo_ocr", "review", "yaml", "fontTools.subset", "scipy.ndimage"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Excerpts", console=False, argv_emulation=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Excerpts")
app = BUNDLE(
    coll,
    name="Excerpts.app",
    icon=os.path.join(root, "build", "Excerpts.icns"),
    bundle_identifier="com.frederickfred.excerpts",
    info_plist={
        "CFBundleName": "Excerpts",
        "CFBundleDisplayName": "Excerpts",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        # no Dock icon: the window is a browser page, and Quit is on that page
        "LSUIElement": True,
    },
)
