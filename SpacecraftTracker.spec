# -*- mode: python ; coding: utf-8 -*-
# Build with:  pyinstaller SpacecraftTracker.spec --noconfirm --clean
# (build_windows.bat does the whole thing.)

import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []

# Packages that load data files / plugins dynamically and need everything copied.
for package in (
    "ultralytics", "sam2", "hydra", "omegaconf", "antlr4", "iopath",
    "genicam", "harvesters",
):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

# PyTorch loads parts of torch._dynamo by name at run time (for example
# torch._dynamo.polyfills.fx), which PyInstaller cannot see on its own.
hiddenimports += collect_submodules("torch._dynamo")
hiddenimports += collect_submodules("torch.fx")
hiddenimports += [
    "torch._dynamo.polyfills." + name
    for name in (
        "builtins", "functools", "itertools", "operator", "os",
        "pytree", "sys", "fx", "tensor", "loader",
    )
]

# Model weights, bundled inside the app.
datas += [("models", "models")]

# SAM2 config YAMLs (Hydra looks them up inside the 'sam2' package).
sam2_configs = os.path.join("third_party", "sam2", "sam2", "configs")
if os.path.isdir(sam2_configs):
    datas.append((sam2_configs, os.path.join("sam2", "configs")))

# Small test clip so --selftest and the video-file mode work on a clean PC.
if os.path.exists("video1.mp4"):
    datas.append(("video1.mp4", "test_video"))

# Modules imported lazily inside functions.
hiddenimports += [
    "app_paths", "selftest", "gentl_diagnose",
    "camera.webcam_camera", "camera.gentl_camera", "camera.gentl_formats", "camera.gentl_process", "camera.video_camera",
    "camera.frame_utils", "camera.frame_buffer", "camera.camera_worker",
    "processing.live_pipeline", "processing.sam2_stream",
    "processing.id_manager", "processing.device_manager",
    "processing.inference_worker", "processing.tracking_publisher",
    "processing.overlay",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=True,    # modules stay as files in _internal (easy to verify)
)

pyz = PYZ(a.pure)

# build_windows.bat gpu sets this to "SpacecraftTracker_GPU" so the two builds
# cannot be mixed up (different exe name and folder).
APP_NAME = os.environ.get("SPACECRAFT_APP_NAME", "SpacecraftTracker")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=True,      # keep the console while testing; set False for release
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)
