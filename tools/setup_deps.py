"""Download C++ dependencies, DirectML/ONNX Runtime DLLs, and RVC v2 base ONNX models."""
from __future__ import annotations

import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY = ROOT / "third_party"
DIST = ROOT / "dist"
BASE_MODELS = DIST / "models" / "base"
TEMP_DIR = ROOT / "tools" / "_tmp"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MonoVoiceSetup/1.0"}


def download(url: str, dst: Path) -> None:
    import subprocess
    import time

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dst.relative_to(ROOT)}", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 4):
        try:
            res = subprocess.run(
                ["curl.exe", "-fL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20", "-o", str(tmp), url],
                check=False,
            )
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dst)
                print(f"  ok ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return
        except FileNotFoundError:
            pass
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length", "0"))
                done = 0
                last_pct = -1
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 10 or pct == 100:
                            print(f"  {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                            last_pct = pct
            tmp.replace(dst)
            return
        except Exception as e:
            print(f"  attempt {attempt} failed: {e}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}")


def extract_ort_directml() -> None:
    nupkg = TEMP_DIR / "ort_dml.nupkg"
    download(
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/"
        "microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
        nupkg,
    )
    inc_dir = THIRD_PARTY / "onnxruntime" / "include"
    inc_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(nupkg, "r") as z:
        for name in z.namelist():
            norm = name.replace("\\", "/")
            if norm.startswith("build/native/include/") and norm.endswith(".h"):
                out = inc_dir / Path(norm).name
                with z.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif norm == "runtimes/win-x64/native/onnxruntime.dll":
                out = DIST / "onnxruntime.dll"
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"[extracted] {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")


def extract_directml() -> None:
    nupkg = TEMP_DIR / "directml.nupkg"
    download(
        "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/"
        "microsoft.ai.directml.1.15.4.nupkg",
        nupkg,
    )
    with zipfile.ZipFile(nupkg, "r") as z:
        for name in z.namelist():
            norm = name.replace("\\", "/")
            if norm == "bin/x64-win/DirectML.dll":
                out = DIST / "DirectML.dll"
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"[extracted] {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")
                break


def extract_imgui() -> None:
    imgui_dir = THIRD_PARTY / "imgui"
    if (imgui_dir / "imgui.cpp").exists() and (imgui_dir / "backends" / "imgui_impl_dx11.cpp").exists():
        print("[skip] third_party/imgui already present")
        return
    zpath = TEMP_DIR / "imgui.zip"
    download("https://github.com/ocornut/imgui/archive/refs/heads/master.zip", zpath)
    if imgui_dir.exists():
        shutil.rmtree(imgui_dir)
    imgui_dir.mkdir(parents=True, exist_ok=True)
    (imgui_dir / "backends").mkdir(parents=True, exist_ok=True)
    keep_root = {
        "imconfig.h", "imgui.cpp", "imgui.h", "imgui_demo.cpp", "imgui_draw.cpp",
        "imgui_internal.h", "imgui_tables.cpp", "imgui_widgets.cpp",
        "imstb_rectpack.h", "imstb_textedit.h", "imstb_truetype.h", "LICENSE.txt",
    }
    keep_backends = {
        "imgui_impl_win32.h", "imgui_impl_win32.cpp",
        "imgui_impl_dx11.h", "imgui_impl_dx11.cpp",
    }
    with zipfile.ZipFile(zpath, "r") as z:
        for name in z.namelist():
            parts = name.replace("\\", "/").split("/")
            if len(parts) == 2 and parts[1] in keep_root:
                with z.open(name) as src, open(imgui_dir / parts[1], "wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif len(parts) == 3 and parts[1] == "backends" and parts[2] in keep_backends:
                with z.open(name) as src, open(imgui_dir / "backends" / parts[2], "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print("[extracted] third_party/imgui")


def download_single_headers() -> None:
    download(
        "https://raw.githubusercontent.com/mackron/miniaudio/master/miniaudio.h",
        THIRD_PARTY / "miniaudio" / "miniaudio.h",
    )
    download(
        "https://github.com/nlohmann/json/releases/latest/download/json.hpp",
        THIRD_PARTY / "nlohmann" / "json.hpp",
    )


def download_base_onnx() -> None:
    download(
        "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/contentvec_768l12.onnx",
        BASE_MODELS / "contentvec_768l12.onnx",
    )
    download(
        "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/rmvpe.onnx",
        BASE_MODELS / "rmvpe.onnx",
    )


def main() -> None:
    for rel in [
        "src/audio", "src/ai", "src/config", "src/ui",
        "tools", "third_party",
        "dist/models/base", "dist/models/voices", "dist/presets",
    ]:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)

    extract_ort_directml()
    extract_directml()
    extract_imgui()
    download_single_headers()
    download_base_onnx()
    print("[done] All dependencies and base ONNX models ready.")


if __name__ == "__main__":
    main()
