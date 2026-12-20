"""Package 6m changer release artifacts and optionally upload to GitHub Release using GH_RELEASE_TOKEN.

Usage:
  python tools/publish_release.py                  # packs release_out/v1.0.0/ + manifest.json
  python tools/publish_release.py --upload         # uploads via GH_RELEASE_TOKEN (never touches git/gh nn6me!)
  python tools/publish_release.py --skip-build --upload  # uploads already-built release_out/v1.0.0/
  python tools/publish_release.py --base-url http://127.0.0.1:8765  # for local E2E installer testing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
SETUP_EXE = ROOT / "installer" / "out" / "6mChanger_Setup.exe"
VERSION = "1.0.0"
TAG = f"v{VERSION}"
REPO = "LoLuxe/6m_changer"

CHANGELOG_RU = (
    "6m changer v1.0.0 — первый студийный релиз!\n"
    "• 5 нативных русских женских голосов RVC v2: Эвелина, Даша (48 кГц), Полина (48 кГц), Оляша, Ева\n"
    "• Максимальная естественность: сглаживание тона F0 (median filter), тёплый фильтр 14.5 кГц, RMS Mix, автокалибровка тона\n"
    "• Сверхбыстрый нейрошумодав GTCRN + FCPE (~11 мс) + автовыбор GPU DirectML\n"
    "• Тёмный 3D-монохромный интерфейс с editorial B&W портретами, модульный установщик и автообновление через GitHub"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_zip(out_path: Path, items: list[tuple[Path, str]]) -> dict:
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for src, arc in items:
            zf.write(src, arcname=arc)
    with zipfile.ZipFile(out_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry in {out_path.name}: {bad}"
    sz = out_path.stat().st_size
    digest = sha256_file(out_path)
    print(f"[zip] {out_path.name:30s}  {sz/1e6:6.1f} MB  sha256={digest[:16]}...", flush=True)
    return {"name": out_path.name, "size": sz, "sha256": digest}


def build_release(out_dir: Path, base_url: str) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy standalone installer
    setup_dst = out_dir / "6mChanger_Setup.exe"
    shutil.copy2(SETUP_EXE, setup_dst)
    print(f"[exe] {setup_dst.name:30s}  {setup_dst.stat().st_size/1e6:6.2f} MB", flush=True)

    # 2. Core app zip (everything except models/ and user config/logs)
    core_items = []
    for p in sorted(DIST.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(DIST)
        if rel.parts[0] == "models":
            continue
        if rel.name in ("config.json", "self_test.log", "MonoVoice.exe"):
            continue
        core_items.append((p, rel.as_posix()))
    core_info = make_zip(out_dir / f"6mChanger_core_{TAG}.zip", core_items)

    # 3. Base neural models zip (ContentVec + FCPE + GTCRN)
    base_dir = DIST / "models" / "base"
    base_items = [(p, p.name) for p in sorted(base_dir.iterdir()) if p.is_file()]
    base_info = make_zip(out_dir / "6mChanger_base_models.zip", base_items)

    # 4. Individual voice packs (modular install + 1-click in-app download!)
    voices_manifest = []
    voices_root = DIST / "models" / "voices"
    for vd in sorted(d for d in voices_root.iterdir() if d.is_dir()):
        meta = json.loads((vd / "voice.json").read_text(encoding="utf-8"))
        v_items = [(p, p.name) for p in sorted(vd.iterdir()) if p.is_file()]
        v_info = make_zip(out_dir / f"voice_{vd.name}.zip", v_items)
        voices_manifest.append({
            "id": vd.name,
            "name": meta.get("name", vd.name),
            "description": meta.get("description", ""),
            "sample_rate": meta.get("sample_rate", 40000),
            "target_f0_hz": meta.get("target_f0_hz", 230.0),
            "avatar": meta.get("avatar", ""),
            "url": f"{base_url}/{v_info['name']}",
            "size": v_info["size"],
            "sha256": v_info["sha256"],
        })

    manifest = {
        "version": VERSION,
        "tag": TAG,
        "changelog": CHANGELOG_RU,
        "core": {
            "url": f"{base_url}/{core_info['name']}",
            "size": core_info["size"],
            "sha256": core_info["sha256"],
        },
        "base_models": {
            "url": f"{base_url}/{base_info['name']}",
            "size": base_info["size"],
            "sha256": base_info["sha256"],
        },
        "voices": voices_manifest,
    }
    mf_path = out_dir / "manifest.json"
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote {mf_path}", flush=True)
    return mf_path


def _gh_api_json(url: str, token: str, method: str = "GET", body: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "6mChanger-Publisher/1.0",
    }
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _get_or_create_release(token: str) -> dict:
    tag_url = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
    try:
        rel = _gh_api_json(tag_url, token)
        print(f"[gh] Found existing release {rel['html_url']}", flush=True)
        return rel
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise

    create_url = f"https://api.github.com/repos/{REPO}/releases"
    payload = {
        "tag_name": TAG,
        "name": f"6m changer {TAG}",
        "body": CHANGELOG_RU,
        "draft": False,
        "prerelease": False,
    }
    try:
        rel = _gh_api_json(create_url, token, method="POST", body=payload)
        print(f"[gh] Created release {rel['html_url']}", flush=True)
        return rel
    except urllib.error.HTTPError as e:
        if e.code == 422:
            rel = _gh_api_json(tag_url, token)
            print(f"[gh] Reusing existing release {rel['html_url']}", flush=True)
            return rel
        raise


def _upload_asset_curl(upload_url: str, asset: Path, token: str) -> None:
    # Pass auth header via curl stdin config so token never appears in argv or on disk.
    cfg = "\n".join([
        f'header = "Authorization: Bearer {token}"',
        'header = "Accept: application/vnd.github+json"',
        'header = "Content-Type: application/octet-stream"',
        'header = "User-Agent: 6mChanger-Publisher/1.0"',
    ]) + "\n"
    cmd = [
        "curl.exe",
        "-sS",
        "-fL",
        "--retry", "3",
        "--retry-delay", "3",
        "--connect-timeout", "30",
        "--max-time", "900",
        "--config", "-",
        "-X", "POST",
        "-T", str(asset),
        upload_url,
    ]
    res = subprocess.run(cmd, input=cfg.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl upload failed for {asset.name} (rc={res.returncode}): {err}")


def upload_release(out_dir: Path, token: str) -> None:
    if not out_dir.is_dir():
        raise SystemExit(f"Release directory not found: {out_dir}")

    rel = _get_or_create_release(token)
    upload_base = rel["upload_url"].split("{")[0]
    existing_assets = {a["name"]: a for a in rel.get("assets", [])}

    for asset in sorted(out_dir.iterdir()):
        if not asset.is_file():
            continue
        local_size = asset.stat().st_size
        existing = existing_assets.get(asset.name)
        if existing is not None:
            if existing.get("size") == local_size and existing.get("state") == "uploaded":
                print(f"[gh] Skipping {asset.name} (already uploaded, {local_size} bytes)", flush=True)
                continue
            del_url = f"https://api.github.com/repos/{REPO}/releases/assets/{existing['id']}"
            print(f"[gh] Removing mismatched/incomplete asset {asset.name}...", flush=True)
            req = urllib.request.Request(
                del_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "6mChanger-Publisher/1.0",
                },
                method="DELETE",
            )
            with urllib.request.urlopen(req, timeout=30) as dr:
                dr.read()

        print(f"[gh] Uploading {asset.name} ({local_size/1e6:.1f} MB)...", flush=True)
        u_url = f"{upload_base}?name={urllib.parse.quote(asset.name)}"
        _upload_asset_curl(u_url, asset, token)
        print(f"[gh] Done {asset.name}", flush=True)

    print("[gh] ALL ASSETS UPLOADED SUCCESSFULLY!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "release_out" / TAG)
    ap.add_argument("--base-url", type=str, default=f"https://github.com/{REPO}/releases/download/{TAG}")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing --out-dir without re-zipping")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    if not args.skip_build:
        build_release(args.out_dir, args.base_url.rstrip("/"))
    else:
        print(f"[skip-build] Using existing {args.out_dir}", flush=True)

    if args.upload:
        tok = os.environ.get("GH_RELEASE_TOKEN", "").strip()
        if not tok:
            raise SystemExit("Set GH_RELEASE_TOKEN env var (Fine-grained PAT for LoLuxe/6m_changer). Your nn6me account is never touched!")
        upload_release(args.out_dir, tok)


if __name__ == "__main__":
    main()
