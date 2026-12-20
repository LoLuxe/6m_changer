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
import http.client
import json
import os
import shutil
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
SETUP_EXE = ROOT / "installer" / "out" / "6mChanger_Setup.exe"
VERSION = "1.1.0"
TAG = f"v{VERSION}"
REPO = "LoLuxe/6m_changer"

CHANGELOG_RU = (
    "6m changer v1.1.0 — чёткая дикция без съеденных букв и артефактов в реалтайме!\n"
    "• Исправлен потоковый SOLA-кроссфейд: симметричный поиск ±6 мс с антидрейфом и без повторения хвостов\n"
    "• Добавлен 120 мс запас слева для Flow/HiFi-GAN и 60 мс правый lookahead — убраны щелчки и мыло на стыках\n"
    "• Точное выравнивание ContentVec (reflect pad 10 мс) ↔ FCPE и сетка чанков кратно 20 мс\n"
    "• Пиковый 20 мс VAD с lookahead и расширенный hangover (~720 мс) — мягкие согласные (п/т/к/с/ш) больше не режутся\n"
    "• Обновлены пресеты и дефолты: context=640 мс, rms_mix_rate=0.75 (пол 0.35), index_rate=0.42, protect=0.38"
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


def build_release(out_dir: Path, base_url: str, core_only: bool = False, models_manifest: Path | None = None) -> Path:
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

    if core_only:
        if models_manifest is None or not models_manifest.is_file():
            raise SystemExit(f"--core-only requires an existing --models-manifest file (got: {models_manifest})")
        prev = json.loads(models_manifest.read_text(encoding="utf-8"))
        if "base_models" not in prev or "voices" not in prev:
            raise SystemExit(f"Models manifest {models_manifest} is missing 'base_models' or 'voices'")
        base_models_entry = prev["base_models"]
        voices_manifest = prev["voices"]
        print(f"[core-only] reusing base_models & {len(voices_manifest)} voices from {models_manifest}", flush=True)
    else:
        # 3. Base neural models zip (ContentVec + FCPE + GTCRN)
        base_dir = DIST / "models" / "base"
        base_items = [(p, p.name) for p in sorted(base_dir.iterdir()) if p.is_file()]
        base_info = make_zip(out_dir / "6mChanger_base_models.zip", base_items)
        base_models_entry = {
            "url": f"{base_url}/{base_info['name']}",
            "size": base_info["size"],
            "sha256": base_info["sha256"],
        }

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
        "base_models": base_models_entry,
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


def _upload_asset_gh(asset: Path, token: str) -> str:
    env = {**os.environ, "GH_TOKEN": token}
    t0 = time.monotonic()
    cmd = ["gh", "release", "upload", TAG, str(asset), "-R", REPO, "--clobber"]
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed = max(time.monotonic() - t0, 1e-3)
    size = asset.stat().st_size
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"gh upload failed for {asset.name} (rc={res.returncode}, {elapsed:.1f}s): {err}")
    kbps = size / 1024.0 / elapsed
    return f"backend=gh bytes={size} speed={kbps:.1f}KB/s time={elapsed:.1f}s"


def _upload_asset_python(upload_url: str, asset: Path, token: str) -> str:
    parsed = urllib.parse.urlsplit(upload_url)
    path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    size = asset.stat().st_size
    t0 = time.monotonic()
    ctx = ssl.create_default_context()
    conn = http.client.HTTPSConnection(parsed.netloc, context=ctx, timeout=180)
    try:
        conn.putrequest("POST", path_q)
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Accept", "application/vnd.github+json")
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(size))
        conn.putheader("User-Agent", "6mChanger-Publisher/1.0")
        conn.endheaders()

        sent = 0
        next_report = 25 * 1024 * 1024
        with open(asset, "rb") as f:
            while True:
                chunk = f.read(256 * 1024)
                if not chunk:
                    break
                conn.send(chunk)
                sent += len(chunk)
                if sent >= next_report or sent == size:
                    elapsed_so_far = max(time.monotonic() - t0, 1e-3)
                    kbps_now = sent / 1024.0 / elapsed_so_far
                    print(f"    [{asset.name}] {sent/1e6:.1f}/{size/1e6:.1f} MB ({kbps_now:.1f} KB/s)", flush=True)
                    next_report += 25 * 1024 * 1024

        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        elapsed = max(time.monotonic() - t0, 1e-3)
        if not (200 <= resp.status < 300):
            raise RuntimeError(f"python upload HTTP {resp.status} for {asset.name}: {body[:300]}")
        kbps = size / 1024.0 / elapsed
        return f"backend=python-openssl code={resp.status} bytes={size} speed={kbps:.1f}KB/s time={elapsed:.1f}s"
    finally:
        conn.close()


def _delete_asset_by_name(rel: dict, asset_name: str, token: str) -> None:
    try:
        fresh = _gh_api_json(f"https://api.github.com/repos/{REPO}/releases/{rel['id']}", token)
    except Exception:
        return
    for a in fresh.get("assets", []):
        if a.get("name") == asset_name:
            del_url = f"https://api.github.com/repos/{REPO}/releases/assets/{a['id']}"
            req = urllib.request.Request(
                del_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "6mChanger-Publisher/1.0",
                },
                method="DELETE",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as dr:
                    dr.read()
                print(f"[gh] Cleaned up partial/old asset {asset_name}", flush=True)
            except Exception:
                pass


def upload_release(out_dir: Path, token: str) -> None:
    if not out_dir.is_dir():
        raise SystemExit(f"Release directory not found: {out_dir}")

    rel = _get_or_create_release(token)
    upload_base = rel["upload_url"].split("{")[0]
    existing_assets = {a["name"]: a for a in rel.get("assets", [])}

    # Upload smallest assets first so auth/speed verify quickly before large zips.
    assets = sorted((p for p in out_dir.iterdir() if p.is_file()), key=lambda p: p.stat().st_size)

    for asset in assets:
        local_size = asset.stat().st_size
        existing = existing_assets.get(asset.name)
        if existing is not None:
            if existing.get("size") == local_size and existing.get("state") == "uploaded":
                print(f"[gh] Skipping {asset.name} (already uploaded, {local_size} bytes)", flush=True)
                continue
            _delete_asset_by_name(rel, asset.name, token)

        print(f"[gh] Uploading {asset.name} ({local_size/1e6:.1f} MB)...", flush=True)
        u_url = f"{upload_base}?name={urllib.parse.quote(asset.name)}"
        last_err: Exception | None = None
        for attempt in range(1, 5):
            backend_name = "gh" if attempt <= 2 else "python-openssl"
            try:
                print(f"[gh]   Attempt {attempt}/4 ({backend_name})...", flush=True)
                if attempt <= 2:
                    metrics = _upload_asset_gh(asset, token)
                else:
                    metrics = _upload_asset_python(u_url, asset, token)
                print(f"[gh] Done {asset.name} ({metrics})", flush=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"[gh] Attempt {attempt} failed for {asset.name}: {exc}", flush=True)
                if "401" in str(exc) or "403" in str(exc):
                    raise
                if attempt < 4:
                    _delete_asset_by_name(rel, asset.name, token)
                    time.sleep(8)
        if last_err is not None:
            raise last_err

    print("[gh] ALL ASSETS UPLOADED SUCCESSFULLY!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "release_out" / TAG)
    ap.add_argument("--base-url", type=str, default=f"https://github.com/{REPO}/releases/download/{TAG}")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing --out-dir without re-zipping")
    ap.add_argument("--core-only", action="store_true", help="Build only setup + core zip and reuse models from --models-manifest")
    ap.add_argument("--models-manifest", type=Path, default=ROOT / "release_out" / "v1.0.0" / "manifest.json")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    if not args.skip_build:
        build_release(args.out_dir, args.base_url.rstrip("/"), core_only=args.core_only, models_manifest=args.models_manifest)
    else:
        print(f"[skip-build] Using existing {args.out_dir}", flush=True)

    if args.upload:
        tok = os.environ.get("GH_RELEASE_TOKEN", "").strip()
        if not tok:
            raise SystemExit("Set GH_RELEASE_TOKEN env var (Fine-grained PAT for LoLuxe/6m_changer). Your nn6me account is never touched!")
        upload_release(args.out_dir, tok)


if __name__ == "__main__":
    main()
