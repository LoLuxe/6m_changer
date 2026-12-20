"""Bundle WebView2Loader.dll and inlined setup.html (with base64 Nano Banana avatars & logo) into installer/setup.rc."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INST = ROOT / "installer"
ASSETS = INST / "assets"
GEN = INST / "generated"
GEN.mkdir(parents=True, exist_ok=True)


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    logo_uri = b64_png(ASSETS / "logo_6m.png")
    avatars = {
        "01_evelina_live": b64_png(ASSETS / "avatar_01_evelina.png"),
        "02_dasha_soft": b64_png(ASSETS / "avatar_02_dasha.png"),
        "03_polina_tender": b64_png(ASSETS / "avatar_03_polina.png"),
        "04_olyasha_natural": b64_png(ASSETS / "avatar_04_olyasha.png"),
        "05_eva_playful": b64_png(ASSETS / "avatar_05_eva.png"),
    }

    html = (INST / "ui" / "setup.html").read_text(encoding="utf-8")
    html = html.replace("__LOGO_URI__", logo_uri)
    html = html.replace("__AVATARS_JSON__", json.dumps(avatars))
    out_html = GEN / "setup_bundle.html"
    out_html.write_text(html, encoding="utf-8")

    rc = f'''101 ICON "../resources/app.ico"
201 RCDATA "../dist/WebView2Loader.dll"
202 RCDATA "generated/setup_bundle.html"
'''
    (INST / "setup.rc").write_text(rc, encoding="utf-8")
    print(f"Generated {out_html.relative_to(ROOT)} ({out_html.stat().st_size // 1024} KB) and installer/setup.rc")


if __name__ == "__main__":
    main()
