#!/usr/bin/env python3
"""
Build the GitHub Pages gallery from the plots and manifest_<group>.json files:

    <site>/index.html, <site>/<group>/<product>.png

Groups whose job failed have no manifest and are listed as not available for this run.

Usage:
    python build_site.py [--plots plots] [--site site]
"""

import argparse
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import config

SECTIONS = [
    ("A", "A. Surface weather and extreme weather"),
    ("B", "B. Atmospheric instability and moisture"),
    ("C", "C. Synoptic circulation"),
    ("combined", "Combined synoptic maps"),
]
GROUP_NAMES = {
    "precip": "Precipitation", "temp": "Temperature (mean, max, min)", "wind10": "10 m wind and gusts",
    "utci": "UTCI", "instab": "CAPE and TCWV", "msl": "Mean sea level pressure", "pl850": "850 hPa",
    "pl500": "500 hPa", "plupper": f"{config.UPPER_LEVEL} hPa", "combined": "Combined maps",
}
NOT_IN_OPEN_DATA = [
    "CIN: not offered by ECMWF open data.",
    "Extreme Weather Index (DWD example): to be integrated at a later stage.",
]

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1b1f24;background:#f6f7f9}
header{background:#14324a;color:#fff;padding:18px 28px}
header h1{margin:0;font-size:22px} header p{margin:4px 0 0;opacity:.85;font-size:14px}
main{padding:12px 28px 40px;max-width:1500px}
nav a{margin-right:14px;color:#14324a;font-weight:600;text-decoration:none}
h2{margin-top:34px;border-bottom:2px solid #14324a;padding-bottom:4px}
h3{margin:22px 0 8px;font-size:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.card{background:#fff;border:1px solid #dde1e6;border-radius:6px;padding:8px}
.card img{width:100%;height:auto;display:block;border-radius:3px}
.card p{margin:6px 2px 0;font-size:13px;line-height:1.3}
.tag{display:inline-block;background:#c0392b;color:#fff;font-size:11px;padding:1px 6px;border-radius:3px;margin-left:4px}
.note{background:#fff8e1;border:1px solid #f0d58c;padding:10px 14px;border-radius:6px;font-size:14px}
.missing{color:#8a1c1c;font-size:14px}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plots", default=config.PLOTS_DIR)
    p.add_argument("--site", default="site")
    args = p.parse_args()
    plots, site = Path(args.plots), Path(args.site)
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)

    manifests = {}
    for m in sorted(plots.glob("manifest_*.json")):
        d = json.loads(m.read_text())
        manifests[d["group"]] = d
    inits = sorted({d["init"] for d in manifests.values()})
    synthetic = any(pl.get("synthetic") for d in manifests.values() for pl in d["plots"])

    body = []
    body.append("<nav>" + "".join(f'<a href="#{s}">{html.escape(t)}</a>' for s, t in SECTIONS) + "</nav>")
    if synthetic:
        body.append('<p class="note"><b>Climatology:</b> anomalies, percentile probabilities and EFI/SOT use a '
                    '<b>synthetic placeholder climatology</b> (marked <span class="tag">synthetic</span>) until the '
                    '0.4° climatology is added. They show that the products work, not real anomalies.</p>')
    missing_groups = [g for g in list(config.GROUPS) + ["combined"] if g not in manifests]
    if missing_groups:
        body.append('<p class="missing">Not available for this run: '
                    + ", ".join(html.escape(GROUP_NAMES.get(g, g)) for g in missing_groups) + "</p>")

    for sec, title in SECTIONS:
        body.append(f'<h2 id="{sec}">{html.escape(title)}</h2>')
        any_plot = False
        for group, d in manifests.items():
            items = [pl for pl in d["plots"] if pl["section"] == sec]
            if not items:
                continue
            any_plot = True
            body.append(f"<h3>{html.escape(GROUP_NAMES.get(group, group))}</h3><div class='grid'>")
            for pl in items:
                src = plots / pl["file"]
                dst = site / pl["file"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.exists():
                    shutil.copy2(src, dst)
                tag = '<span class="tag">synthetic</span>' if pl.get("synthetic") else ""
                body.append(f'<div class="card"><a href="{html.escape(pl["file"])}"><img loading="lazy" '
                            f'src="{html.escape(pl["file"])}" alt="{html.escape(pl["title"])}"></a>'
                            f'<p>{html.escape(pl["title"])}{tag}</p></div>')
            body.append("</div>")
            for miss in d.get("missing", []):
                body.append(f'<p class="missing">{html.escape(miss["title"])}: not drawn, missing '
                            f'{html.escape(", ".join(miss["missing"]))}</p>')
        if not any_plot:
            body.append('<p class="missing">No plots in this section for this run.</p>')
        if sec == "B":
            body.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in NOT_IN_OPEN_DATA) + "</ul>")

    now = datetime.now(timezone.utc)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Southern Africa medium-range forecast (ECMWF 0.1°)</title><style>{CSS}</style></head>
<body><header><h1>Southern Africa medium-range forecast: ECMWF IFS 0.1°</h1>
<p>Run {html.escape(", ".join(inits) or "n/a")} UTC · 5°–35° S, 0°–60° E · 15 days · 51 members
(deterministic + 50 ensemble) · page built {now:%Y-%m-%d %H:%M} UTC</p></header>
<main>{"".join(body)}
<p style="margin-top:40px;font-size:12px;color:#555">Data: ECMWF open data (CC-BY-4.0). Each map shows days 1–15;
days are UTC, day d covers forecast hours 24(d−1) to 24d.</p></main></body></html>
"""
    (site / "index.html").write_text(page, encoding="utf-8")
    (site / ".nojekyll").write_text("")
    print(f"wrote {site / 'index.html'} ({sum(len(d['plots']) for d in manifests.values())} plots)")


if __name__ == "__main__":
    main()
