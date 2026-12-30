#!/usr/bin/env python3
"""
update_stats_card.py
Fetches live download counts from Hugging Face (GGUF + BF16) and Ollama,
updates docs/ollama_badge.json, and generates a clean SVG stats card at
docs/downloads_card.svg for the GitHub README.
"""

import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def fetch_text(url: str, retries: int = 3) -> str:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def fetch_hf_downloads(repo_id: str) -> tuple[int, int]:
    data = json.loads(fetch_text(f"https://huggingface.co/api/models/{repo_id}?expand=downloadsAllTime"))
    dl = int(data.get("downloadsAllTime") or data.get("downloads") or 0)
    meta = json.loads(fetch_text(f"https://huggingface.co/api/models/{repo_id}"))
    likes = int(meta.get("likes") or 0)
    return dl, likes


def parse_compact_int(s: str) -> int:
    s = s.strip().replace(",", "").upper()
    mult = 1
    if s.endswith("K"):
        mult, s = 1_000, s[:-1]
    elif s.endswith("M"):
        mult, s = 1_000_000, s[:-1]
    return int(round(float(s) * mult))


def fetch_ollama_downloads(slug: str) -> tuple[int, str]:
    html = fetch_text(f"https://ollama.com/{slug}")
    m = re.search(r"<span[^>]*>\s*([\d.,]+[KMBkmb]?)\s*</span>\s*<span[^>]*>&nbsp;Downloads</span>", html)
    if not m:
        raise RuntimeError("Could not parse Ollama download count")
    raw = m.group(1).strip()
    return parse_compact_int(raw), raw


def render_svg(gguf_dl: int, bf16_dl: int, ollama_dl: int, total_likes: int) -> str:
    total = gguf_dl + bf16_dl + ollama_dl
    max_val = max(gguf_dl, bf16_dl, ollama_dl, 1)
    bar_max_w = 340

    rows = [
        ("Hugging Face · GGUF (Q4_K_M)", gguf_dl, "#F59E0B", 48),
        ("Ollama Registry · Q4_K_M", ollama_dl, "#10B981", 92),
        ("Hugging Face · BF16 (Full)", bf16_dl, "#3B82F6", 136),
    ]

    bar_svg = []
    for label, val, color, y in rows:
        pct = (val / total * 100.0) if total > 0 else 0.0
        w = max(8, int(round((val / max_val) * bar_max_w)))
        bar_svg.append(
            f"""  <text x="270" y="{y - 8}" fill="#C9D1D9" font-size="12.5" font-weight="600">{label}</text>
  <text x="776" y="{y - 8}" fill="#E6EDF3" font-size="12.5" font-weight="700" text-anchor="end">{val:,} <tspan fill="#8B949E" font-weight="400">({pct:.1f}%)</tspan></text>
  <rect x="270" y="{y}" width="{bar_max_w + 166}" height="8" rx="4" fill="#21262D"/>
  <rect x="270" y="{y}" width="{int(round((val / max_val) * (bar_max_w + 166)))}" height="8" rx="4" fill="{color}"/>"""
        )

    updated = datetime.now(timezone.utc).strftime("%b %d, %Y")
    bars_block = "\n".join(bar_svg)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="820" height="178" viewBox="0 0 820 178" role="img" aria-label="Muse Glimmer 1.5 Abliterated Downloads Overview">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0D1117"/>
      <stop offset="100%" stop-color="#161B22"/>
    </linearGradient>
    <style>
      text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
    </style>
  </defs>

  <rect x="1" y="1" width="818" height="176" rx="12" fill="url(#bg)" stroke="#30363D" stroke-width="1.2"/>

  <!-- Left KPI Column -->
  <text x="32" y="42" fill="#8B949E" font-size="11.5" font-weight="600" letter-spacing="1.1">TOTAL MODEL DOWNLOADS</text>
  <text x="32" y="92" fill="#F0F6FC" font-size="42" font-weight="800">{total:,}</text>
  <text x="32" y="118" fill="#8B949E" font-size="12">Across Hugging Face &amp; Ollama</text>

  <rect x="32" y="134" width="112" height="22" rx="11" fill="#21262D" stroke="#30363D" stroke-width="1"/>
  <text x="88" y="149" fill="#C9D1D9" font-size="11" font-weight="600" text-anchor="middle">HF Likes: {total_likes}</text>

  <text x="156" y="149" fill="#6E7681" font-size="10.5">Updated {updated}</text>

  <!-- Vertical Divider -->
  <line x1="242" y1="26" x2="242" y2="152" stroke="#21262D" stroke-width="1.5"/>

  <!-- Right Breakdown Bars -->
{bars_block}
</svg>
"""


def main() -> None:
    gguf_dl, gguf_likes = fetch_hf_downloads("zrypton/Muse-Glimmer-30B-abliterated-GGUF")
    bf16_dl, bf16_likes = fetch_hf_downloads("zrypton/Muse-Glimmer-30B-abliterated")
    ollama_dl, ollama_raw = fetch_ollama_downloads("zrypton/muse-glimmer-30b-abliterated")

    docs = Path("docs")
    docs.mkdir(parents=True, exist_ok=True)

    badge = {
        "schemaVersion": 1,
        "label": "Ollama Downloads",
        "message": ollama_raw,
        "color": "10B981",
    }
    (docs / "ollama_badge.json").write_text(json.dumps(badge, indent=2) + "\n", encoding="utf-8")

    svg = render_svg(gguf_dl, bf16_dl, ollama_dl, gguf_likes + bf16_likes)
    (docs / "downloads_card.svg").write_text(svg, encoding="utf-8")

    print(
        f"Updated stats -> Total: {gguf_dl + bf16_dl + ollama_dl:,} "
        f"(GGUF: {gguf_dl:,}, Ollama: {ollama_dl:,}, BF16: {bf16_dl:,}, Likes: {gguf_likes + bf16_likes})"
    )


if __name__ == "__main__":
    main()
