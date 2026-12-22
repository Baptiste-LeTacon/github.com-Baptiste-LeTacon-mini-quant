"""Inject the study results into the HTML template: studies/results/lab.json -> docs/index.html.

Usage:
    python studies/build_report.py

The page is one self-contained file, so it can be opened locally or served by GitHub Pages.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
OUTPUT = HERE.parent / "docs" / "index.html"


def main() -> None:
    results = json.loads((HERE / "results" / "lab.json").read_text(encoding="utf-8"))
    # "</" would end the <script> element that holds the data.
    data = json.dumps(results, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    template = (HERE / "report_template.html").read_text(encoding="utf-8")
    OUTPUT.write_text(template.replace("/*DATA*/", data), encoding="utf-8")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
