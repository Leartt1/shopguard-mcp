"""Render terminal text (stdin) as an animated SVG terminal (stdout). Standard library only.

    python3 examples/demo.py | python3 scripts/render_terminal_svg.py > docs/demo.svg

Lines appear one after another with CSS keyframes. There are no scripts and no external fonts or images,
so GitHub renders the result inside an <img>. With `prefers-reduced-motion` everything shows at once.
"""

from __future__ import annotations

import sys
from xml.sax.saxutils import escape

TITLE = "shopguard demo"
FONT_SIZE = 13
CHAR_WIDTH = 7.9
LINE_HEIGHT = 21
PAD_X = 22
TITLE_BAR = 38
PAD_BOTTOM = 22
MIN_COLUMNS = 60
LINE_SECONDS = 0.35
PROMPT_PAUSE_SECONDS = 0.45
"""Extra pause before each `$ ` line, so the scenes read as separate steps."""
START_SECONDS = 0.4

ERROR_MARKERS = ("401", "login_required", "No order")

CSS_TEMPLATE = """
  .bg {{ fill: #0d1117; }}
  .bar {{ fill: #161b22; }}
  .t {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "DejaVu Sans Mono", monospace; \
font-size: {font}px; white-space: pre; }}
  .title {{ fill: #8b949e; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; \
font-size: 12px; }}
  .prompt {{ fill: #7ee787; }}
  .error {{ fill: #e3b341; }}
  .out {{ fill: #c9d1d9; }}
  .l {{ opacity: 0; animation: show 0.12s ease-out both; }}
  @keyframes show {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
  @media (prefers-reduced-motion: reduce) {{ .l {{ opacity: 1; animation: none; }} }}
"""


def line_class(line: str) -> str:
    if line.startswith("$ "):
        return "prompt"
    if any(marker in line for marker in ERROR_MARKERS):
        return "error"
    return "out"


def render(text: str) -> str:
    lines = text.expandtabs(4).splitlines()
    columns = max([MIN_COLUMNS, *(len(line) for line in lines)])
    width = round(PAD_X * 2 + columns * CHAR_WIDTH)
    height = TITLE_BAR + LINE_HEIGHT * len(lines) + PAD_BOTTOM

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(TITLE)}">',
        f"<title>{escape(TITLE)}</title>",
        f"<style>{CSS_TEMPLATE.format(font=FONT_SIZE)}</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="10"/>',
        f'<path class="bar" d="M0 10a10 10 0 0 1 10-10h{width - 20}a10 10 0 0 1 10 10v{TITLE_BAR - 10}H0z"/>',
        '<circle cx="20" cy="19" r="6" fill="#ff5f56"/>',
        '<circle cx="40" cy="19" r="6" fill="#ffbd2e"/>',
        '<circle cx="60" cy="19" r="6" fill="#27c93f"/>',
        f'<text class="title" x="{width / 2:.0f}" y="23" text-anchor="middle">{escape(TITLE)}</text>',
    ]
    delay = START_SECONDS
    for index, line in enumerate(lines):
        if line.startswith("$ ") and index:
            delay += PROMPT_PAUSE_SECONDS
        y = TITLE_BAR + LINE_HEIGHT * (index + 1) - 5
        parts.append(
            f'<text class="t l {line_class(line)}" x="{PAD_X}" y="{y}" xml:space="preserve" '
            f'style="animation-delay: {delay:.2f}s">{escape(line)}</text>'
        )
        delay += LINE_SECONDS
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    sys.stdout.write(render(sys.stdin.read()))


if __name__ == "__main__":
    main()
