#!/usr/bin/env python3
"""Build or verify `docs/calculator/index.html` from `calc_spec.py` + `template.html`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_CLI = REPO_ROOT / "src" / "zipsr_adamw" / "cli"
if str(SRC_CLI) not in sys.path:
    sys.path.insert(0, str(SRC_CLI))

from calc import (  # type: ignore[import-not-found]  # noqa: E402
    default_html_path,
    default_template_path,
    export_calibration_table,
    render_calculator_html,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or check docs/calculator/index.html sync.")
    parser.add_argument(
        "--check", action="store_true", help="Exit non-zero if HTML is out of sync."
    )
    parser.add_argument("--template", default=None, help="Override template.html path.")
    parser.add_argument("--output", default=None, help="Override output index.html path.")
    args = parser.parse_args(argv)

    tmpl_path = default_template_path() if args.template is None else Path(args.template)
    out_path = default_html_path() if args.output is None else Path(args.output)
    rendered = render_calculator_html(export_calibration_table(), template_path=tmpl_path)

    if args.check:
        if not out_path.is_file():
            print(
                f"Missing {out_path}. Run: python3 scripts/build_calculator_html.py",
                file=sys.stderr,
            )
            return 1
        actual = out_path.read_text(encoding="utf-8")
        if actual != rendered:
            print(
                f"Calculator HTML drift detected at {out_path}. Run: python3 scripts/build_calculator_html.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {out_path} matches {tmpl_path} + calc_spec.py")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote {out_path} ({len(rendered.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
