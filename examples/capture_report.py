"""Capture the offline report. Run after portfolio.py with Playwright installed."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def capture(report: Path, output: Path, executable: str | None = None) -> None:
    """Save each view as a 1920 px PNG and print a three-page PDF."""
    output.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        page = browser.new_page(
            viewport={"width": 1280, "height": 820}, device_scale_factor=1.5
        )
        page.set_content(report.read_text(encoding="utf-8"))
        for name in ("Workflow", "Comparison", "Evaluation"):
            page.get_by_role("button", name=name).click()
            page.mouse.move(0, 0)
            page.screenshot(path=output / f"{name.lower()}.png", full_page=True)
        page.evaluate("""() => {
            const main = document.querySelector("main");
            const sections = [...main.querySelectorAll("section")];
            sections.forEach((_, index) => {
                const slide = main.cloneNode(true);
                slide.querySelectorAll("section").forEach((s,i) => s.hidden = i !== index);
                slide.querySelectorAll("button").forEach((b,i) => b.setAttribute("aria-pressed", i === index));
                document.body.appendChild(slide);
            });
            main.remove();
        }""")
        page.add_style_tag(
            content="@page{size:1280px 840px;margin:0} main+main{break-before:page}"
        )
        page.pdf(
            path=output / "bayaml-iris.pdf",
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("bayaml-report.html"))
    parser.add_argument("--output", type=Path, default=Path("portfolio"))
    parser.add_argument(
        "--chromium", help="Optional path to a local Chromium executable"
    )
    args = parser.parse_args()
    capture(args.report, args.output, args.chromium)
