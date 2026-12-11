import re
import shutil
from pathlib import Path

import streamlit


def main() -> None:
    static = Path(streamlit.__file__).parent / "static"
    index = static / "index.html"
    html = index.read_text(encoding="utf-8")
    marked, titles = re.subn(r"<title>.*?</title>", "<title>Groundmark</title>", html)
    if titles != 1:
        raise RuntimeError(f"Streamlit's index.html has {titles} title elements instead of one")
    if not re.search(r'<link\b[^>]+href="\./favicon\.png"', marked):
        raise RuntimeError("Streamlit's index.html has no ./favicon.png link")
    shutil.copyfile("src/groundmark/assets/favicon.png", static / "favicon.png")
    index.write_text(marked, encoding="utf-8")


if __name__ == "__main__":
    main()
