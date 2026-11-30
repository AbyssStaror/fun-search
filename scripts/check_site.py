"""Check relative links, assets, and fragments in a built Pages site."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.anchors = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value is None:
                continue
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)
            if key in {"href", "src"}:
                self.links.add(value)


def check_site(root, site_url):
    site = urlsplit(site_url)
    html = {path: Page(path) for path in root.rglob("*.html")}
    failures = []
    checked = 0

    for path in sorted(html):
        relative = path.relative_to(root).as_posix()
        source = urljoin(site_url, relative.removesuffix("index.html"))
        for value in sorted(html[path].links):
            target = urlsplit(urljoin(source, value))
            if (target.scheme, target.netloc) != (site.scheme, site.netloc):
                continue
            checked += 1
            if not target.path.startswith(site.path):
                failures.append(f"{relative}: {value} points outside {site.path}")
                continue
            file = root / unquote(target.path.removeprefix(site.path))
            if file.is_dir():
                file /= "index.html"
            if not file.is_file():
                failures.append(f"{relative}: {value} points to a missing file")
            elif target.fragment and file in html and unquote(target.fragment) not in html[file].anchors:
                failures.append(f"{relative}: {value} points to a missing fragment")

    for name in (
        "index.html",
        "course/index.html",
        "assets/vendor/mathjax/tex-chtml.js",
        "assets/vendor/mermaid/mermaid.esm.min.mjs",
        "assets/data/catalog.json",
        "resources/travel-search.ipynb",
    ):
        if not (root / name).is_file():
            failures.append(f"Missing build output: {name}")

    search_index = root / "search/search_index.json"
    if search_index.is_file():
        locations = {doc["location"] for doc in json.loads(search_index.read_text(encoding="utf-8"))["docs"]}
        for day in range(1, 37):
            if f"course/day-{day:02d}/" not in locations:
                failures.append(f"Search index is missing Day {day}")
    else:
        failures.append("Missing build output: search/search_index.json")

    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Checked {checked} internal URLs across {len(html)} HTML pages and all 36 search entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("site"))
    parser.add_argument("--site-url", default="https://abyssstaror.github.io/fun-search/")
    args = parser.parse_args()
    check_site(args.dir.resolve(), args.site_url.rstrip("/") + "/")
