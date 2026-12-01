"""Render accessible figures and headings from verbatim Markdown exports."""

from html import escape
import json
import math
import re
from xml.etree import ElementTree


FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)\n(.*?)^ {0,3}\1[ \t]*(?=\n|$)", re.M | re.S)
CHART = re.compile(r"^\ue200genui\ue202([^\r\n]+)\ue201$", re.M)
WIDGET_VALUE = re.compile(r"^# ([0-9][0-9.,×% ]*|%|Loss = [0-9.]+)$", re.M)
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
SVG_TAGS = {SVG_NAMESPACE + name for name in ("svg", "path", "rect", "text")}
SVG_ATTRIBUTES = {
    "viewBox", "width", "height", "d", "fill", "fill-opacity", "stroke",
    "stroke-opacity", "x", "y", "rx", "font-size", "font-weight", "text-anchor",
}
SVG_COLOR = re.compile(r"(?:none|currentColor|#[0-9a-fA-F]{3,8})")


def render_svg(source):
    if "<!" in source or "<?" in source:
        return None
    try:
        root = ElementTree.fromstring(source)
    except ElementTree.ParseError:
        return None
    if root.tag != SVG_NAMESPACE + "svg":
        return None

    labels = []
    for element in root.iter():
        if element.tag not in SVG_TAGS or element.attrib.keys() - SVG_ATTRIBUTES:
            return None
        for attribute in ("fill", "stroke"):
            value = element.get(attribute)
            if value is not None and not SVG_COLOR.fullmatch(value):
                return None
        if element.tag == SVG_NAMESPACE + "text":
            labels.append("".join(element.itertext()))

    label = escape(" · ".join(labels), quote=True)
    return f'<div class="fs-diagram" role="img" aria-label="{label}">\n{source.strip()}\n</div>'


def render_chart(match):
    try:
        chart = json.loads(match[1])["charts_widget_v2"]["content"]
        (series,) = chart["series"]
        if chart["chartType"] != "line":
            return match[0]
        labels = [str(point[chart["xKey"]]) for point in chart["data"]]
        scores = [float(point[series["dataKey"]]) for point in chart["data"]]
        top = math.ceil(max(scores))
    except (KeyError, TypeError, ValueError, OverflowError):
        return match[0]

    x_axis = json.dumps(chart["xAxisLabel"], ensure_ascii=False)
    y_axis = json.dumps(series["label"], ensure_ascii=False)
    return "\n".join((
        "```mermaid",
        "xychart-beta",
        f"    title {y_axis}",
        f"    x-axis {x_axis} {json.dumps(labels)}",
        f"    y-axis {y_axis} 0 --> {top}",
        f"    line {json.dumps(scores)}",
        "```",
    ))


def on_page_markdown(markdown, page, config, files):
    if not page.meta.get("chat_markdown"):
        return markdown

    supplement = page.meta.get("supplement_of") is not None

    def format_prose(prose):
        prose = WIDGET_VALUE.sub(r"**\1**", prose)
        if supplement:
            prose = re.sub(r"^(#{1,5})(?= )", r"#\1", prose, flags=re.M)
        return CHART.sub(render_chart, prose)

    parts = [f"# {page.title} {{ .fs-chat-title }}\n\n"] if supplement else []
    start = 0
    for fence in FENCE.finditer(markdown):
        parts.append(format_prose(markdown[start:fence.start()]))
        block = fence[0]
        if fence[2].strip() == "svg":
            block = render_svg(fence[3]) or block
        parts.append(block)
        start = fence.end()
    parts.append(format_prose(markdown[start:]))
    return "".join(parts)
