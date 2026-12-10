"""Adapt headings, figures, and references in verbatim Markdown exports."""

from html import escape
import json
import math
from pathlib import Path
import re
from textwrap import indent
from xml.etree import ElementTree

from mkdocs.exceptions import PluginError


FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)\n(.*?)^ {0,3}\1[ \t]*(?=\n|$)", re.M | re.S)
CHART = re.compile(r"^\ue200genui\ue202([^\r\n]+)\ue201$", re.M)
MARKER = re.compile(r"\ue200(cite|url|image_group)\ue202([^\ue201]+)\ue201")
SECTION = re.compile(FENCE.pattern + r"|^(?P<level>#{1,6}) (?P<heading>[^\n]+)$", re.M | re.S)
WIDGET_VALUE = re.compile(r"^# ([0-9][0-9.,×% ]*(?:ms)?|%|Loss = [0-9.]+)$", re.M)
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
SVG_TAGS = {SVG_NAMESPACE + name for name in ("svg", "line", "path", "rect", "text")}
SVG_ATTRIBUTES = {
    "viewBox", "width", "height", "d", "fill", "fill-opacity", "stroke",
    "stroke-opacity", "stroke-width", "stroke-dasharray", "x", "y", "rx",
    "x1", "y1", "x2", "y2", "font-size", "font-weight", "text-anchor",
}
SVG_COLOR = re.compile(r"(?:none|currentColor|#[0-9a-fA-F]{3,8})")
CHAT_LABS = {
    "attribution-window": ("归因窗口模拟器", "这是去重前的模拟结果。"),
    "attribution-metrics": ("归因口径与离线指标实验", "切换归因口径，模型分数完全不变"),
    "slot-retrieval": ("抽槽结果 → 业务召回模拟器", "调整预算和快通约束，观察抽槽结果如何直接改变候选集合。"),
    "slot-latency": ("LLM 抽槽延迟计算器", "简化的串行延迟估算。"),
    "slot-cache": ("Query 抽槽缓存收益模拟", "平均延迟的下降不代表 P99 同比例下降"),
}
LAB_PLACEHOLDERS = ("Current selection unavailable.", "当前值不可用。")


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
        labels = [str(point[chart["xKey"]]) for point in chart["data"]]
        scores = [float(point[series["dataKey"]]) for point in chart["data"]]
        if chart["chartType"] == "bar" and scores and not any(scores):
            description = chart.get("meta", {}).get("description")
            if description:
                return description + "\n\n" + "\n".join(
                    f"- {label}（{series['label']}）" for label in labels
                )
        if chart["chartType"] != "line":
            return match[0]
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


def render_marker(match, references):
    kind, data = match.groups()
    if kind == "image_group":
        return ""
    if kind == "url":
        label, _, citation_id = data.partition("\ue202")
        source = references.get(citation_id)
        return f"[{label}]({source[1]})" if source else label

    sources = dict.fromkeys(
        references[citation_id]
        for citation_id in data.split("\ue202")
        if citation_id in references
    )
    return "".join(f" [{title}]({url})" for title, url in sources)


def fold_sections(markdown, optional, level):
    sections = [
        match for match in SECTION.finditer(markdown)
        if match["level"] and len(match["level"]) <= level
    ]
    parts = []
    start = 0
    for index, section in enumerate(sections):
        label = optional.get(section["heading"])
        if not label:
            continue
        end = sections[index + 1].start() if index + 1 < len(sections) else len(markdown)
        body = markdown[section.end():end].strip("\n")
        parts.append(markdown[start:section.end()])
        parts.append(f'\n\n??? note "{label}"\n{indent(body, "    ")}\n\n')
        start = end
    parts.append(markdown[start:])
    return "".join(parts)


def render_labs(markdown, labs, partials):
    for lab in labs:
        title, following = CHAT_LABS[lab]
        heading = re.search(rf"^(?P<level>#{{2,4}}) {re.escape(title)}\n\n", markdown, re.M)
        if not heading:
            raise PluginError(f"Could not locate the original heading for {lab}")
        before = markdown[:heading.start()]
        remainder = markdown[heading.end():]
        placeholder, description, after = remainder.partition(following)
        if not description or not any(marker in placeholder for marker in LAB_PLACEHOLDERS):
            raise PluginError(f"Could not locate the original Markdown for {lab}")
        panel = (partials / f"{lab}.html").read_text(encoding="utf-8").strip()
        markdown = f"{before}{heading['level']} {title} {{ #{lab} }}\n\n{panel}\n\n{description}{after}"
    return markdown


def render_attribution_flows(markdown, partials):
    before, start, remainder = markdown.partition("\n\n**直接行为链归因**\n\n")
    old_flows, end, after = remainder.partition("\n\n两类归因信号存在以下差异：")
    if not start or not end or "**间接关联归因**" not in old_flows:
        raise PluginError("Could not locate the attribution flows in the original Markdown")
    flows = (partials / "attribution-flows.html").read_text(encoding="utf-8").strip()
    return f"{before}\n\n{flows}{end}{after}"


def on_page_markdown(markdown, page, config, files):
    if not page.meta.get("chat_markdown"):
        return markdown

    supplement = page.meta.get("supplement_of") is not None
    add_title = supplement and not markdown.lstrip().startswith("# ")
    partials = Path(config.theme.custom_dir) / "partials"
    if page.meta.get("chat_attribution_flows"):
        markdown = render_attribution_flows(markdown, partials)
    labs = page.meta.get("chat_labs")
    if labs:
        markdown = render_labs(markdown, labs, partials)
    references = {
        citation_id: (source["title"], source["url"])
        for source in page.meta.get("chat_references", ())
        for citation_id in source["ids"]
    }

    def format_prose(prose):
        prose = WIDGET_VALUE.sub(r"**\1**", prose)
        if add_title:
            prose = re.sub(r"^(#{1,5})(?= )", r"#\1", prose, flags=re.M)
        prose = MARKER.sub(lambda match: render_marker(match, references), prose)
        return CHART.sub(render_chart, prose)

    parts = [f"# {page.title} {{ .fs-chat-title }}\n\n"] if add_title else []
    start = 0
    for fence in FENCE.finditer(markdown):
        parts.append(format_prose(markdown[start:fence.start()]))
        block = fence[0]
        if fence[2].strip() == "svg":
            block = render_svg(fence[3]) or block
        parts.append(block)
        start = fence.end()
    parts.append(format_prose(markdown[start:]))
    rendered = "".join(parts)
    optional = page.meta.get("chat_optional_sections")
    return fold_sections(rendered, optional, 3 if supplement else 2) if optional else rendered
