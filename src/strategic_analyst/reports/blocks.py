"""
Markdown → a small tree of plain-data blocks.

The dashboard and the PDF both render this tree, so they always agree. It also means report text,
which a model wrote, reaches React and Typst as data and never as markup or code.
"""

from __future__ import annotations

import re
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

Node = dict[str, Any]

_md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
_CONTAINERS = {
    "paragraph_open": "paragraph",
    "blockquote_open": "quote",
    "list_item_open": "item",
}
_INLINE = {"strong_open": "strong", "em_open": "emph", "s_open": "strike"}


def parse(markdown: str) -> list[Node]:
    return _blocks(iter(_md.parse(markdown)), until=None)


def _blocks(tokens: Any, until: str | None) -> list[Node]:
    out: list[Node] = []
    for t in tokens:
        if t.type == until:
            break
        if t.type == "heading_open":
            inline = next(tokens)
            next(tokens)
            out.append({"type": "heading", "level": int(t.tag[1]), "children": _inline(inline)})
        elif t.type in _CONTAINERS:
            kind = _CONTAINERS[t.type]
            out.append({"type": kind, "children": _blocks(tokens, t.type.replace("_open", "_close"))})
        elif t.type in ("bullet_list_open", "ordered_list_open"):
            out.append(
                {
                    "type": "list",
                    "ordered": t.type.startswith("ordered"),
                    "start": int(t.attrGet("start") or 1),
                    "items": [i["children"] for i in _blocks(tokens, t.type.replace("_open", "_close"))],
                }
            )
        elif t.type == "inline":
            out.extend(_inline(t))
        elif t.type in ("fence", "code_block"):
            out.append({"type": "code", "text": t.content.rstrip("\n")})
        elif t.type == "hr":
            out.append({"type": "rule"})
        elif t.type == "table_open":
            out.append(_table(tokens))
    return out


def _table(tokens: Any) -> Node:
    rows: list[list[list[Node]]] = []
    align: list[str] = []
    for t in tokens:
        if t.type == "table_close":
            break
        if t.type == "tr_open":
            rows.append([])
        elif t.type in ("th_open", "td_open"):
            if t.type == "th_open":
                style = str(t.attrGet("style") or "")
                align.append(style.removeprefix("text-align:") or "left")
            rows[-1].append(_inline(next(tokens)))
    return {"type": "table", "align": align, "head": rows[0], "rows": rows[1:]}


def _inline(token: Token) -> list[Node]:
    stack: list[list[Node]] = [[]]
    for t in token.children or []:
        if t.type == "text":
            if t.content:
                stack[-1].append({"type": "text", "text": t.content})
        elif t.type == "code_inline":
            stack[-1].append({"type": "codespan", "text": t.content})
        elif t.type == "softbreak":
            stack[-1].append({"type": "text", "text": " "})
        elif t.type == "hardbreak":
            stack[-1].append({"type": "break"})
        elif t.type == "image":
            stack[-1].append({"type": "text", "text": t.content})
        elif t.type == "link_open":
            href = str(t.attrGet("href") or "")
            node: Node = {
                "type": "link",
                "href": href if href.startswith(("https://", "http://", "mailto:")) else "",
            }
            stack[-1].append(node)
            stack.append(node.setdefault("children", []))
        elif t.type in _INLINE:
            node = {"type": _INLINE[t.type]}
            stack[-1].append(node)
            stack.append(node.setdefault("children", []))
        elif t.type.endswith("_close"):
            stack.pop()
    return stack[0]


def plain_text(nodes: list[Node]) -> str:
    return "".join(n.get("text", "") or plain_text(n.get("children", [])) for n in nodes)


def split_report(markdown: str) -> tuple[str, list[Node]]:
    """(title, body blocks). The title is the first level-1 heading, removed from the body."""
    blocks = parse(markdown)
    if blocks and blocks[0]["type"] == "heading" and blocks[0]["level"] == 1:
        return plain_text(blocks[0]["children"]), blocks[1:]
    return "", blocks


def split_sources(blocks: list[Node]) -> tuple[list[Node], list[str]]:
    """(blocks without the closing Sources section, the source names in order)."""
    for i, block in enumerate(blocks):
        rest = blocks[i + 1 :]
        if (
            block["type"] == "heading"
            and plain_text(block["children"]).strip().casefold() == "sources"
            and [b["type"] for b in rest] == ["list"]
        ):
            return blocks[:i], [plain_text(item).strip() for item in rest[0]["items"]]
    return blocks, []


def link_citations(node: Any, count: int) -> Any:
    """A copy in which [2] in running text links to source 2, for the dashboard."""
    if isinstance(node, list):
        out: list[Any] = []
        for child in node:
            if isinstance(child, dict) and child.get("type") == "text":
                out.extend(_cited(child["text"], count))
            else:
                out.append(link_citations(child, count))
        return out
    if isinstance(node, dict):
        return {k: link_citations(v, count) if isinstance(v, list | dict) else v for k, v in node.items()}
    return node


def _cited(text: str, count: int) -> list[Node]:
    parts = re.split(r"\[(\d{1,3})\]", text)
    out: list[Node] = []
    for i, part in enumerate(parts):
        if i % 2 and 1 <= int(part) <= count:
            out.append(
                {"type": "link", "href": f"#source-{part}", "children": [{"type": "text", "text": part}]}
            )
        elif i % 2:
            out.append({"type": "text", "text": f"[{part}]"})
        elif part:
            out.append({"type": "text", "text": part})
    return out
