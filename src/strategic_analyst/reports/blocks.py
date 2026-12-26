"""
Markdown → a small tree of plain-data blocks.

The dashboard and the PDF both render this tree, so they always agree. It also means report text,
which a model wrote, reaches React and Typst as data and never as markup or code.
"""

from __future__ import annotations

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
