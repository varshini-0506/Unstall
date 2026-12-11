"""Block tracker: split an Anthropic-style conversation into labelled, sized blocks.

A *block* is one content item of the prompt (a tool result, a tool call, a piece of model text,
a user message ...). Blocks carry what the planner needs: size, position (implicit: list order),
arrival request, type, a supersession key and textual fingerprints used to detect later references.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

CHARS_PER_TOKEN = 3.6

READ_TOOLS = {"Read", "read_file", "View", "cat", "NotebookRead"}
WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "str_replace_editor", "apply_patch"}
SEARCH_TOOLS = {"Grep", "Glob", "LS", "Search", "find"}
SHELL_TOOLS = {"Bash", "PowerShell", "shell", "exec_command", "run_command"}
WEB_TOOLS = {"WebSearch", "WebFetch"}


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN + 0.5)) if text else 0


def tool_family(name: str) -> str:
    if name in READ_TOOLS:
        return "read"
    if name in WRITE_TOOLS:
        return "write"
    if name in SEARCH_TOOLS:
        return "search"
    if name in SHELL_TOOLS:
        return "shell"
    if name in WEB_TOOLS:
        return "web"
    if name.startswith("mcp__"):
        return "mcp"
    return "other"


_WS = re.compile(r"\s+")


def _norm_cmd(cmd: str) -> str:
    return _WS.sub(" ", cmd.strip())


def _path_of(inp: dict) -> str | None:
    for k in ("file_path", "path", "notebook_path", "filename"):
        v = inp.get(k)
        if isinstance(v, str):
            return v.replace("\\", "/").lower()
    return None


def tool_keys(name: str, inp: dict) -> tuple[str | None, str | None]:
    """Return (content_key, writes_key).

    content_key identifies what a tool *result* shows, so a later result with the same key
    supersedes it. writes_key marks a tool call that modifies that content, which makes earlier
    results with the same content key stale.
    """
    fam = tool_family(name)
    inp = inp if isinstance(inp, dict) else {}
    if fam == "read":
        p = _path_of(inp)
        return (f"file:{p}" if p else None), None
    if fam == "write":
        p = _path_of(inp)
        return None, (f"file:{p}" if p else None)
    if fam == "shell":
        cmd = inp.get("command") or inp.get("cmd")
        if isinstance(cmd, list):
            cmd = " ".join(map(str, cmd))
        return (f"cmd:{_norm_cmd(cmd)}" if isinstance(cmd, str) and cmd.strip() else None), None
    if fam in ("search", "web", "mcp", "other"):
        try:
            return f"{name}:{json.dumps(inp, sort_keys=True)[:500]}", None
        except (TypeError, ValueError):
            return None, None
    return None, None


_FP_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]{7,}|\d{5,}")
_COMMON = set("""
function return import include default between because without something anything everything
however available following parameters according response information directory successfully
undefined true false null none string number object boolean the_end""".split())


def fingerprints(text: str, limit: int = 60) -> frozenset[str]:
    """Distinctive long tokens of a block: used to detect that a later turn referenced it."""
    if not text:
        return frozenset()
    seen: dict[str, None] = {}
    for m in _FP_WORD.finditer(text):
        w = m.group(0).strip(".:/-")
        if len(w) < 8 or w.lower() in _COMMON:
            continue
        seen.setdefault(w, None)
        if len(seen) >= limit * 4:
            break
    words = list(seen)
    if len(words) > limit:  # keep an even sample across the block, not just its head
        step = len(words) / limit
        words = [words[int(i * step)] for i in range(limit)]
    return frozenset(words)


@dataclass
class Block:
    id: str
    kind: str                 # system|tools|user_text|assistant_text|thinking|tool_use|tool_result|image|other
    tokens: int
    arrive: int               # index of the first request whose prompt contains this block
    chars: int = 0
    tool_name: str | None = None
    tool_use_id: str | None = None
    family: str | None = None
    content_key: str | None = None
    writes_key: str | None = None
    fp: frozenset = field(default_factory=frozenset)       # fingerprints of this block's content
    refs_text: str = ""       # text that may reference earlier blocks (model text, tool inputs)
    is_error: bool = False

    @property
    def removable(self) -> bool:
        return self.kind == "tool_result"


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                if c.get("type") == "text":
                    parts.append(c.get("text", ""))
                elif c.get("type") == "image":
                    parts.append("[image]")
                else:
                    parts.append(json.dumps(c)[:2000])
            else:
                parts.append(str(c))
        return "\n".join(parts)
    return str(content)


def content_hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def blocks_from_content(role: str, content: Any, arrive: int, id_prefix: str,
                        tool_index: dict[str, Block]) -> list[Block]:
    """Turn one message's content into blocks. tool_index maps tool_use_id -> tool_use Block."""
    out: list[Block] = []
    items = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
    for i, c in enumerate(items):
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        bid = f"{id_prefix}.{i}"
        if t == "text":
            txt = c.get("text", "")
            kind = "assistant_text" if role == "assistant" else "user_text"
            out.append(Block(bid, kind, est_tokens(txt), arrive, len(txt),
                             refs_text=txt if role == "assistant" else "", fp=fingerprints(txt)))
        elif t in ("thinking", "redacted_thinking"):
            txt = c.get("thinking", "") or c.get("data", "")
            out.append(Block(bid, "thinking", est_tokens(txt), arrive, len(txt), refs_text=txt))
        elif t in ("tool_use", "server_tool_use"):
            name = c.get("name", "?")
            inp = c.get("input", {})
            s = json.dumps(inp, ensure_ascii=False)
            ck, wk = tool_keys(name, inp)
            b = Block(c.get("id") or bid, "tool_use", est_tokens(s) + 8, arrive, len(s), tool_name=name,
                      tool_use_id=c.get("id"), family=tool_family(name), content_key=ck,
                      writes_key=wk, refs_text=s)
            tool_index[b.tool_use_id or bid] = b
            out.append(b)
        elif t in ("tool_result", "web_search_tool_result", "web_fetch_tool_result"):
            tuid = c.get("tool_use_id")
            txt = _text_of(c.get("content"))
            tu = tool_index.get(tuid)
            out.append(Block(f"res:{tuid}" if tuid else bid, "tool_result", est_tokens(txt) + 6, arrive,
                             len(txt), tool_name=tu.tool_name if tu else None, tool_use_id=tuid,
                             family=tu.family if tu else "other",
                             content_key=tu.content_key if tu else None,
                             fp=fingerprints(txt), is_error=bool(c.get("is_error"))))
        elif t == "image":
            out.append(Block(bid, "image", 1500, arrive, 0))
        else:
            s = json.dumps(c)[:4000]
            out.append(Block(bid, "other", est_tokens(s), arrive, len(s)))
    return out


def iter_reference_texts(blocks: Iterable[Block]) -> Iterable[tuple[int, str]]:
    for b in blocks:
        if b.refs_text:
            yield b.arrive, b.refs_text
