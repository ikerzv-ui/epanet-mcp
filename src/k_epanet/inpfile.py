"""Line-preserving model of an EPANET .inp file.

Edits change only the rows they touch: comments, blank lines, column alignment, section
order and everything EPANET itself would rewrite (curve types, category names, POWER
pumps...) stay exactly as the user wrote them. Validation is left to the EPANET toolkit.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

SECTION_ORDER = [
    "TITLE", "JUNCTIONS", "RESERVOIRS", "TANKS", "PIPES", "PUMPS", "VALVES", "TAGS",
    "DEMANDS", "STATUS", "PATTERNS", "CURVES", "CONTROLS", "RULES", "ENERGY", "EMITTERS",
    "LEAKAGE", "QUALITY", "SOURCES", "REACTIONS", "MIXING", "TIMES", "REPORT", "OPTIONS",
    "COORDINATES", "VERTICES", "LABELS", "BACKDROP", "END",
]
KNOWN_SECTIONS = set(SECTION_ORDER)

_TOKEN = re.compile(r'"[^"]*"|\S+')


def split_comment(line: str) -> tuple[str, str | None]:
    """Split a line into (data, comment) at the first ';' outside double quotes."""
    inq = False
    for i, ch in enumerate(line):
        if ch == '"':
            inq = not inq
        elif ch == ";" and not inq:
            return line[:i], line[i + 1:]
    return line, None


def tokenize(data: str) -> list[str]:
    return _TOKEN.findall(data)


def fmt(x) -> str:
    """Number as EPANET users write it: 150 not 150.0, 0.05 not 5e-02."""
    if isinstance(x, str):
        return x
    f = float(x)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return f"{f:.10g}"


@dataclass
class Row:
    section: "Section"
    pos: int  # index in section.lines
    tokens: list[str]
    comment: str | None

    @property
    def id(self) -> str:
        return self.tokens[0] if self.tokens else ""

    def up(self, i: int) -> str:
        return self.tokens[i].upper() if i < len(self.tokens) else ""


@dataclass
class Section:
    name: str  # upper case, without brackets
    header: str
    lines: list[str] = field(default_factory=list)

    def rows(self) -> list[Row]:
        out = []
        for i, line in enumerate(self.lines):
            data, comment = split_comment(line)
            toks = tokenize(data)
            if toks:
                out.append(Row(self, i, toks, comment))
        return out

    def comment_before(self, pos: int) -> str | None:
        """Text of a ';comment' line right above row `pos` (EPANET's curve type marker)."""
        j = pos - 1
        while j >= 0:
            data, comment = split_comment(self.lines[j])
            if data.strip():
                return None
            if comment is not None:
                return comment.strip()
            j -= 1
        return None


def _layout(old: str | None, tokens: list[str], comment: str | None) -> str:
    """Write `tokens` keeping the columns of `old` where possible."""
    if old is None:
        body = " " + "  ".join(tokens)
    else:
        data, _ = split_comment(old)
        starts = [m.start() for m in _TOKEN.finditer(data)]
        indent = data[: starts[0]] if starts else " "
        body = indent
        for i, tok in enumerate(tokens):
            if i == 0:
                body += tok
                continue
            want = starts[i] if i < len(starts) else len(body) + 2
            gap = max(want - len(body), 1 if i < len(starts) else 2)
            body += " " * gap + tok
    if comment is not None:
        body += ("  " if body.strip() else "") + ";" + comment
    return body


class InpFile:
    def __init__(self, text: str, path: Path | None = None, encoding: str = "utf-8"):
        self.path = path
        self.encoding = encoding
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.trailing_newline = text.endswith(("\n", "\r"))
        self.preamble: list[str] = []
        self.sections: list[Section] = []
        cur = None
        for line in text.splitlines():
            m = re.match(r"\s*\[([^\]]+)\]", line)
            if m:
                cur = Section(m.group(1).strip().upper(), line)
                self.sections.append(cur)
            elif cur is None:
                self.preamble.append(line)
            else:
                cur.lines.append(line)

    # --- io ---

    @classmethod
    def load(cls, path: Path) -> "InpFile":
        raw = Path(path).read_bytes()
        try:
            return cls(raw.decode("utf-8"), Path(path), "utf-8")
        except UnicodeDecodeError:
            return cls(raw.decode("latin-1"), Path(path), "latin-1")

    def text(self) -> str:
        lines = list(self.preamble)
        for s in self.sections:
            lines.append(s.header)
            lines.extend(s.lines)
        out = self.newline.join(lines)
        return out + self.newline if self.trailing_newline or not out else out

    def save(self, path: Path) -> None:
        Path(path).write_bytes(self.text().encode(self.encoding, errors="replace"))

    # --- sections ---

    def section(self, name: str) -> Section | None:
        name = name.strip("[] ").upper()
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def sections_named(self, name: str) -> list[Section]:
        name = name.strip("[] ").upper()
        return [s for s in self.sections if s.name == name]

    def ensure(self, name: str) -> Section:
        s = self.section(name)
        if s:
            return s
        name = name.strip("[] ").upper()
        s = Section(name, f"[{name}]", [])
        rank = SECTION_ORDER.index(name) if name in KNOWN_SECTIONS else len(SECTION_ORDER) - 1
        at = len(self.sections)
        for i, other in enumerate(self.sections):
            r = SECTION_ORDER.index(other.name) if other.name in KNOWN_SECTIONS else rank
            if other.name == "END" or r > rank:
                at = i
                break
        if at > 0:  # keep a blank line between sections
            prev = self.sections[at - 1]
            if not prev.lines or prev.lines[-1].strip():
                prev.lines.append("")
        s.lines.append("")
        self.sections.insert(at, s)
        return s

    def rows(self, name: str) -> list[Row]:
        out = []
        for s in self.sections_named(name):
            out.extend(s.rows())
        return out

    def find(self, name: str, ident: str, col: int = 0) -> list[Row]:
        return [r for r in self.rows(name) if len(r.tokens) > col and r.tokens[col] == ident]

    # --- row editing ---

    def set_row(self, row: Row, tokens: list[str], comment: str | None = "__keep__") -> None:
        if comment == "__keep__":
            comment = row.comment
        row.section.lines[row.pos] = _layout(row.section.lines[row.pos], tokens, comment)
        row.tokens = tokens
        row.comment = comment

    def add_row(self, name: str, tokens: list[str], comment: str | None = None,
                after: Row | None = None) -> None:
        s = after.section if after else self.ensure(name)
        rows = s.rows()
        model = s.lines[rows[-1].pos] if rows else None
        line = _layout(model, tokens, comment) if model else _layout(None, tokens, comment)
        if after is not None:
            s.lines.insert(after.pos + 1, line)
            return
        # insert after the last non-blank line of the section
        at = len(s.lines)
        while at > 0 and not s.lines[at - 1].strip():
            at -= 1
        s.lines.insert(at, line)

    def add_raw(self, name: str, lines: list[str]) -> None:
        s = self.ensure(name)
        at = len(s.lines)
        while at > 0 and not s.lines[at - 1].strip():
            at -= 1
        s.lines[at:at] = lines

    def delete_rows(self, rows: list[Row]) -> None:
        by_section: dict[int, list[int]] = {}
        for r in rows:
            by_section.setdefault(id(r.section), []).append(r.pos)
        for s in self.sections:
            for pos in sorted(set(by_section.get(id(s), [])), reverse=True):
                del s.lines[pos]

    def replace_section_lines(self, name: str, lines: list[str]) -> None:
        s = self.ensure(name)
        others = self.sections_named(name)[1:]
        for o in others:
            self.sections.remove(o)
        s.lines = list(lines) + ([""] if not lines or lines[-1].strip() else [])
