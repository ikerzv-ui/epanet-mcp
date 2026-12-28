"""The actions of modify_network, applied to an InpFile (text level, atomically).

Each action either changes the rows it names and returns a log line, or raises EditError;
modify_network only saves when every action succeeded and EPANET accepts the result.
"""

import math
import re

from .inpfile import InpFile, Row, fmt, tokenize

NODE_SECTIONS = {"JUNCTIONS": "JUNCTION", "RESERVOIRS": "RESERVOIR", "TANKS": "TANK"}
LINK_SECTIONS = ("PIPES", "PUMPS", "VALVES")
VALVE_TYPES = ("PRV", "PSV", "PBV", "FCV", "TCV", "GPV", "PCV")
NODE_WORDS = {"NODE", "JUNCTION", "RESERVOIR", "TANK"}
LINK_WORDS = {"LINK", "PIPE", "PUMP", "VALVE"}
CURVE_TYPES = ("PUMP", "EFFICIENCY", "VOLUME", "HEADLOSS", "GENERIC", "VALVE")
SOURCE_TYPES = ("CONCEN", "MASS", "FLOWPACED", "SETPOINT")
MIX_MODELS = ("MIXED", "2COMP", "FIFO", "LIFO")
RULE_WORDS = ("IF", "AND", "OR", "THEN", "ELSE", "PRIORITY")
SI_UNITS = {"LPS", "LPM", "MLD", "CMH", "CMD", "CMS"}
MAXID = 31


class EditError(Exception):
    pass


def _num(text, what: str, *, positive=False, nonneg=False) -> float:
    try:
        x = float(str(text).strip())
    except (TypeError, ValueError):
        raise EditError(f"{what} must be a number, got {text!r}") from None
    if math.isnan(x) or math.isinf(x):
        raise EditError(f"{what} must be a finite number, got {text!r}")
    if positive and x <= 0:
        raise EditError(f"{what} must be greater than 0, got {fmt(x)}")
    if nonneg and x < 0:
        raise EditError(f"{what} cannot be negative, got {fmt(x)}")
    return x


def _kv(value: str | None, keys: dict[str, str], what: str) -> dict[str, str]:
    """Parse 'elev=60 init=2' (aliases allowed) -> {'elevation': '60', 'init': '2'}."""
    out: dict[str, str] = {}
    for tok in tokenize(value or ""):
        if "=" not in tok:
            raise EditError(f"{what}: expected key=value pairs, got {tok!r} "
                            f"(keys: {', '.join(sorted(set(keys.values())))})")
        k, v = tok.split("=", 1)
        canon = keys.get(k.strip().lower())
        if canon is None:
            raise EditError(f"{what}: unknown key {k!r} "
                            f"(keys: {', '.join(sorted(set(keys.values())))})")
        out[canon] = v.strip()
    return out


def _points(value: str | None, what: str) -> list[tuple[str, str]]:
    """'0 50; 40 40; 80 10' -> [('0','50'), ...]."""
    pts = []
    for chunk in re.split(r"[;\n]", value or ""):
        toks = chunk.replace(",", " ").split()
        if not toks:
            continue
        if len(toks) != 2:
            raise EditError(f"{what}: each point needs 2 numbers (x y), got {chunk.strip()!r}")
        for t in toks:
            _num(t, what)
        pts.append((fmt(float(toks[0])), fmt(float(toks[1]))))
    return pts


def _check_new_id(new: str) -> None:
    if not new or len(new) > MAXID or re.search(r'[\s;"]', new):
        raise EditError(f"invalid ID {new!r}: up to {MAXID} characters, no spaces, ';' or quotes")


class Editor:
    def __init__(self, inp: InpFile):
        self.inp = inp
        self.notes: list[str] = []  # warnings / side effects to report

    # --- network index ---

    def nodes(self) -> dict[str, str]:
        out = {}
        for sec, kind in NODE_SECTIONS.items():
            for r in self.inp.rows(sec):
                out[r.id] = kind
        return out

    def links(self) -> dict[str, str]:
        out = {}
        for r in self.inp.rows("PIPES"):
            out[r.id] = "CV" if r.up(7) == "CV" else "PIPE"
        for r in self.inp.rows("PUMPS"):
            out[r.id] = "PUMP"
        for r in self.inp.rows("VALVES"):
            out[r.id] = r.up(4) or "VALVE"
        return out

    def option(self, key: str, default: str) -> str:
        key_t = key.upper().split()
        for r in self.inp.rows("OPTIONS"):
            if [t.upper() for t in r.tokens[: len(key_t)]] == key_t and len(r.tokens) > len(key_t):
                return r.tokens[len(key_t)].upper()
        return default

    @property
    def si(self) -> bool:
        return self.option("UNITS", "GPM") in SI_UNITS

    def _resolve(self, ident: str, names: dict[str, str]) -> str | None:
        if ident in names:
            return ident
        up = [n for n in names if n.upper() == ident.upper()]
        return up[0] if len(up) == 1 else None

    def node(self, ident: str, *kinds: str) -> tuple[str, str]:
        nodes = self.nodes()
        nid = self._resolve(ident or "", nodes)
        if nid is None:
            raise EditError(f"node '{ident}' does not exist")
        if kinds and nodes[nid] not in kinds:
            raise EditError(f"'{nid}' is a {nodes[nid].lower()}, not a "
                            f"{' or '.join(k.lower() for k in kinds)}")
        return nid, nodes[nid]

    def link(self, ident: str, *kinds: str) -> tuple[str, str]:
        links = self.links()
        lid = self._resolve(ident or "", links)
        if lid is None:
            raise EditError(f"link '{ident}' does not exist")
        kind = links[lid]
        family = "VALVE" if kind in VALVE_TYPES or kind == "VALVE" else kind
        if kinds and kind not in kinds and family not in kinds:
            raise EditError(f"'{lid}' is a {kind.lower() if family != 'VALVE' else kind + ' valve'}"
                            f", not a {' or '.join(k.lower() for k in kinds)}")
        return lid, kind

    def row_of(self, section: str, ident: str) -> Row:
        rows = self.inp.find(section, ident)
        if not rows:
            raise EditError(f"'{ident}' not found in [{section}]")
        return rows[0]

    def tags(self) -> dict[tuple[str, str], str]:
        out = {}
        for r in self.inp.rows("TAGS"):
            if len(r.tokens) >= 3:
                out[(r.up(0), r.tokens[1])] = r.tokens[2]
        return out

    def targets(self, ident: str, kind: str, types: tuple[str, ...]) -> list[str]:
        """Group editing: '*' (all), 'tag:NAME', 'A,B,C' or a single ID."""
        pool = self.nodes() if kind == "NODE" else self.links()
        if kind == "LINK":
            fam = {k: ("VALVE" if v in VALVE_TYPES else v) for k, v in pool.items()}
        else:
            fam = dict(pool)
        ok = [i for i in pool if not types or pool[i] in types or fam[i] in types]
        ident = (ident or "").strip()
        if ident == "*":
            if not ok:
                raise EditError(f"no {'/'.join(t.lower() for t in types)} in the network")
            return ok
        if ident.lower().startswith("tag:"):
            tag = ident[4:]
            tagged = {i for (k, i), t in self.tags().items() if k == kind and t == tag}
            sel = [i for i in ok if i in tagged]
            if not sel:
                raise EditError(f"no {'/'.join(t.lower() for t in types)} with tag '{tag}'")
            return sel
        out = []
        for part in [p.strip() for p in ident.split(",") if p.strip()]:
            if kind == "NODE":
                out.append(self.node(part, *types)[0])
            else:
                out.append(self.link(part, *types)[0])
        if not out:
            raise EditError("missing id")
        return out

    # --- generic column setter ---

    def _set_col(self, row: Row, col: int, value: str, fill: list[str]) -> None:
        toks = list(row.tokens)
        while len(toks) < col:
            toks.append(fill[len(toks)] if len(toks) < len(fill) else "0")
        if col < len(toks):
            toks[col] = value
        else:
            toks.append(value)
        self.inp.set_row(row, toks)

    # --- references (controls, rules, other sections) ---

    def control_rows(self) -> list[Row]:
        return self.inp.rows("CONTROLS")

    @staticmethod
    def control_refs(row: Row) -> tuple[set[str], set[str]]:
        t = [x.upper() for x in row.tokens]
        links = {row.tokens[1]} if len(t) > 1 and t[0] == "LINK" else set()
        nodes = {row.tokens[i + 1] for i, x in enumerate(t[:-1]) if x == "NODE"}
        return nodes, links

    def rule_blocks(self) -> list[dict]:
        out = []
        for s in self.inp.sections_named("RULES"):
            cur = None
            for r in s.rows():
                if r.up(0) == "RULE":
                    cur = {"section": s, "name": r.tokens[1] if len(r.tokens) > 1 else "",
                           "start": r.pos, "rows": [r]}
                    out.append(cur)
                elif cur is not None:
                    cur["rows"].append(r)
            for i, b in enumerate([b for b in out if b["section"] is s]):
                nxt = [x for x in out if x["section"] is s and x["start"] > b["start"]]
                b["end"] = nxt[0]["start"] if nxt else len(s.lines)
                while b["end"] > b["start"] + 1 and not s.lines[b["end"] - 1].strip():
                    b["end"] -= 1
        return out

    @staticmethod
    def rule_refs(block: dict) -> tuple[set[str], set[str]]:
        nodes, links = set(), set()
        for r in block["rows"]:
            if len(r.tokens) >= 3 and r.up(0) in RULE_WORDS:
                if r.up(1) in NODE_WORDS:
                    nodes.add(r.tokens[2])
                elif r.up(1) in LINK_WORDS:
                    links.add(r.tokens[2])
        return nodes, links

    def _delete_rule_block(self, block: dict) -> None:
        s = block["section"]
        del s.lines[block["start"]:block["end"]]

    def _remove_references(self, nodes: set[str], links: set[str]) -> list[str]:
        """Delete every row that refers to the given nodes/links. Returns what was removed."""
        inp, removed = self.inp, []
        dead: list[Row] = []
        for r in self.control_rows():
            n, lk = self.control_refs(r)
            if n & nodes or lk & links:
                dead.append(r)
                removed.append(f"control '{' '.join(r.tokens)}'")
        for sec in ("DEMANDS", "EMITTERS", "QUALITY", "SOURCES", "MIXING", "COORDINATES"):
            dead += [r for r in inp.rows(sec) if r.id in nodes]
        for sec in ("STATUS", "VERTICES", "LEAKAGE"):
            dead += [r for r in inp.rows(sec) if r.id in links]
        for r in inp.rows("TAGS"):
            if len(r.tokens) > 1 and ((r.up(0) == "NODE" and r.tokens[1] in nodes)
                                      or (r.up(0) == "LINK" and r.tokens[1] in links)):
                dead.append(r)
        for r in inp.rows("ENERGY"):
            if r.up(0) == "PUMP" and len(r.tokens) > 1 and r.tokens[1] in links:
                dead.append(r)
        for r in inp.rows("REACTIONS"):
            if len(r.tokens) > 1 and ((r.up(0) in ("BULK", "WALL") and r.tokens[1] in links)
                                      or (r.up(0) == "TANK" and r.tokens[1] in nodes)):
                dead.append(r)
        for r in inp.rows("LABELS"):
            if len(r.tokens) >= 4 and r.tokens[3] in nodes:
                inp.set_row(r, r.tokens[:3])
        inp.delete_rows(dead)
        for b in reversed(self.rule_blocks()):
            n, lk = self.rule_refs(b)
            if n & nodes or lk & links:
                self._delete_rule_block(b)
                removed.append(f"rule {b['name']}")
        for r in inp.rows("OPTIONS"):
            if r.up(0) == "QUALITY" and r.up(1) == "TRACE" and len(r.tokens) > 2 \
                    and r.tokens[2] in nodes:
                raise EditError(f"node {r.tokens[2]} is the trace node of [OPTIONS] QUALITY "
                                "TRACE; change that option first")
        return removed

    # --- actions: nodes ---

    def _coords(self, nid: str, kv: dict) -> None:
        if "x" in kv or "y" in kv:
            if not ("x" in kv and "y" in kv):
                raise EditError("give both x= and y= for the coordinates")
            x, y = _num(kv["x"], "x"), _num(kv["y"], "y")
            self._set_coordinates(nid, x, y)

    def _new_node_id(self, ident: str) -> str:
        _check_new_id(ident)
        if self._resolve(ident, self.nodes()):
            raise EditError(f"node '{ident}' already exists")
        return ident

    def add_junction(self, t):
        nid = self._new_node_id(t.id)
        kv = _kv(t.value, {"elevation": "elevation", "elev": "elevation", "demand": "demand",
                           "pattern": "pattern", "x": "x", "y": "y"}, "add_junction")
        elev = fmt(_num(kv.get("elevation", "0"), "elevation"))
        dem = fmt(_num(kv.get("demand", "0"), "demand"))
        toks = [nid, elev, dem] + ([kv["pattern"]] if kv.get("pattern") else [])
        self.inp.add_row("JUNCTIONS", toks)
        self._coords(nid, kv)
        if "elevation" not in kv:
            self.notes.append(f"{nid}: elevation not given, set to 0")
        return f"Added junction {nid} (elevation {elev}, demand {dem})"

    def add_reservoir(self, t):
        nid = self._new_node_id(t.id)
        kv = _kv(t.value, {"head": "head", "pattern": "pattern", "x": "x", "y": "y"},
                 "add_reservoir")
        if "head" not in kv:
            raise EditError("add_reservoir needs value='head=<total head>'")
        head = fmt(_num(kv["head"], "head"))
        self.inp.add_row("RESERVOIRS", [nid, head] + ([kv["pattern"]] if kv.get("pattern") else []))
        self._coords(nid, kv)
        return f"Added reservoir {nid} (head {head})"

    def add_tank(self, t):
        nid = self._new_node_id(t.id)
        keys = {"elevation": "elevation", "elev": "elevation", "init": "init",
                "initlevel": "init", "min": "min", "minlevel": "min", "max": "max",
                "maxlevel": "max", "diam": "diameter", "diameter": "diameter",
                "minvol": "minvol", "curve": "curve", "volcurve": "curve",
                "overflow": "overflow", "x": "x", "y": "y"}
        kv = _kv(t.value, keys, "add_tank")
        need = [k for k in ("elevation", "init", "min", "max", "diameter") if k not in kv]
        if need and not ("curve" in kv and "diameter" in need and len(need) == 1):
            raise EditError("add_tank needs value='elev=.. init=.. min=.. max=.. diam=..' "
                            f"(missing: {', '.join(need)})")
        vals = {k: fmt(_num(kv[k], k, nonneg=k != "elevation")) for k in
                ("elevation", "init", "min", "max") }
        diam = fmt(_num(kv.get("diameter", "0"), "diameter", nonneg=True))
        if not (float(vals["min"]) <= float(vals["init"]) <= float(vals["max"])):
            raise EditError("tank levels must satisfy min <= init <= max")
        toks = [nid, vals["elevation"], vals["init"], vals["min"], vals["max"], diam,
                fmt(_num(kv.get("minvol", "0"), "minvol", nonneg=True))]
        if kv.get("curve") or kv.get("overflow"):
            toks.append(kv.get("curve") or "*")
        if kv.get("overflow"):
            toks.append(kv["overflow"].upper())
        self.inp.add_row("TANKS", toks)
        self._coords(nid, kv)
        return f"Added tank {nid}"

    def set_elevation(self, t):
        out = []
        for nid in self.targets(t.id, "NODE", ("JUNCTION", "TANK")):
            v = fmt(_num(t.value, f"elevation of {nid}"))
            kind = self.nodes()[nid]
            self._set_col(self.row_of("JUNCTIONS" if kind == "JUNCTION" else "TANKS", nid),
                          1, v, [])
            out.append(nid)
        return f"Set elevation {t.value} on {', '.join(out)}"

    def _demand_rows(self, nid: str) -> list[Row]:
        return self.inp.find("DEMANDS", nid)

    def set_demand(self, t):
        out = []
        for nid in self.targets(t.id, "NODE", ("JUNCTION",)):
            v = fmt(_num(t.value, f"demand of {nid}"))
            drows = self._demand_rows(nid)
            if drows:
                self._set_col(drows[0], 1, v, [])
                self.notes.append(f"{nid} has demand categories in [DEMANDS] (they replace the "
                                  "[JUNCTIONS] demand): changed category 1")
            self._set_col(self.row_of("JUNCTIONS", nid), 2, v, ["", "0"])
            out.append(nid)
        return f"Set base demand {t.value} on {', '.join(out)}"

    def set_demand_pattern(self, t):
        pat = (t.value or "").strip()
        clear = pat.lower() in ("", "none", "*")
        if not clear:
            self._require_pattern(pat)
        out = []
        for nid in self.targets(t.id, "NODE", ("JUNCTION",)):
            row = self.row_of("JUNCTIONS", nid)
            if clear:
                if len(row.tokens) > 3:
                    self.inp.set_row(row, row.tokens[:3])
            else:
                self._set_col(row, 3, pat, ["", "0", "0"])
            drows = self._demand_rows(nid)
            if drows:
                toks = drows[0].tokens[:2] + ([] if clear else [pat])
                self.inp.set_row(drows[0], toks)
            out.append(nid)
        return f"Set demand pattern {'(none)' if clear else pat} on {', '.join(out)}"

    def add_demand_category(self, t):
        nid, _ = self.node(t.id, "JUNCTION")
        toks = tokenize(t.value or "")
        if not toks:
            raise EditError("add_demand_category needs value='<base demand> [pattern] [category]'")
        base = fmt(_num(toks[0], "base demand"))
        pat = toks[1] if len(toks) > 1 and toks[1] != "*" else ""
        if pat:
            self._require_pattern(pat)
        cat = " ".join(toks[2:]).strip('"') if len(toks) > 2 else None
        drows = self._demand_rows(nid)
        if not drows:
            jrow = self.row_of("JUNCTIONS", nid)
            jdem = float(jrow.tokens[2]) if len(jrow.tokens) > 2 else 0.0
            if jdem:
                jtoks = [nid, fmt(jdem)] + ([jrow.tokens[3]] if len(jrow.tokens) > 3 else [])
                self.inp.add_row("DEMANDS", jtoks)
                self.notes.append(f"{nid}: its [JUNCTIONS] demand {fmt(jdem)} was copied to "
                                  "[DEMANDS] as category 1, because [DEMANDS] replaces it")
        self.inp.add_row("DEMANDS", [nid, base] + ([pat] if pat else (["*"] if cat else [])),
                         comment=cat)
        return f"Added demand category to {nid}: {base}" + (f" pattern {pat}" if pat else "") + (
            f" ({cat})" if cat else "")

    def delete_demand_category(self, t):
        nid, _ = self.node(t.id, "JUNCTION")
        drows = self._demand_rows(nid)
        if not drows:
            raise EditError(f"{nid} has no demand categories in [DEMANDS]")
        v = (t.value or "").strip()
        if v.isdigit():
            k = int(v)
            if not 1 <= k <= len(drows):
                raise EditError(f"{nid} has {len(drows)} categories; got {k}")
            dead = [drows[k - 1]]
        else:
            dead = [r for r in drows if (r.comment or "").strip() == v]
            if not dead:
                raise EditError(f"no category named {v!r} on {nid}")
        self.inp.delete_rows(dead)
        return f"Deleted demand category {v} of {nid}"

    def set_emitter(self, t):
        out = []
        for nid in self.targets(t.id, "NODE", ("JUNCTION",)):
            c = _num(t.value, "emitter coefficient", nonneg=True)
            rows = self.inp.find("EMITTERS", nid)
            if c == 0:
                self.inp.delete_rows(rows)
            elif rows:
                self._set_col(rows[0], 1, fmt(c), [])
            else:
                self.inp.add_row("EMITTERS", [nid, fmt(c)])
            out.append(nid)
        return f"Set emitter coefficient {t.value} on {', '.join(out)}"

    def set_head(self, t):
        nid, _ = self.node(t.id, "RESERVOIR")
        self._set_col(self.row_of("RESERVOIRS", nid), 1, fmt(_num(t.value, "head")), [])
        return f"Set head of reservoir {nid} to {t.value}"

    def set_head_pattern(self, t):
        nid, _ = self.node(t.id, "RESERVOIR")
        row = self.row_of("RESERVOIRS", nid)
        pat = (t.value or "").strip()
        if pat.lower() in ("", "none"):
            self.inp.set_row(row, row.tokens[:2])
            return f"Removed head pattern of {nid}"
        self._require_pattern(pat)
        self._set_col(row, 2, pat, [])
        return f"Set head pattern of reservoir {nid} to {pat}"

    def _tank_set(self, nid: str, kv: dict) -> None:
        row = self.row_of("TANKS", nid)
        toks = list(row.tokens)
        cols = {"elevation": 1, "init": 2, "min": 3, "max": 4, "diameter": 5, "minvol": 6}
        for k, col in cols.items():
            if k in kv:
                toks[col] = fmt(_num(kv[k], k, nonneg=k != "elevation"))
        if len(toks) >= 5 and not (float(toks[3]) <= float(toks[2]) <= float(toks[4])):
            raise EditError(f"tank {nid}: levels must satisfy min <= init <= max "
                            f"(min {toks[3]}, init {toks[2]}, max {toks[4]})")
        self.inp.set_row(row, toks)

    def set_tank_level(self, t):
        nid, _ = self.node(t.id, "TANK")
        v = (t.value or "").strip()
        kv = _kv(v, {"init": "init", "initlevel": "init"}, "set_tank_level") if "=" in v \
            else {"init": v}
        self._tank_set(nid, kv)
        return f"Set initial level of {nid} to {kv['init']}"

    def set_tank_levels(self, t):
        nid, _ = self.node(t.id, "TANK")
        kv = _kv(t.value, {"init": "init", "min": "min", "max": "max", "minvol": "minvol",
                           "elevation": "elevation", "elev": "elevation"}, "set_tank_levels")
        if not kv:
            raise EditError("set_tank_levels needs value like 'min=0.5 max=7'")
        self._tank_set(nid, kv)
        return f"Set {', '.join(f'{k}={v}' for k, v in kv.items())} on tank {nid}"

    def set_volume_curve(self, t):
        nid, _ = self.node(t.id, "TANK")
        row = self.row_of("TANKS", nid)
        cv = (t.value or "").strip()
        if cv.lower() in ("", "none"):
            self.inp.set_row(row, row.tokens[:7] if len(row.tokens) > 7 else row.tokens)
            return f"Removed volume curve of {nid}"
        self._require_curve(cv)
        self._set_col(row, 7, cv, ["", "", "", "", "", "", "0"])
        return f"Set volume curve of tank {nid} to {cv}"

    def set_mixing(self, t):
        nid, _ = self.node(t.id, "TANK")
        toks = tokenize(t.value or "")
        if not toks or toks[0].upper() not in MIX_MODELS:
            raise EditError(f"mixing model must be one of {', '.join(MIX_MODELS)}")
        new = [nid, toks[0].upper()] + ([fmt(_num(toks[1], "mixing fraction", nonneg=True))]
                                        if len(toks) > 1 else [])
        rows = self.inp.find("MIXING", nid)
        if rows:
            self.inp.set_row(rows[0], new)
        else:
            self.inp.add_row("MIXING", new)
        return f"Set mixing model of {nid} to {' '.join(new[1:])}"

    def delete_node(self, t):
        nid, kind = self.node(t.id)
        sec = {v: k for k, v in NODE_SECTIONS.items()}[kind]
        connected = []
        for s in LINK_SECTIONS:
            for r in self.inp.rows(s):
                if len(r.tokens) > 2 and nid in (r.tokens[1], r.tokens[2]):
                    connected.append(r.id)
        removed = self._remove_references({nid}, set(connected))
        dead = self.inp.find(sec, nid)
        for s in LINK_SECTIONS:
            dead += [r for r in self.inp.rows(s) if r.id in connected]
        self.inp.delete_rows(dead)
        if connected:
            self.notes.append(f"deleting {nid} also deleted its links: {', '.join(connected)}")
        if removed:
            self.notes.append("also deleted (they referred to it): " + "; ".join(removed))
        return f"Deleted {kind.lower()} {nid}"

    # --- actions: links ---

    def _new_link_id(self, ident: str) -> str:
        _check_new_id(ident)
        if self._resolve(ident, self.links()):
            raise EditError(f"link '{ident}' already exists")
        return ident

    def _ends(self, t) -> tuple[str, str]:
        if not t.from_node or not t.to_node:
            raise EditError(f"'{t.action}' needs from_node and to_node")
        a, _ = self.node(t.from_node)
        b, _ = self.node(t.to_node)
        if a == b:
            raise EditError("from_node and to_node must be different")
        return a, b

    def _coord(self, nid: str):
        rows = self.inp.find("COORDINATES", nid)
        if rows and len(rows[0].tokens) >= 3:
            try:
                return float(rows[0].tokens[1]), float(rows[0].tokens[2])
            except ValueError:
                return None
        return None

    def add_pipe(self, t):
        lid = self._new_link_id(t.id)
        a, b = self._ends(t)
        kv = _kv(t.value, {"length": "length", "len": "length", "roughness": "roughness",
                           "rough": "roughness", "minorloss": "minorloss", "mloss": "minorloss",
                           "minor_loss": "minorloss", "status": "status",
                           "diameter": "diameter", "diam": "diameter"}, "add_pipe")
        defaults = []
        if t.diameter is not None:
            diam = _num(t.diameter, "diameter", positive=True)
        elif "diameter" in kv:
            diam = _num(kv["diameter"], "diameter", positive=True)
        else:
            diam = 300 if self.si else 12
            defaults.append(f"diameter {fmt(diam)} {'mm' if self.si else 'in'}")
        if "length" in kv:
            length = _num(kv["length"], "length", positive=True)
        else:
            ca, cb = self._coord(a), self._coord(b)
            if ca and cb and math.dist(ca, cb) > 0:
                length = round(math.dist(ca, cb), 2)
                defaults.append(f"length {fmt(length)} from the node coordinates")
            else:
                length = 1000
                defaults.append("length 1000 (EPANET default; no coordinates to measure it)")
        hl = self.option("HEADLOSS", "H-W")
        if "roughness" in kv:
            rough = _num(kv["roughness"], "roughness", positive=True)
        else:
            rough = {"H-W": 130, "D-W": 0.1 if self.si else 0.0005 * 1000,
                     "C-M": 0.011}.get(hl, 130)
            unit = {"H-W": "(Hazen-Williams C)", "D-W": "mm" if self.si else "millifeet",
                    "C-M": "(Manning n)"}.get(hl, "")
            defaults.append(f"roughness {fmt(rough)} {unit} for {hl}")
        mloss = _num(kv.get("minorloss", "0"), "minor loss", nonneg=True)
        status = kv.get("status", "OPEN").upper()
        if status not in ("OPEN", "CLOSED", "CV"):
            raise EditError("pipe status must be OPEN, CLOSED or CV")
        self.inp.add_row("PIPES", [lid, a, b, fmt(length), fmt(diam), fmt(rough), fmt(mloss),
                                   status])
        if defaults:
            self.notes.append(f"{lid}: not given, so used " + "; ".join(defaults))
        return (f"Added pipe {lid} ({a} -> {b}, L={fmt(length)}, D={fmt(diam)}, "
                f"roughness={fmt(rough)})")

    def add_pump(self, t):
        lid = self._new_link_id(t.id)
        a, b = self._ends(t)
        toks = tokenize(t.value or "")
        self._check_pump_params(toks)
        self.inp.add_row("PUMPS", [lid, a, b] + self._norm_pump_params(toks))
        return f"Added pump {lid} ({a} -> {b}) {' '.join(toks)}"

    def _norm_pump_params(self, toks):
        return [x.upper() if i % 2 == 0 else x for i, x in enumerate(toks)]

    def _check_pump_params(self, toks):
        if not toks or len(toks) % 2:
            raise EditError("pump parameters must be keyword/value pairs: 'HEAD <curve>' or "
                            "'POWER <kW|hp>', optionally 'SPEED <s>' and 'PATTERN <pattern>'")
        keys = [k.upper() for k in toks[0::2]]
        for k, v in zip(keys, toks[1::2]):
            if k not in ("HEAD", "POWER", "SPEED", "PATTERN"):
                raise EditError(f"unknown pump keyword {k} (HEAD, POWER, SPEED, PATTERN)")
            if k == "HEAD":
                self._require_curve(v)
            elif k == "PATTERN":
                self._require_pattern(v)
            else:
                _num(v, k.lower(), positive=k == "POWER", nonneg=True)
        if ("HEAD" in keys) == ("POWER" in keys):
            raise EditError("a pump needs exactly one of HEAD <curve> or POWER <value>")

    def add_valve(self, t):
        lid = self._new_link_id(t.id)
        a, b = self._ends(t)
        toks = tokenize(t.value or "")
        if len(toks) < 2 or toks[0].upper() not in VALVE_TYPES:
            raise EditError("add_valve needs value='<TYPE> <setting> [minor loss]' with TYPE in "
                            + ", ".join(VALVE_TYPES[:6]))
        vtype = toks[0].upper()
        setting = toks[1] if vtype == "GPV" else fmt(_num(toks[1], "valve setting"))
        if vtype == "GPV":
            self._require_curve(setting)
        if t.diameter is None:
            raise EditError("add_valve needs a diameter")
        diam = fmt(_num(t.diameter, "diameter", positive=True))
        mloss = fmt(_num(toks[2], "minor loss", nonneg=True)) if len(toks) > 2 else "0"
        self.inp.add_row("VALVES", [lid, a, b, diam, vtype, setting, mloss] + toks[3:])
        return f"Added {vtype} valve {lid} ({a} -> {b}, D={diam}, setting {setting})"

    def set_diameter(self, t):
        out = []
        for lid in self._link_or_tank_targets(t.id):
            d = fmt(_num(t.diameter if t.diameter is not None else t.value,
                         f"diameter of {lid}", positive=True))
            kind = self.links().get(lid) or self.nodes().get(lid)
            if kind == "TANK":
                self._set_col(self.row_of("TANKS", lid), 5, d, [])
            elif kind in ("PIPE", "CV"):
                self._set_col(self.row_of("PIPES", lid), 4, d, [])
            elif kind == "PUMP":
                raise EditError(f"'{lid}' is a pump: pumps have no diameter")
            else:
                self._set_col(self.row_of("VALVES", lid), 3, d, [])
            out.append(lid)
        return f"Updated diameter to {fmt(t.diameter if t.diameter is not None else t.value)} " \
               f"on {', '.join(out)}"

    def _link_or_tank_targets(self, ident: str) -> list[str]:
        ident = (ident or "").strip()
        if ident == "*" or ident.lower().startswith("tag:") or "," in ident:
            return self.targets(ident, "LINK", ("PIPE", "CV"))
        if self._resolve(ident, self.links()):
            return [self.link(ident)[0]]
        if self._resolve(ident, self.nodes()):
            nid, kind = self.node(ident)
            if kind != "TANK":
                raise EditError(f"'{nid}' is a {kind.lower()}: only pipes, valves and tanks "
                                "have a diameter")
            return [nid]
        raise EditError(f"link '{ident}' does not exist")

    def _pipe_col(self, t, col, what, **chk):
        out = []
        for lid in self.targets(t.id, "LINK", ("PIPE", "CV")):
            v = fmt(_num(t.value, f"{what} of {lid}", **chk))
            self._set_col(self.row_of("PIPES", lid), col, v, [])
            out.append(lid)
        return out

    def set_length(self, t):
        out = self._pipe_col(t, 3, "length", positive=True)
        return f"Set length {t.value} on {', '.join(out)}"

    def set_roughness(self, t):
        out = self._pipe_col(t, 5, "roughness", positive=True)
        return f"Set roughness {t.value} on {len(out)} pipe(s): {', '.join(out[:20])}" + (
            " ..." if len(out) > 20 else "")

    def set_minor_loss(self, t):
        out = []
        for lid in self.targets(t.id, "LINK", ("PIPE", "CV", "VALVE")):
            v = fmt(_num(t.value, f"minor loss of {lid}", nonneg=True))
            kind = self.links()[lid]
            if kind in ("PIPE", "CV"):
                self._set_col(self.row_of("PIPES", lid), 6, v, [])
            else:
                self._set_col(self.row_of("VALVES", lid), 6, v, [])
            out.append(lid)
        return f"Set minor loss coefficient {t.value} on {', '.join(out)}"

    def status(self, t):
        raw = (t.value or "").strip()
        v = raw.lower()
        if not v:
            raise EditError(f"status of '{t.id}' needs a value: open, closed, active (valves), "
                            "cv / no_cv (pipes) or a number (pump speed, valve setting)")
        out = []
        for lid in self.targets(t.id, "LINK", ()):
            kind = self.links()[lid]
            out.append(self._status_one(lid, kind, v, raw))
        return "; ".join(out)

    def _status_rows(self, lid):
        return self.inp.find("STATUS", lid)

    def _set_status_row(self, lid, value: str | None):
        rows = self._status_rows(lid)
        if value is None:
            self.inp.delete_rows(rows)
        elif rows:
            self.inp.set_row(rows[0], [lid, value])
            self.inp.delete_rows(rows[1:])
        else:
            self.inp.add_row("STATUS", [lid, value])

    def _status_one(self, lid, kind, v, raw):
        is_num = re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?", v) is not None
        if kind in ("PIPE", "CV"):
            row = self.row_of("PIPES", lid)
            if v in ("cv",):
                self._set_col(row, 7, "CV", ["", "", "", "", "", "", "0"])
                self._set_status_row(lid, None)
                return f"Pipe {lid} is now a check valve (CV)"
            if v in ("no_cv", "pipe"):
                self._set_col(row, 7, "OPEN", ["", "", "", "", "", "", "0"])
                return f"Pipe {lid} is no longer a check valve"
            if v not in ("open", "close", "closed"):
                raise EditError(f"status of pipe '{lid}' must be open, closed or cv, got {raw!r}")
            if kind == "CV":
                raise EditError(f"'{lid}' is a check-valve pipe (CV): EPANET does not allow a fixed "
                                "status on it. Use value 'no_cv' first to make it a normal pipe")
            st = "OPEN" if v == "open" else "CLOSED"
            self._set_col(row, 7, st, ["", "", "", "", "", "", "0"])
            self._set_status_row(lid, None)
            return f"Set status of {lid} to {st}"
        if kind == "PUMP":
            if is_num:
                s = _num(v, "pump speed", nonneg=True)
                self._set_status_row(lid, fmt(s))
                return f"Set initial speed setting of pump {lid} to {fmt(s)}"
            if v == "open":
                self._set_status_row(lid, None)
                return f"Set status of pump {lid} to OPEN"
            if v in ("close", "closed"):
                self._set_status_row(lid, "CLOSED")
                return f"Set status of pump {lid} to CLOSED"
            raise EditError(f"status of pump '{lid}' must be open, closed or a speed, got {raw!r}")
        # valves
        if v == "active":
            self._set_status_row(lid, None)
            return f"Valve {lid} back to ACTIVE (no fixed status)"
        if v in ("open", "close", "closed"):
            st = "OPEN" if v == "open" else "CLOSED"
            self._set_status_row(lid, st)
            return f"Fixed status of valve {lid} to {st}"
        if is_num and kind != "GPV":
            self._set_col(self.row_of("VALVES", lid), 5, fmt(_num(v, "valve setting")), [])
            self._set_status_row(lid, None)
            return f"Set setting of valve {lid} to {fmt(float(v))}"
        raise EditError(f"status of valve '{lid}' must be open, closed, active or a setting, "
                        f"got {raw!r}")

    def reverse_link(self, t):
        lid, kind = self.link(t.id)
        sec = "PIPES" if kind in ("PIPE", "CV") else "PUMPS" if kind == "PUMP" else "VALVES"
        row = self.row_of(sec, lid)
        toks = list(row.tokens)
        toks[1], toks[2] = toks[2], toks[1]
        self.inp.set_row(row, toks)
        verts = self.inp.find("VERTICES", lid)
        if len(verts) > 1:
            pts = [r.tokens[1:3] for r in verts][::-1]
            for r, p in zip(verts, pts):
                self.inp.set_row(r, [lid] + p)
        if kind not in ("PIPE",):
            self.notes.append(f"{lid} is a {kind}: reversing it changes its hydraulic behaviour")
        return f"Reversed {lid}: now {toks[1]} -> {toks[2]}"

    def _delete_links(self, lids: list[str]) -> list[str]:
        removed = self._remove_references(set(), set(lids))
        dead = []
        for s in LINK_SECTIONS:
            dead += [r for r in self.inp.rows(s) if r.id in lids]
        self.inp.delete_rows(dead)
        return removed

    def delete_pipe(self, t):
        lid, _ = self.link(t.id, "PIPE", "CV")
        removed = self._delete_links([lid])
        msg = f"Removed pipe {lid}"
        if removed:
            msg += "; also deleted the controls/rules that used it: " + "; ".join(removed)
        return msg

    def delete_link(self, t):
        lid, kind = self.link(t.id)
        removed = self._delete_links([lid])
        msg = f"Removed {kind.lower()} {lid}"
        if removed:
            msg += "; also deleted the controls/rules that used it: " + "; ".join(removed)
        return msg

    # --- pumps ---

    def _pump_row(self, ident):
        lid, _ = self.link(ident, "PUMP")
        return lid, self.row_of("PUMPS", lid)

    def _pump_kw(self, row, key, value, drop=()):
        toks = list(row.tokens[:3])
        pairs = list(zip(row.tokens[3::2], row.tokens[4::2]))
        found = False
        new = []
        for k, v in pairs:
            ku = k.upper()
            if ku in drop:
                continue
            if ku == key:
                if value is not None:
                    new.append((k, value))
                found = True
            else:
                new.append((k, v))
        if not found and value is not None:
            new.append((key, value))
        for k, v in new:
            toks += [k, v]
        self.inp.set_row(row, toks)

    def set_pump_curve(self, t):
        lid, row = self._pump_row(t.id)
        self._require_curve(t.value)
        self._pump_kw(row, "HEAD", t.value, drop=("POWER",))
        return f"Pump {lid} now uses head curve {t.value}"

    def set_pump_power(self, t):
        lid, row = self._pump_row(t.id)
        p = fmt(_num(t.value, "pump power", positive=True))
        self._pump_kw(row, "POWER", p, drop=("HEAD",))
        return f"Pump {lid} is now a constant power pump: POWER {p}"

    def set_pump_speed(self, t):
        lid, row = self._pump_row(t.id)
        s = fmt(_num(t.value, "pump speed", nonneg=True))
        self._pump_kw(row, "SPEED", s)
        return f"Set relative speed of pump {lid} to {s}"

    def set_pump_pattern(self, t):
        lid, row = self._pump_row(t.id)
        pat = (t.value or "").strip()
        if pat.lower() in ("", "none"):
            self._pump_kw(row, "PATTERN", None)
            return f"Removed speed pattern of pump {lid}"
        self._require_pattern(pat)
        self._pump_kw(row, "PATTERN", pat)
        return f"Set speed pattern of pump {lid} to {pat}"

    def set_pump_energy(self, t):
        lid, _ = self._pump_row(t.id)
        toks = tokenize(t.value or "")
        if not toks or len(toks) % 2:
            raise EditError("set_pump_energy needs keyword/value pairs: EFFIC <curve|%> "
                            "PRICE <cost/kWh> PATTERN <pattern>")
        done = []
        for k, v in zip(toks[0::2], toks[1::2]):
            k = {"EFFICIENCY": "EFFIC"}.get(k.upper(), k.upper())
            if k not in ("EFFIC", "PRICE", "PATTERN"):
                raise EditError(f"unknown energy keyword {k} (EFFIC, PRICE, PATTERN)")
            if k == "PATTERN":
                self._require_pattern(v)
            elif k == "PRICE":
                v = fmt(_num(v, "energy price", nonneg=True))
            elif k == "EFFIC" and not self._is_curve(v):
                v = fmt(_num(v, "efficiency (curve ID or %)", positive=True))
            self._keyed("ENERGY", ["PUMP", lid, k], [v])
            done.append(f"{k} {v}")
        return f"Energy of pump {lid}: {', '.join(done)}"

    # --- valves ---

    def set_valve_setting(self, t):
        lid, kind = self.link(t.id, "VALVE")
        row = self.row_of("VALVES", lid)
        if kind == "GPV":
            self._require_curve(t.value)
            v = t.value.strip()
        else:
            v = fmt(_num(t.value, "valve setting"))
        self._set_col(row, 5, v, [])
        return f"Set setting of {kind} {lid} to {v}"

    def set_valve_type(self, t):
        lid, kind = self.link(t.id, "VALVE")
        row = self.row_of("VALVES", lid)
        toks = tokenize(t.value or "")
        if not toks or toks[0].upper() not in VALVE_TYPES:
            raise EditError(f"valve type must be one of {', '.join(VALVE_TYPES[:6])}")
        new = toks[0].upper()
        cols = list(row.tokens)
        cols[4] = new
        if len(toks) > 1:
            cols[5] = toks[1]
        if new == "GPV" and not self._is_curve(cols[5]):
            raise EditError("a GPV needs a head loss curve as setting: value='GPV <curve>'")
        if new != "GPV" and kind == "GPV" and len(toks) < 2:
            raise EditError(f"{lid} was a GPV (setting = curve): give the new numeric setting, "
                            f"e.g. value='{new} 30'")
        self.inp.set_row(row, cols)
        return f"Changed valve {lid} from {kind} to {new} (setting {cols[5]})"

    # --- curves and patterns ---

    def _is_curve(self, cid) -> bool:
        return any(r.id == cid for r in self.inp.rows("CURVES"))

    def _require_curve(self, cid):
        if not cid or not self._is_curve(str(cid).strip()):
            raise EditError(f"curve '{cid}' does not exist (create it with add_curve)")

    def _require_pattern(self, pid):
        if not any(r.id == pid for r in self.inp.rows("PATTERNS")):
            raise EditError(f"pattern '{pid}' does not exist (create it with add_pattern)")

    def _curve_type(self, value: str) -> tuple[str | None, str]:
        v = (value or "").strip()
        m = re.match(r"(?i)^\s*(?:type\s*=\s*)?(PUMP|EFFICIENCY|VOLUME|HEADLOSS|GENERIC|VALVE)"
                     r"\s*:?\s*[;\s]", v + " ")
        if m:
            return m.group(1).upper(), v[m.end():]
        return None, v

    def add_curve(self, t):
        _check_new_id(t.id)
        if self._is_curve(t.id):
            raise EditError(f"curve '{t.id}' already exists (use set_curve to edit it)")
        ctype, rest = self._curve_type(t.value)
        pts = _points(rest, f"curve {t.id}")
        if not pts:
            raise EditError("add_curve needs value='[TYPE:] x1 y1; x2 y2; ...'")
        lines = ([f";{ctype}: {t.id}"] if ctype else []) + [f" {t.id}  {x}  {y}" for x, y in pts]
        self.inp.add_raw("CURVES", lines)
        return f"Added {ctype.lower() + ' ' if ctype else ''}curve {t.id} with {len(pts)} points"

    def set_curve(self, t):
        rows = self.inp.find("CURVES", t.id)
        if not rows:
            raise EditError(f"curve '{t.id}' does not exist")
        _, rest = self._curve_type(t.value)
        pts = _points(rest, f"curve {t.id}")
        if not pts:
            raise EditError("set_curve needs value='x1 y1; x2 y2; ...'")
        s = rows[0].section
        first = rows[0].pos
        model = s.lines[first]
        self.inp.delete_rows(rows[1:])
        from .inpfile import _layout

        new = [_layout(model, [t.id, x, y], None) for x, y in pts]
        s.lines[first:first + 1] = new
        return f"Curve {t.id} now has {len(pts)} points"

    def delete_curve(self, t):
        rows = self.inp.find("CURVES", t.id)
        if not rows:
            raise EditError(f"curve '{t.id}' does not exist")
        s = rows[0].section
        marker = s.comment_before(rows[0].pos)
        self.inp.delete_rows(rows)
        if marker and t.id in marker:
            for i, line in enumerate(s.lines):
                if line.strip().startswith(";") and t.id in line and ":" in line:
                    del s.lines[i]
                    break
        return f"Deleted curve {t.id}"

    def add_pattern(self, t):
        _check_new_id(t.id)
        if any(r.id == t.id for r in self.inp.rows("PATTERNS")):
            raise EditError(f"pattern '{t.id}' already exists (use set_pattern to edit it)")
        mult = self._multipliers(t.value)
        self.inp.add_raw("PATTERNS", self._pattern_lines(t.id, mult))
        return f"Added pattern {t.id} with {len(mult)} multipliers"

    def _multipliers(self, value):
        toks = (value or "").replace(";", " ").replace(",", " ").split()
        if not toks:
            raise EditError("a pattern needs at least one multiplier")
        return [fmt(_num(x, "multiplier", nonneg=True)) for x in toks]

    @staticmethod
    def _pattern_lines(pid, mult):
        return [f" {pid}  " + "  ".join(mult[i:i + 12]) for i in range(0, len(mult), 12)]

    def set_pattern(self, t):
        rows = self.inp.find("PATTERNS", t.id)
        if not rows:
            raise EditError(f"pattern '{t.id}' does not exist")
        mult = self._multipliers(t.value)
        s, first = rows[0].section, rows[0].pos
        self.inp.delete_rows(rows[1:])
        s.lines[first:first + 1] = self._pattern_lines(t.id, mult)
        return f"Pattern {t.id} now has {len(mult)} multipliers"

    def delete_pattern(self, t):
        rows = self.inp.find("PATTERNS", t.id)
        if not rows:
            raise EditError(f"pattern '{t.id}' does not exist")
        self.inp.delete_rows(rows)
        return f"Deleted pattern {t.id}"

    # --- controls and rules ---

    def add_control(self, t):
        toks = tokenize(t.value or "")
        if len(toks) < 5 or toks[0].upper() != "LINK":
            raise EditError("a simple control looks like 'LINK <id> <OPEN|CLOSED|setting> IF NODE "
                            "<id> <ABOVE|BELOW> <value>' or '... AT TIME <h>' / "
                            "'... AT CLOCKTIME <h> <AM|PM>'")
        self.link(toks[1])
        n, _ = self.control_refs(type("R", (), {"tokens": toks})())
        for nid in n:
            self.node(nid)
        self.inp.add_row("CONTROLS", [toks[0].upper()] + toks[1:])
        return f"Added control: {' '.join(toks)}"

    def _control_by_index(self, ident):
        rows = self.control_rows()
        try:
            k = int(str(ident).strip())
        except ValueError:
            raise EditError("controls are identified by their number (1 = first in [CONTROLS]); "
                            "list them with read_inp(sections=['CONTROLS'])") from None
        if not 1 <= k <= len(rows):
            raise EditError(f"there are {len(rows)} controls; got number {k}")
        return rows[k - 1]

    def delete_control(self, t):
        row = self._control_by_index(t.id)
        self.inp.delete_rows([row])
        return f"Deleted control {t.id}: {' '.join(row.tokens)}"

    def replace_control(self, t):
        row = self._control_by_index(t.id)
        toks = tokenize(t.value or "")
        if len(toks) < 5 or toks[0].upper() != "LINK":
            raise EditError("the new control must start with 'LINK <id> ...'")
        self.inp.set_row(row, toks)
        return f"Control {t.id} is now: {' '.join(toks)}"

    def _rule_lines(self, name: str, text: str) -> list[str]:
        body = (text or "").strip()
        toks = tokenize(body.replace("\n", " "))
        if toks and toks[0].upper() == "RULE":
            toks = toks[2:]
        if not toks or toks[0].upper() != "IF":
            raise EditError("a rule looks like 'IF <condition> [AND|OR ...] THEN <action> "
                            "[AND ...] [ELSE <action>] [PRIORITY <n>]'")
        lines, cur = [f"RULE {name}"], []
        for tok in toks:
            if tok.upper() in RULE_WORDS and cur:
                lines.append(" ".join(cur))
                cur = []
            cur.append(tok.upper() if tok.upper() in RULE_WORDS else tok)
        lines.append(" ".join(cur))
        if not any(line.startswith("THEN") for line in lines):
            raise EditError("the rule has no THEN clause")
        return lines

    def add_rule(self, t):
        _check_new_id(t.id)
        if any(b["name"] == t.id for b in self.rule_blocks()):
            raise EditError(f"rule '{t.id}' already exists (use replace_rule)")
        lines = self._rule_lines(t.id, t.value)
        s = self.inp.ensure("RULES")
        at = len(s.lines)
        while at > 0 and not s.lines[at - 1].strip():
            at -= 1
        s.lines[at:at] = ([""] if at > 0 else []) + lines
        return f"Added rule {t.id} ({len(lines) - 1} clauses)"

    def _rule(self, name):
        for b in self.rule_blocks():
            if b["name"] == name:
                return b
        raise EditError(f"rule '{name}' does not exist")

    def delete_rule(self, t):
        self._delete_rule_block(self._rule(t.id))
        return f"Deleted rule {t.id}"

    def replace_rule(self, t):
        b = self._rule(t.id)
        lines = self._rule_lines(t.id, t.value)
        b["section"].lines[b["start"]:b["end"]] = lines
        return f"Replaced rule {t.id}"

    # --- keyed sections: OPTIONS, TIMES, REPORT, ENERGY, REACTIONS, BACKDROP ---

    def _keyed(self, section: str, key: list[str], value: list[str]) -> str:
        ku = [k.upper() for k in key]
        rows = [r for r in self.inp.rows(section)
                if [x.upper() for x in r.tokens[: len(ku)]] == ku]
        if value and value[0].lower() == "default":
            self.inp.delete_rows(rows)
            return "removed (EPANET default)"
        new = key + value
        if rows:
            self.inp.set_row(rows[0], new)
            self.inp.delete_rows(rows[1:])
        else:
            self.inp.add_row(section, new)
        return " ".join(new)

    def _keyed_action(self, t, section, what):
        key = tokenize(t.id or "")
        val = tokenize(t.value or "")
        if not key:
            raise EditError(f"{what} needs id = the keyword (e.g. {self._example(section)})")
        if not val:
            raise EditError(f"{what} '{t.id}' needs a value (or 'default' to remove the line)")
        return f"[{section}] " + self._keyed(section, key, val)

    @staticmethod
    def _example(section):
        return {"OPTIONS": "'DEMAND MODEL' with value 'PDA'", "TIMES": "'DURATION' / '24:00'",
                "REPORT": "'STATUS' / 'FULL'", "ENERGY": "'GLOBAL PRICE' / '0.1'",
                "REACTIONS": "'GLOBAL BULK' / '-0.5'", "BACKDROP": "'FILE' / 'map.bmp'"}[section]

    def set_option(self, t):
        key = " ".join(tokenize(t.id or "")).upper()
        val = " ".join(tokenize(t.value or ""))
        if key == "UNITS" and val.upper() in ({"CFS", "GPM", "MGD", "IMGD", "AFD"} | SI_UNITS):
            if (val.upper() in SI_UNITS) != self.si:
                self.notes.append("UNITS switched between US and SI: EPANET will read every number "
                                  "in the file (lengths, diameters, elevations, D-W roughness) in "
                                  "the new unit system; the values themselves are not converted")
        if key in ("QUALITY",) and val.upper().startswith("TRACE"):
            parts = val.split()
            if len(parts) < 2:
                raise EditError("QUALITY TRACE needs the node ID: value='TRACE <node>'")
            self.node(parts[1])
        return self._keyed_action(t, "OPTIONS", "set_option")

    def set_time(self, t):
        return self._keyed_action(t, "TIMES", "set_time")

    def set_report(self, t):
        return self._keyed_action(t, "REPORT", "set_report")

    def set_energy(self, t):
        return self._keyed_action(t, "ENERGY", "set_energy")

    def set_reaction(self, t):
        key = tokenize(t.id or "")
        if len(key) == 2 and key[0].upper() in ("BULK", "WALL"):
            self.link(key[1], "PIPE", "CV")
        if len(key) == 2 and key[0].upper() == "TANK":
            self.node(key[1], "TANK")
        if t.value is not None and t.value.strip().lower() != "default":
            _num(t.value, f"reaction {t.id}")
        return self._keyed_action(t, "REACTIONS", "set_reaction")

    def set_backdrop(self, t):
        return self._keyed_action(t, "BACKDROP", "set_backdrop")

    # --- water quality per node ---

    def set_initial_quality(self, t):
        out = []
        for nid in self.targets(t.id, "NODE", ()):
            q = _num(t.value, "initial quality", nonneg=True)
            rows = self.inp.find("QUALITY", nid)
            if rows:
                self._set_col(rows[0], 1, fmt(q), [])
            else:
                self.inp.add_row("QUALITY", [nid, fmt(q)])
            out.append(nid)
        return f"Set initial quality {t.value} on {', '.join(out)}"

    def set_source(self, t):
        nid, _ = self.node(t.id)
        toks = tokenize(t.value or "")
        rows = self.inp.find("SOURCES", nid)
        if toks and toks[0].lower() == "none":
            self.inp.delete_rows(rows)
            return f"Removed quality source at {nid}"
        if len(toks) < 2 or toks[0].upper() not in SOURCE_TYPES:
            raise EditError("set_source needs value='<CONCEN|MASS|FLOWPACED|SETPOINT> <strength> "
                            "[pattern]' (or 'none' to remove it)")
        strength = fmt(_num(toks[1], "source strength", nonneg=True))
        if len(toks) > 2:
            self._require_pattern(toks[2])
        new = [nid, toks[0].upper(), strength] + toks[2:3]
        if rows:
            self.inp.set_row(rows[0], new)
        else:
            self.inp.add_row("SOURCES", new)
        return f"Set {toks[0].upper()} quality source at {nid}: {strength}"

    # --- map, tags, labels, title, descriptions ---

    def _set_coordinates(self, nid, x, y):
        rows = self.inp.find("COORDINATES", nid)
        new = [nid, fmt(x), fmt(y)]
        if rows:
            self.inp.set_row(rows[0], new)
        else:
            self.inp.add_row("COORDINATES", new)

    def set_coordinates(self, t):
        nid, _ = self.node(t.id)
        toks = (t.value or "").replace(",", " ").split()
        if len(toks) != 2:
            raise EditError("set_coordinates needs value='<x> <y>'")
        self._set_coordinates(nid, _num(toks[0], "x"), _num(toks[1], "y"))
        return f"Moved {nid} to ({toks[0]}, {toks[1]})"

    def set_vertices(self, t):
        lid, _ = self.link(t.id)
        pts = _points(t.value, f"vertices of {lid}")
        old = self.inp.find("VERTICES", lid)
        if old:
            s, first = old[0].section, old[0].pos
            self.inp.delete_rows(old[1:])
            s.lines[first:first + 1] = [f" {lid}  {x}  {y}" for x, y in pts]
        elif pts:
            self.inp.add_raw("VERTICES", [f" {lid}  {x}  {y}" for x, y in pts])
        return f"{lid} now has {len(pts)} vertices"

    def add_label(self, t):
        toks = tokenize(t.value or "")
        if len(toks) < 3 or not toks[2].startswith('"'):
            raise EditError('add_label needs value=\'<x> <y> "text" [anchor node]\'')
        _num(toks[0], "x"), _num(toks[1], "y")
        if len(toks) > 3:
            self.node(toks[3])
        self.inp.add_row("LABELS", toks[:4])
        return f"Added label {toks[2]}"

    def delete_label(self, t):
        rows = self.inp.rows("LABELS")
        try:
            k = int(str(t.id).strip())
        except ValueError:
            match = [r for r in rows if len(r.tokens) > 2 and r.tokens[2].strip('"') == t.id]
            if not match:
                raise EditError(f"no label with number or text {t.id!r}") from None
            self.inp.delete_rows(match[:1])
            return f"Deleted label {t.id}"
        if not 1 <= k <= len(rows):
            raise EditError(f"there are {len(rows)} labels; got {k}")
        self.inp.delete_rows([rows[k - 1]])
        return f"Deleted label {k}"

    def set_tag(self, t):
        tag = (t.value or "").strip()
        if " " in tag:
            raise EditError("a tag is a single word (no spaces)")
        nodes, links = self.nodes(), self.links()
        ident = t.id
        kind = None
        if ident.lower().startswith(("node:", "link:")):
            kind, ident = ident[:4].upper(), ident[5:]
        if kind is None:
            in_n, in_l = self._resolve(ident, nodes), self._resolve(ident, links)
            if in_n and in_l:
                raise EditError(f"'{ident}' is both a node and a link: use id 'node:{ident}' "
                                f"or 'link:{ident}'")
            kind = "NODE" if in_n else "LINK" if in_l else None
        if kind is None:
            raise EditError(f"'{ident}' is not a node or link")
        ident = (self.node(ident) if kind == "NODE" else self.link(ident))[0]
        rows = [r for r in self.inp.rows("TAGS")
                if r.up(0) == kind and len(r.tokens) > 1 and r.tokens[1] == ident]
        if tag.lower() in ("", "none"):
            self.inp.delete_rows(rows)
            return f"Removed tag of {ident}"
        if rows:
            self.inp.set_row(rows[0], [kind, ident, tag])
        else:
            self.inp.add_row("TAGS", [kind, ident, tag])
        return f"Tagged {kind.lower()} {ident} as {tag}"

    def set_title(self, t):
        lines = (t.value or "").splitlines() or [""]
        self.inp.replace_section_lines("TITLE", lines)
        return "Title set"

    def set_description(self, t):
        nodes, links = self.nodes(), self.links()
        ident = t.id
        if self._resolve(ident, nodes):
            nid, kind = self.node(ident)
            row = self.row_of({v: k for k, v in NODE_SECTIONS.items()}[kind], nid)
        elif self._resolve(ident, links):
            lid, kind = self.link(ident)
            sec = "PIPES" if kind in ("PIPE", "CV") else "PUMPS" if kind == "PUMP" else "VALVES"
            row = self.row_of(sec, lid)
        else:
            raise EditError(f"'{ident}' is not a node or link")
        text = (t.value or "").replace("\n", " ").strip()
        self.inp.set_row(row, row.tokens, text or None)
        return f"Description of {row.id}: {text or '(removed)'}"

    def rename(self, t):
        new = (t.value or "").strip()
        _check_new_id(new)
        ident, kind = t.id, None
        if ident.lower().startswith(("node:", "link:")):
            kind, ident = ident[:4].upper(), ident[5:]
        nodes, links = self.nodes(), self.links()
        in_n, in_l = self._resolve(ident, nodes), self._resolve(ident, links)
        if kind is None:
            if in_n and in_l:
                raise EditError(f"'{ident}' is both a node and a link: use id 'node:{ident}' or "
                                f"'link:{ident}'")
            kind = "NODE" if in_n else "LINK" if in_l else None
        if kind is None or (kind == "NODE" and not in_n) or (kind == "LINK" and not in_l):
            raise EditError(f"'{ident}' does not exist")
        old = in_n if kind == "NODE" else in_l
        pool = nodes if kind == "NODE" else links
        if self._resolve(new, pool):
            raise EditError(f"{kind.lower()} '{new}' already exists")
        n = self._rename(kind, old, new)
        return f"Renamed {kind.lower()} {old} -> {new} ({n} references updated)"

    def _rename(self, kind, old, new) -> int:
        count = 0

        def sub(row, cols):
            nonlocal count
            toks = list(row.tokens)
            hit = False
            for c in cols:
                if c < len(toks) and toks[c] == old:
                    toks[c] = new
                    hit = True
            if hit:
                self.inp.set_row(row, toks)
                count += 1

        if kind == "NODE":
            for sec in ("JUNCTIONS", "RESERVOIRS", "TANKS", "DEMANDS", "EMITTERS", "QUALITY",
                        "SOURCES", "MIXING", "COORDINATES"):
                for r in self.inp.rows(sec):
                    sub(r, [0])
            for sec in LINK_SECTIONS:
                for r in self.inp.rows(sec):
                    sub(r, [1, 2])
            for r in self.inp.rows("LABELS"):
                sub(r, [3])
            for r in self.inp.rows("TAGS"):
                if r.up(0) == "NODE":
                    sub(r, [1])
            for r in self.inp.rows("REACTIONS"):
                if r.up(0) == "TANK":
                    sub(r, [1])
            for r in self.inp.rows("OPTIONS"):
                if r.up(0) == "QUALITY" and r.up(1) == "TRACE":
                    sub(r, [2])
            for r in self.control_rows():
                sub(r, [i + 1 for i, x in enumerate(r.tokens[:-1]) if x.upper() == "NODE"])
            words = NODE_WORDS
        else:
            for sec in (*LINK_SECTIONS, "STATUS", "VERTICES", "LEAKAGE"):
                for r in self.inp.rows(sec):
                    sub(r, [0])
            for r in self.inp.rows("TAGS"):
                if r.up(0) == "LINK":
                    sub(r, [1])
            for r in self.inp.rows("ENERGY"):
                if r.up(0) == "PUMP":
                    sub(r, [1])
            for r in self.inp.rows("REACTIONS"):
                if r.up(0) in ("BULK", "WALL"):
                    sub(r, [1])
            for r in self.control_rows():
                if r.up(0) == "LINK":
                    sub(r, [1])
            words = LINK_WORDS
        for b in self.rule_blocks():
            for r in b["rows"]:
                if r.up(0) in RULE_WORDS and r.up(1) in words:
                    sub(r, [2])
        return count


ACTIONS = {
    # nodes
    "add_junction": "Add a junction. id=new ID, value='elevation=12 demand=2 [pattern=P] [x=.. y=..]'",
    "add_reservoir": "Add a reservoir. value='head=50 [pattern=P] [x=.. y=..]'",
    "add_tank": "Add a tank. value='elev=60 init=2 min=0 max=5 diam=10 [minvol=0] [curve=VC] "
                "[x=.. y=..]'",
    "set_elevation": "Elevation of junction(s)/tank(s). value='15'",
    "set_demand": "Base demand of junction(s) (category 1 if it has [DEMANDS]). value='3.5'",
    "set_demand_pattern": "Demand pattern of junction(s). value='PAT2' or 'none'",
    "add_demand_category": "Extra demand category. id=junction, value='<demand> [pattern] [name]'",
    "delete_demand_category": "Delete a demand category. value=<number> or <name>",
    "set_emitter": "Emitter coefficient (leak/sprinkler) of junction(s); 0 removes it",
    "set_head": "Total head of a reservoir. value='45'",
    "set_head_pattern": "Head pattern of a reservoir. value='PAT1' or 'none'",
    "set_tank_level": "Initial level of a tank. value='4' or 'init=4'",
    "set_tank_levels": "Tank levels/data. value='min=0.5 max=7 [init=..] [minvol=..] [elev=..]'",
    "set_volume_curve": "Volume curve of a tank. value=<curve> or 'none'",
    "set_mixing": "Tank mixing model. value='MIXED' | '2COMP 0.2' | 'FIFO' | 'LIFO'",
    "delete_node": "Delete a node, its links and every reference to them (reported)",
    # links
    "add_pipe": "Add a pipe: from_node, to_node, diameter, value='length=250 roughness=0.1 "
                "[minorloss=0] [status=OPEN|CLOSED|CV]'",
    "add_pump": "Add a pump: from_node, to_node, value='HEAD <curve>' or 'POWER <kW>' "
                "[SPEED s] [PATTERN p]",
    "add_valve": "Add a valve: from_node, to_node, diameter, value='<PRV|PSV|PBV|FCV|TCV|GPV> "
                 "<setting or GPV curve> [minor loss]'",
    "set_diameter": "Diameter of pipe(s), a valve or a tank (field `diameter`)",
    "set_length": "Length of pipe(s). value='250'",
    "set_roughness": "Roughness of pipe(s) (C for H-W, mm/millifeet for D-W, n for C-M)",
    "set_minor_loss": "Minor loss coefficient of pipe(s) or valve(s)",
    "status": "Initial status: pipes open|closed|cv|no_cv; pumps open|closed|<speed>; valves "
              "open|closed|active|<setting>",
    "reverse_link": "Swap the start and end nodes of a link (and its vertices)",
    "delete_pipe": "Delete a pipe (only pipes) and the controls/rules that use it (reported)",
    "delete_link": "Delete any link (pipe, pump or valve) and its references (reported)",
    "set_pump_curve": "Head curve of a pump (replaces POWER). value=<curve>",
    "set_pump_power": "Constant power pump (replaces HEAD). value=<kW or hp>",
    "set_pump_speed": "Relative speed setting of a pump. value='0.9'",
    "set_pump_pattern": "Speed pattern of a pump. value=<pattern> or 'none'",
    "set_pump_energy": "Pump energy data. value='EFFIC <curve|%> PRICE <x> PATTERN <p>' (any)",
    "set_valve_setting": "Setting of a valve (pressure, flow, loss coef. or GPV curve)",
    "set_valve_type": "Type of a valve. value='PSV' or 'FCV 10' (type and new setting)",
    # curves and patterns
    "add_curve": "New curve. value='[PUMP|EFFICIENCY|VOLUME|HEADLOSS:] x1 y1; x2 y2; ...'",
    "set_curve": "Replace the points of a curve. value='x1 y1; x2 y2; ...'",
    "delete_curve": "Delete a curve",
    "add_pattern": "New time pattern. value='1 0.5 1.5 ...'",
    "set_pattern": "Replace the multipliers of a pattern",
    "delete_pattern": "Delete a pattern",
    # controls
    "add_control": "Simple control. value='LINK P2 CLOSED IF NODE T1 ABOVE 5' | "
                   "'LINK P2 OPEN AT TIME 5' | 'LINK P2 OPEN AT CLOCKTIME 7 AM'",
    "delete_control": "Delete simple control number id (1 = first in [CONTROLS])",
    "replace_control": "Replace simple control number id with value",
    "add_rule": "Rule-based control. id=rule name, value='IF ... [AND|OR ...] THEN ... "
                "[ELSE ...] [PRIORITY n]'",
    "delete_rule": "Delete rule id",
    "replace_rule": "Replace the clauses of rule id",
    # options, times, report, energy, quality
    "set_option": "[OPTIONS] keyword (id) and value, e.g. id='DEMAND MODEL' value='PDA'; "
                  "value='default' removes the line",
    "set_time": "[TIMES] keyword and value, e.g. id='DURATION' value='168:00'",
    "set_report": "[REPORT] keyword and value, e.g. id='STATUS' value='FULL'",
    "set_energy": "[ENERGY] global entries: id='GLOBAL PRICE' value='0.1', id='DEMAND CHARGE' "
                  "value='5'",
    "set_reaction": "[REACTIONS]: id='GLOBAL BULK'|'ORDER WALL'|'BULK P3'|'WALL P3'|'TANK T2'|"
                    "'LIMITING POTENTIAL'|'ROUGHNESS CORRELATION', value=number",
    "set_initial_quality": "Initial water quality of node(s)",
    "set_source": "Quality source of a node. value='<CONCEN|MASS|FLOWPACED|SETPOINT> <strength> "
                  "[pattern]' or 'none'",
    # map and labelling
    "set_coordinates": "Map position of a node. value='<x> <y>'",
    "set_vertices": "Vertices of a link. value='x1 y1; x2 y2' ('' removes them)",
    "add_label": "Map label. value='<x> <y> \"text\" [anchor node]'",
    "delete_label": "Delete label number id (or the label whose text is id)",
    "set_backdrop": "[BACKDROP] entry, e.g. id='FILE' value='map.bmp', id='DIMENSIONS' "
                    "value='x1 y1 x2 y2'",
    "set_tag": "Tag of a node or link (id 'node:X'/'link:X' if ambiguous). value=<tag> or 'none'",
    "set_title": "Project title ([TITLE]); value may have several lines",
    "set_description": "Description (comment) of a node or link",
    "rename": "Rename a node or link everywhere it is used. value=<new ID>",
}


def run_actions(inp: InpFile, tasks) -> tuple[list[str], list[str]]:
    ed = Editor(inp)
    log = []
    for k, task in enumerate(tasks, 1):
        action = (task.action or "").strip().lower()
        if action not in ACTIONS:
            raise EditError(f"intervention {k}: unknown action {task.action!r}")
        if not (task.id or "").strip() and action not in ("set_title",):
            raise EditError(f"intervention {k} ({action}): missing id")
        try:
            log.append(getattr(ed, action)(task))
        except EditError as e:
            raise EditError(f"intervention {k} ({action} {task.id}): {e}") from None
    return log, ed.notes
