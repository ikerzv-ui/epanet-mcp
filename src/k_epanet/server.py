"""EPANET MCP server.

Derived from KWR's mcp-server-epanet (GPL-3.0). Edits work on the text of the .inp (nothing
EPANET would rewrite is touched) and are validated by the EPANET toolkit before saving;
results come from a full EPANET run over the period set in the file's [TIMES], with the
file's own demand model (DDA or PDA).
"""

import math
import re
import time
from pathlib import Path

import numpy as np
from mcp.server.fastmcp import FastMCP

from . import engine
from .edits import EditError, run_actions
from .engine import Results, fmt_time, parse_time
from .inpfile import KNOWN_SECTIONS, InpFile, split_comment, tokenize
from .models import Intervention, Observation
from .paths import (
    default_output_path,
    list_inp_files,
    resolve_inp,
)

mcp = FastMCP("EPANET Simulation Server")

STATS = ("summary", "min", "max", "average", "range", "series", "at_time")


# --- helpers ---------------------------------------------------------------------------


def _n(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


def _results(file_name: str) -> Results:
    return engine.run_cached(resolve_inp(file_name))


def _demand_model(src: Path) -> str:
    inp = InpFile.load(src)
    vals = {}
    for r in inp.rows("OPTIONS"):
        key = " ".join(t.upper() for t in r.tokens[:2])
        if key in ("DEMAND MODEL", "MINIMUM PRESSURE", "REQUIRED PRESSURE", "PRESSURE EXPONENT"):
            vals[key] = r.tokens[2] if len(r.tokens) > 2 else ""
    model = vals.get("DEMAND MODEL", "DDA").upper()
    if model == "PDA":
        return (f"PDA (minimum pressure {vals.get('MINIMUM PRESSURE', '0')}, required "
                f"{vals.get('REQUIRED PRESSURE', '0.1')}, exponent "
                f"{vals.get('PRESSURE EXPONENT', '0.5')})")
    return "DDA"


def _period(r: Results) -> str:
    if len(r.times) == 0:
        return "no reporting periods (REPORT START is after the end of the simulation)"
    if len(r.times) == 1:
        return f"single period at {fmt_time(r.times[0])} (DURATION {fmt_time(r.duration)})"
    return (f"{len(r.times)} reporting times {fmt_time(r.times[0])}-{fmt_time(r.times[-1])} every "
            f"{fmt_time(r.report_step)} (DURATION {fmt_time(r.duration)} in [TIMES])")


def _window(r: Results, start_time: str | None, end_time: str | None) -> np.ndarray:
    k = np.arange(len(r.times))
    if start_time:
        k = k[r.times[k] >= parse_time(start_time)]
    if end_time:
        k = k[r.times[k] <= parse_time(end_time)]
    if len(k) == 0:
        raise ValueError(f"no reporting time between {start_time or 'start'} and "
                         f"{end_time or 'end'} ({_period(r)})")
    return k


def _at(r: Results, k: np.ndarray, t: str) -> int:
    sec = parse_time(t)
    j = int(np.argmin(np.abs(r.times[k] - sec)))
    return int(k[j])


def _ids(arg) -> list[str] | None:
    if arg is None:
        return None
    if isinstance(arg, str):
        arg = [x for x in re.split(r"[,\s]+", arg) if x]
    return [str(x) for x in arg] or None


def _fail(e: Exception) -> str:
    return f"Error: {e}"


def _save_validated(inp: InpFile, save_path: Path) -> tuple[list[str], list[str]]:
    errors, warns = engine.validate_text(inp.text(), inp.encoding)
    if errors:
        raise EditError("EPANET rejects the result: " + " | ".join(errors[:8]))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    inp.save(save_path)
    return errors, warns


def _output_path(src: Path, output_path: str | None) -> Path:
    if output_path:
        p = Path(output_path).expanduser()
        if not p.suffix:
            p = p.with_suffix(".inp")
        return p
    return default_output_path(src)


# --- node / link variables -------------------------------------------------------------

NODE_PARAMS = {
    "pressure": "pressure", "head": "hydraulic head", "demand": "actual demand (outflow)",
    "quality": "water quality", "full_demand": "required demand", "deficit": "demand deficit",
    "demand_flow": "consumer demand delivered", "emitter_flow": "emitter flow",
    "leakage": "leakage flow", "level": "tank level", "volume": "tank volume",
}
LINK_PARAMS = {
    "flow": "flow rate", "velocity": "velocity", "headloss": "headloss", "quality": "quality",
    "status": "status", "setting": "setting", "reaction_rate": "reaction rate",
    "friction_factor": "friction factor", "power": "pump power", "efficiency":
    "pump efficiency", "leakage": "pipe leakage",
}


def _node_unit(r: Results, p: str) -> str:
    return {"pressure": r.pressure_units, "head": r.length_unit, "level": r.length_unit,
            "quality": r.quality_unit, "volume": "m3" if r.si else "ft3"}.get(p, r.flow_units)


def _link_unit(r: Results, p: str) -> str:
    return {"velocity": r.velocity_unit, "headloss": f"{r.headloss_unit} (pipes; head for "
            "pumps/valves)", "quality": r.quality_unit, "status": "", "setting": "",
            "reaction_rate": "mass/L/day", "friction_factor": "", "power": "kW",
            "efficiency": "%"}.get(p, r.flow_units)


def _node_values(r: Results, p: str) -> np.ndarray:
    if p in ("demand", "head", "pressure", "quality"):
        return r.node[:, engine.NODE_VARS.index(p), :]
    if p == "level":
        return r.node[:, 1, :] - r.elevation[None, :]
    if p == "volume":
        return r.extra_node["tank_volume"]
    return r.extra_node[p]


def _link_values(r: Results, p: str) -> np.ndarray:
    if p in engine.LINK_VARS:
        return r.link[:, engine.LINK_VARS.index(p), :]
    return r.extra_link[{"power": "pump_power", "efficiency": "pump_efficiency"}.get(p, p)]


def _stat_columns(v: np.ndarray, times: np.ndarray, stat: str) -> list[str]:
    if stat == "min":
        return [_n(v.min())]
    if stat == "max":
        return [_n(v.max())]
    if stat == "average":
        return [_n(v.mean())]
    if stat == "range":
        return [_n(v.max() - v.min())]
    jmin, jmax = int(np.argmin(v)), int(np.argmax(v))
    return [f"{_n(v[jmin])} ({fmt_time(times[jmin])})", _n(v.mean()),
            f"{_n(v[jmax])} ({fmt_time(times[jmax])})"]


def _status_summary(v: np.ndarray) -> str:
    codes, counts = np.unique(v.astype(int), return_counts=True)
    parts = [f"{engine.LINK_STATUS.get(int(c), c)} {100 * n / len(v):.0f}%"
             for c, n in sorted(zip(codes, counts), key=lambda x: -x[1])]
    return ", ".join(parts)


def _table(r: Results, kind: str, sel: list[int], params: list[str], stat: str, k: np.ndarray,
           time_arg: str | None, sort_by: str | None, offset: int, max_rows: int, every: int,
           max_values: int) -> str:
    ids = r.node_ids if kind == "node" else r.link_ids
    types = r.node_types if kind == "node" else r.link_types
    get = _node_values if kind == "node" else _link_values
    unit = _node_unit if kind == "node" else _link_unit
    data = {p: get(r, p)[k][:, sel] for p in params}
    times = r.times[k]
    units = ", ".join(f"{p} {unit(r, p)}".strip() for p in params if unit(r, p))
    head = [f"{kind.capitalize()} results ({units}) | {_period(r)}"
            + (f" | window {fmt_time(times[0])}-{fmt_time(times[-1])}" if len(k) < len(r.times)
               else "")]
    order = list(range(len(sel)))
    if sort_by:
        sp, _, ss = sort_by.partition(":")
        ss = ss or "min"
        if sp not in data:
            raise ValueError(f"sort_by must be one of the parameters asked: {', '.join(params)}")
        fn = {"min": np.min, "max": np.max, "average": np.mean, "avg": np.mean,
              "range": np.ptp}.get(ss)
        if fn is None:
            raise ValueError("sort_by stat must be min, max, average or range (e.g. 'pressure:min')")
        key = fn(data[sp], axis=0)
        order = list(np.argsort(key if ss == "min" else -key, kind="stable"))
    total = len(order)
    order = order[offset:offset + max_rows]

    if stat == "series":
        steps = list(range(0, len(times), max(1, every)))
        ncols = len(order) * len(params)
        if ncols * len(steps) > max_values:
            raise ValueError(
                f"the series would have {ncols * len(steps)} values (limit {max_values}): ask fewer "
                f"ids/parameters, use start_time/end_time, every=N to thin it, or statistic="
                "'summary'")
        cols = [f"{ids[sel[i]]}.{p}" if len(params) > 1 else ids[sel[i]]
                for i in order for p in params]
        lines = head + ["time | " + " | ".join(cols)]
        for j in steps:
            vals = []
            for i in order:
                for p in params:
                    x = data[p][j, i]
                    vals.append(engine.LINK_STATUS.get(int(x), str(x)).split(" ")[0]
                                if p == "status" else _n(x, 3))
            lines.append(f"{fmt_time(times[j])} | " + " | ".join(vals))
        if total > len(order):
            lines.append(f"({len(order)} of {total} {kind}s; use ids, offset or sort_by)")
        return "\n".join(lines)

    if stat == "at_time":
        if not time_arg:
            raise ValueError("statistic='at_time' needs time, e.g. time='7:00'")
        j = int(np.argmin(np.abs(times - parse_time(time_arg))))
        head[0] += f" | at {fmt_time(times[j])}"
        cols = params
    elif stat == "summary":
        cols = [c for p in params for c in ((f"{p} min (at)", f"{p} avg", f"{p} max (at)")
                                            if p != "status" else (f"{p} (share of time)",))]
    else:
        cols = [f"{p} {stat}" for p in params]
    lines = head + ["id | type | " + " | ".join(cols)]
    for i in order:
        vals = []
        for p in params:
            v = data[p][:, i]
            if p == "status":
                vals.append(engine.LINK_STATUS.get(int(v[j]), "?") if stat == "at_time"
                            else _status_summary(v))
            elif stat == "at_time":
                vals.append(_n(v[j], 3))
            else:
                vals += _stat_columns(v, times, stat)
        lines.append(f"{ids[sel[i]]} | {types[sel[i]]} | " + " | ".join(vals))
    if total > len(order):
        lines.append(f"(showing {len(order)} of {total}: use ids, sort_by, offset or max_rows)")
    return "\n".join(lines)


# --- Resources --------------------------------------------------------------------------


@mcp.resource("files://all_networks")
def list_all_available_networks() -> str:
    """Lists the bundled example .inp files (other networks are opened by their full path)."""
    try:
        sections = []
        for label, files in list_inp_files().items():
            sections.append(f"--- {label} ---\n" + ("\n".join(files) if files else "None"))
        return "\n\n".join(sections)
    except Exception as e:
        return str(e)


# --- Tools: files and input data ---------------------------------------------------------


@mcp.tool()
def save_inp(file_name: str, content: str, overwrite: bool = False) -> str:
    """Saves the full text of an .inp (new network, one dragged into the chat, or an edited
    copy read with read_inp) after EPANET validates it; returns the path to use as file_name.
    Invalid text is rejected with EPANET's own error messages and nothing is saved.

    Args:
        file_name: Absolute path where it is saved, in the folder the user gave
            ("/Users/me/project/network_v2.inp"). A bare name is rejected: ask for the folder.
        content: Full text of the .inp file; it is written exactly as given.
        overwrite: Needed to replace an existing file.
    """
    try:
        raw = Path(file_name.strip()).expanduser()
        if not raw.is_absolute():
            return (f"'{file_name}' is not a full path, nothing saved: ask the user for the folder "
                    "and pass the absolute path (e.g. /Users/me/project/network.inp)")
        dest = raw if raw.suffix.lower() == ".inp" else raw.with_name(raw.name + ".inp")
        errors, warns = engine.validate_text(content)
        if errors:
            return "Not a valid EPANET .inp, nothing saved: " + " | ".join(errors[:8])
        if dest.exists() and not overwrite:
            return (f"{dest} already exists, nothing saved: pass overwrite=True to replace it, or "
                    "choose another name")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content.encode("utf-8"))
        msg = f"Saved {len(content)} characters. Use file_name='{dest}'"
        if warns:
            msg += "\nEPANET warnings: " + " | ".join(warns[:5])
        return msg
    except Exception as e:
        return f"Could not save, nothing saved: {e}"


@mcp.tool()
def read_inp(
    file_name: str,
    sections: list[str] | None = None,
    ids: list[str] | None = None,
    offset: int = 0,
    max_lines: int = 300,
) -> str:
    """Reads the text of an .inp (all of it or some sections), to inspect any input data or
    to edit it as text with edit_inp_section / save_inp. Starts with the list of sections and
    their number of entries.

    Args:
        file_name: Path or name of the .inp.
        sections: Only these sections, e.g. ["PIPES", "CONTROLS"] (brackets optional).
        ids: Only the lines that mention these IDs (plus the section headers).
        offset: First line to show (for paging long files).
        max_lines: Maximum number of lines returned (default 300).
    """
    try:
        src = resolve_inp(file_name)
        inp = InpFile.load(src)
        want = {s.strip("[] ").upper() for s in sections} if sections else None
        idset = set(_ids(ids) or [])
        index = ", ".join(f"{s.name}({len(s.rows())})" for s in inp.sections)
        lines = []
        for s in inp.sections:
            if want and s.name not in want:
                continue
            body = s.lines
            if idset:
                body = [ln for ln in body if set(tokenize(split_comment(ln)[0])) & idset]
                if not body:
                    continue
            lines.append(s.header)
            lines.extend(body)
        if want and not lines:
            return f"{src}: no section {sorted(want)}. Sections: {index}"
        page = lines[offset:offset + max_lines]
        out = [f"File: {src}", f"Sections (entries): {index}",
               f"Lines {offset + 1}-{offset + len(page)} of {len(lines)}:", *page]
        if offset + len(page) < len(lines):
            out.append(f"... truncated: call again with offset={offset + len(page)}")
        return "\n".join(out)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def describe_network(file_name: str) -> str:
    """Overview of a network's input data: number of each kind of element, units, headloss
    formula, demand model (DDA/PDA), simulation times ([TIMES]), water quality, energy,
    patterns, curves, controls and rules, plus EPANET's validation (errors and warnings)."""
    try:
        src = resolve_inp(file_name)
        inp = InpFile.load(src)
        cnt = {s: len(inp.rows(s)) for s in ("JUNCTIONS", "RESERVOIRS", "TANKS", "PIPES",
                                             "PUMPS", "VALVES", "PATTERNS", "CURVES",
                                             "CONTROLS")}
        vtypes: dict[str, int] = {}
        for r in inp.rows("VALVES"):
            vtypes[r.up(4)] = vtypes.get(r.up(4), 0) + 1
        cv = sum(1 for r in inp.rows("PIPES") if r.up(7) == "CV")
        rules = [r.tokens[1] for r in inp.rows("RULES") if r.up(0) == "RULE" and len(r.tokens) > 1]
        pats = {}
        for r in inp.rows("PATTERNS"):
            pats[r.id] = pats.get(r.id, 0) + len(r.tokens) - 1
        curves: dict[str, list] = {}
        for r in inp.rows("CURVES"):
            if r.id not in curves:
                marker = r.section.comment_before(r.pos) or ""
                m = re.match(r"(?i)\s*(PUMP|EFFICIENCY|VOLUME|HEADLOSS|VALVE|GENERIC)", marker)
                curves[r.id] = [m.group(1).upper() if m else "?", 0]
            curves[r.id][1] += 1

        def keyed(sec):
            return "; ".join(" ".join(r.tokens) for r in inp.rows(sec)) or "(defaults)"

        errors, warns = engine.validate_file(src)
        title = " / ".join(ln.strip() for ln in (inp.section("TITLE").lines if inp.section(
            "TITLE") else []) if ln.strip())
        out = [
            f"File: {src}",
            f"Title: {title or '-'}",
            f"Nodes: {cnt['JUNCTIONS']} junctions, {cnt['RESERVOIRS']} reservoirs, "
            f"{cnt['TANKS']} tanks",
            f"Links: {cnt['PIPES']} pipes ({cv} with check valve), {cnt['PUMPS']} pumps, "
            f"{cnt['VALVES']} valves {dict(sorted(vtypes.items())) if vtypes else ''}",
            f"Demand categories: {len(inp.rows('DEMANDS'))} | emitters: "
            f"{len(inp.rows('EMITTERS'))} | quality sources: {len(inp.rows('SOURCES'))}",
            f"Demand model: {_demand_model(src)}",
            f"[OPTIONS] {keyed('OPTIONS')}",
            f"[TIMES] {keyed('TIMES')}",
            f"[ENERGY] {keyed('ENERGY')}",
            f"[REACTIONS] {keyed('REACTIONS')}",
            f"Patterns ({len(pats)}): " + ", ".join(f"{k}[{v}]" for k, v in list(pats.items())[:40]),
            f"Curves ({len(curves)}): " + ", ".join(f"{k} {t} {n}pts" for k, (t, n) in
                                                     list(curves.items())[:40]),
            f"Simple controls: {cnt['CONTROLS']} | rules: {len(rules)} {rules[:30] if rules else ''}",
            "Other sections: " + ", ".join(s.name for s in inp.sections if s.name not in
                                            ("TITLE", "END")),
            ("EPANET validation: OK" if not errors else "EPANET validation ERRORS: "
             + " | ".join(errors[:10])),
        ]
        if warns:
            out.append("EPANET warnings: " + " | ".join(warns[:10]))
        return "\n".join(out)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def describe_element(file_name: str, element_id: str) -> str:
    """Everything the .inp says about one element: a node, link, pattern or curve by ID. Shows
    its data with column names, every other line that refers to it (demands, emitters, status,
    energy, reactions, quality, tags, coordinates, vertices, controls, rules) and what it is
    connected to."""
    try:
        src = resolve_inp(file_name)
        inp = InpFile.load(src)
        eid = element_id.strip()
        heads = {
            "JUNCTIONS": "ID Elev Demand Pattern", "RESERVOIRS": "ID Head Pattern",
            "TANKS": "ID Elev InitLevel MinLevel MaxLevel Diameter MinVol VolCurve Overflow",
            "PIPES": "ID Node1 Node2 Length Diameter Roughness MinorLoss Status",
            "PUMPS": "ID Node1 Node2 Parameters", "VALVES": "ID Node1 Node2 Diameter Type "
            "Setting MinorLoss", "PATTERNS": "ID Multipliers", "CURVES": "ID X Y",
        }
        out = [f"File: {src}"]
        found = False
        for sec, cols in heads.items():
            rows = inp.find(sec, eid)
            if rows:
                found = True
                out.append(f"[{sec}] {cols}")
                for r in rows:
                    out.append("  " + " ".join(r.tokens) + (f"   ;{r.comment.strip()}" if
                                                            r.comment else ""))
                if sec in ("CURVES",):
                    marker = rows[0].section.comment_before(rows[0].pos)
                    if marker:
                        out.append(f"  type marker: ;{marker}")
        refs = []
        for s in inp.sections:
            if s.name in heads and s.name not in ("PATTERNS", "CURVES"):
                for r in s.rows():
                    if r.id != eid and eid in r.tokens:
                        refs.append(f"[{s.name}] " + " ".join(r.tokens))
                continue
            if s.name in ("PATTERNS", "CURVES", "TITLE"):
                continue
            for r in s.rows():
                if eid in r.tokens:
                    refs.append(f"[{s.name}] " + " ".join(r.tokens)
                                + (f"   ;{r.comment.strip()}" if r.comment else ""))
        if not found and not refs:
            return f"'{eid}' is not a node, link, pattern or curve of {src}"
        if refs:
            out.append("Referenced in:")
            out += ["  " + x for x in refs[:80]]
            if len(refs) > 80:
                out.append(f"  ... and {len(refs) - 80} more")
        return "\n".join(out)
    except Exception as e:
        return _fail(e)


# --- Tools: editing ---------------------------------------------------------------------


@mcp.tool()
def modify_network(
    file_name: str, interventions: list[Intervention], output_path: str | None = None
) -> str:
    """Edits any input data of an EPANET network: nodes, tanks, reservoirs, pipes, pumps,
    valves of every type, demands and categories, emitters, curves, patterns, simple and
    rule-based controls, options, times, energy, water quality and reactions, map
    coordinates, vertices, labels, tags, title and descriptions (see `action`).

    Only the lines touched change; everything else in the file stays as written. All the
    interventions are applied together and EPANET validates the result: if any of them fails
    nothing is saved and the reason is returned. The result is saved as Modified_<name>.inp
    next to the original, or at `output_path` (required for a bundled example or a read-only
    folder). The original file is never changed unless output_path points to it.
    """
    try:
        src = resolve_inp(file_name)
        inp = InpFile.load(src)
        log, notes = run_actions(inp, interventions)
        save_path = _output_path(src, output_path)
        _, warns = _save_validated(inp, save_path)
        msg = f"Successfully modified -> {save_path}:\n" + "\n".join(f"• {x}" for x in log)
        if notes:
            msg += "\nNotes:\n" + "\n".join(f"• {x}" for x in notes)
        if warns:
            msg += "\nEPANET warnings: " + " | ".join(warns[:5])
        return msg
    except Exception as e:
        return f"Modification failed, nothing saved: {e}"


@mcp.tool()
def edit_inp_section(
    file_name: str,
    section: str,
    content: str,
    mode: str = "replace",
    output_path: str | None = None,
) -> str:
    """Edits one section of an .inp as raw text, for anything easier to write directly in the
    EPANET format (e.g. many controls or rules at once, a [LEAKAGE] section, a whole pattern
    table). The text is validated by EPANET before saving; if it is rejected nothing is saved.

    Args:
        file_name: Path or name of the .inp.
        section: Section name, e.g. "RULES" or "[CONTROLS]".
        content: Lines in EPANET .inp format (without the [SECTION] header).
        mode: "replace" (the section becomes `content`), "append" (adds the lines at the end
            of the section) or "delete" (removes the section; content is ignored).
        output_path: Where to save; default Modified_<name>.inp next to the original.
    """
    try:
        src = resolve_inp(file_name)
        inp = InpFile.load(src)
        name = section.strip().strip("[]").upper()
        if name not in KNOWN_SECTIONS or name == "END":
            raise EditError(f"unknown section [{name}]")
        lines = content.splitlines()
        if lines and lines[0].strip().upper() == f"[{name}]":
            lines = lines[1:]
        mode = mode.lower()
        if mode == "replace":
            inp.replace_section_lines(name, lines)
        elif mode == "append":
            inp.add_raw(name, lines)
        elif mode == "delete":
            for s in inp.sections_named(name):
                inp.sections.remove(s)
        else:
            raise EditError("mode must be replace, append or delete")
        save_path = _output_path(src, output_path)
        _, warns = _save_validated(inp, save_path)
        done = {"replace": f"replaced ({len(lines)} lines)", "append":
                f"{len(lines)} lines appended", "delete": "deleted"}[mode]
        msg = f"Successfully modified -> {save_path}:\n• [{name}] {done}"
        if warns:
            msg += "\nEPANET warnings: " + " | ".join(warns[:5])
        return msg
    except Exception as e:
        return f"Modification failed, nothing saved: {e}"


# --- Tools: results ---------------------------------------------------------------------


@mcp.tool()
def run_epanet_simulation(file_name: str) -> str:
    """Runs EPANET over the whole simulation period configured in the file ([TIMES]) with its
    own demand model (DDA or PDA) and summarises the results: minimum pressure and maximum
    pipe velocity (where and when), tanks, pumps, demand deficit, water quality and warnings.
    `file_name` can be an absolute Mac path, a Cowork folder path or the name of an example.
    Use get_node_results / get_link_results / get_tank_results for details."""
    try:
        start = time.time()
        src = resolve_inp(file_name)
        r = engine.run_cached(src)
        J, P = r.junctions, r.pipes
        lines = [
            f"Results for: {file_name}",
            f"Source Path: {src}",
            f"Nodes: {len(J)} junctions, {len(r.reservoirs)} reservoirs, {len(r.tanks)} tanks | "
            f"Pipes: {len(P)}, pumps: {len(r.pumps)}, valves: {len(r.valves)}",
        ]
        if len(r.times) == 0:
            return "\n".join(lines + [_period(r)])
        if len(J):
            pr = r.node[:, 2, J]
            k, j = np.unravel_index(np.argmin(pr), pr.shape)
            kx, jx = np.unravel_index(np.argmax(pr), pr.shape)
            pmin = (f"Min Pressure: {pr[k, j]:.2f} {r.pressure_units} ({r.node_ids[J[j]]} at "
                    f"{fmt_time(r.times[k])})")
        else:
            pmin = "Min Pressure: - (no junctions)"
        if len(P):
            vel = np.abs(r.link[:, 1, P])
            kv, jv = np.unravel_index(np.argmax(vel), vel.shape)
            vmax = (f"Max Velocity: {vel[kv, jv]:.2f} {r.velocity_unit} ({r.link_ids[P[jv]]} at "
                    f"{fmt_time(r.times[kv])})")
        else:
            vmax = "Max Velocity: - (no pipes)"
        lines.append(f"{pmin} | {vmax}")
        lines.append(f"Period: {_period(r)} | demand model: {_demand_model(src)} | flow units "
                     f"{r.flow_units}")
        if len(J):
            lines.append(f"Max Pressure: {pr[kx, jx]:.2f} {r.pressure_units} "
                         f"({r.node_ids[J[jx]]} at {fmt_time(r.times[kx])}) | junctions with "
                         f"negative pressure at some time: {int((pr.min(axis=0) < 0).sum())}")
            dem = r.node[:, 0, J]
            lines.append(f"Junction demand: average {dem.sum(axis=1).mean():.2f}, peak "
                         f"{dem.sum(axis=1).max():.2f} {r.flow_units}")
            if "deficit" in r.extra_node:
                dfc = r.extra_node["deficit"][:, J]
                full = r.extra_node["full_demand"][:, J]
                if dfc.max() > 1e-6:
                    share = dfc.sum() / max(full.sum(), 1e-12) * 100
                    kd, jd = np.unravel_index(np.argmax(dfc), dfc.shape)
                    lines.append(f"Demand deficit (PDA): {share:.1f}% of the required demand not "
                                 f"served; worst {r.node_ids[J[jd]]} {dfc[kd, jd]:.2f} "
                                 f"{r.flow_units} at {fmt_time(r.times[kd])}")
        for i in r.tanks[:10]:
            lv = r.node[:, 1, i] - r.elevation[i]
            nid = r.node_ids[i]
            lo, hi = r.tank_min_level.get(nid, 0), r.tank_max_level.get(nid, 0)
            pct = (lv - lo) / (hi - lo) * 100 if hi > lo else lv * 0
            lines.append(f"Tank {nid}: level {lv.min():.2f}-{lv.max():.2f} {r.length_unit} "
                         f"(start {lv[0]:.2f}, end {lv[-1]:.2f}; {int(round(pct.min()))}-"
                         f"{int(round(pct.max()))}% "
                         f"between min and max level)")
        if len(r.tanks) > 10:
            lines.append(f"... and {len(r.tanks) - 10} more tanks (get_tank_results)")
        for e in r.energy[:10]:
            lines.append(f"Pump {e['pump']}: on {e['utilization']:.0f}% of the time, average "
                         f"{e['avg_kw']:.2f} kW, efficiency {e['efficiency']:.1f}%, cost/day "
                         f"{e['cost_per_day']:.2f}")
        if r.quality_type != "NONE":
            q = r.node[:, 3, :]
            lines.append(f"Water quality ({r.quality_type} {r.chem_name} {r.quality_unit}): "
                         f"{q.min():.3f}-{q.max():.3f} over nodes and period")
        if r.step_warnings:
            kinds = sorted({c for _, c in r.step_warnings})
            lines.append(f"Warnings at {len(r.step_warnings)} hydraulic steps: "
                         + "; ".join(engine.WARNINGS.get(c, str(c)) for c in kinds)
                         + " (details: get_status_report)")
        lines.append(f"({time.time() - start:.1f} s)")
        return "\n".join(lines)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_pressures_less_than(file_name: str, threshold: float, max_results: int = 100) -> str:
    """Junctions whose pressure falls below `threshold` (units of the .inp: m or psi) at any
    reporting time of the simulation period; gives each one's minimum pressure and when."""
    try:
        r = _results(file_name)
        J = r.junctions
        pr = r.node[:, 2, J]
        pmin, kmin = pr.min(axis=0), pr.argmin(axis=0)
        hits = sorted(np.where(pmin < threshold)[0], key=lambda i: pmin[i])
        if not hits:
            return f"None found. (minimum {pmin.min():.2f} {r.pressure_units}; {_period(r)})" \
                if len(J) else "None found. (no junctions)"
        shown = hits[:max_results]
        report = {r.node_ids[J[i]]: round(float(pmin[i]), 2) for i in shown}
        when = {r.node_ids[J[i]]: fmt_time(r.times[kmin[i]]) for i in shown}
        out = f"Nodes under {threshold} in {file_name}: {report}\nTime of minimum: {when}\n" \
              f"({len(hits)} junctions; {_period(r)}; pressure in {r.pressure_units})"
        if len(hits) > len(shown):
            out += f"\nShowing the {len(shown)} lowest; raise max_results to see more."
        return out
    except Exception as e:
        return _fail(e)


def _pipe_vmax(r: Results):
    P = r.pipes
    v = np.abs(r.link[:, 1, P])
    return P, v.max(axis=0), v.argmax(axis=0)


@mcp.tool()
def get_pipes_over(file_name: str, threshold: float, max_results: int = 100) -> str:
    """Pipes (not pumps or valves) whose velocity exceeds `threshold` (m/s or ft/s) at any
    reporting time of the simulation period, with their maximum velocity and when."""
    try:
        r = _results(file_name)
        P, vmax, kmax = _pipe_vmax(r)
        hits = sorted(np.where(vmax > threshold)[0], key=lambda i: -vmax[i])
        if not hits:
            return f"None found. ({_period(r)})"
        shown = hits[:max_results]
        report = {r.link_ids[P[i]]: round(float(vmax[i]), 2) for i in shown}
        when = {r.link_ids[P[i]]: fmt_time(r.times[kmax[i]]) for i in shown}
        out = (f"Pipes over {threshold} in {file_name}: {report}\nTime of maximum: {when}\n"
               f"({len(hits)} pipes; {_period(r)}; velocity in {r.velocity_unit})")
        if len(hits) > len(shown):
            out += f"\nShowing the {len(shown)} fastest; raise max_results to see more."
        return out
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_pipes_under(file_name: str, threshold: float, include_zero_flow: bool = False,
                    max_results: int = 100) -> str:
    """Pipes (not pumps or valves) whose velocity never reaches `threshold` (m/s or ft/s)
    during the simulation period: their maximum velocity is below it.

    Args:
        file_name: Path or name of the .inp file.
        threshold: Velocity limit, e.g. 0.5.
        include_zero_flow: If True, also lists pipes with no flow during the whole period
            (closed branches, dead ends); by default they are only counted.
        max_results: Maximum number of pipes listed.
    """
    try:
        r = _results(file_name)
        P, vmax, _ = _pipe_vmax(r)
        zero = int((vmax == 0).sum())
        hits = [i for i in np.argsort(vmax, kind="stable") if vmax[i] < threshold
                and (include_zero_flow or vmax[i] > 0)]
        shown = hits[:max_results]
        report = {r.link_ids[P[i]]: round(float(vmax[i]), 2) for i in shown}
        found = (f"Pipes under {threshold} in {file_name}: {report}\n(maximum velocity over the "
                 f"period, {r.velocity_unit}; {len(hits)} pipes; {_period(r)})"
                 if report else f"None found. ({_period(r)})")
        if len(hits) > len(shown):
            found += f"\nShowing the {len(shown)} slowest; raise max_results to see more."
        return f"{found}\nPipes with zero flow: {zero}"
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_node_results(
    file_name: str,
    node_ids: list[str] | None = None,
    parameters: list[str] | None = None,
    statistic: str = "summary",
    time: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    node_type: str = "all",
    sort_by: str | None = None,
    offset: int = 0,
    max_rows: int = 50,
    every: int = 1,
) -> str:
    """Node results over the simulation period: pressure, hydraulic head, actual demand,
    water quality (chemical concentration such as chlorine, water age or source trace), and
    for junctions the required demand, demand deficit (PDA), consumer demand delivered,
    emitter flow and leakage; for tanks the level and volume.

    Args:
        file_name: Path or name of the .inp.
        node_ids: Nodes to report (default all, limited by max_rows).
        parameters: Any of pressure, head, demand, quality, full_demand, deficit, demand_flow,
            emitter_flow, leakage, level, volume (default pressure, head, demand).
        statistic: "summary" (min with time, average, max with time), "min", "max",
            "average", "range", "series" (time series, one row per reporting time) or
            "at_time" (values at `time`).
        time: For at_time, elapsed time such as "7:00".
        start_time / end_time: Limit the analysis to a time window, e.g. "24:00"-"48:00".
        node_type: all, junction, tank or reservoir.
        sort_by: Order rows by "<parameter>:<min|max|average|range>", e.g. "pressure:min"
            (lowest first) or "deficit:max" (highest first).
        offset / max_rows: Paging of the rows.
        every: For series, keep one reporting time out of `every`.
    """
    try:
        r = _results(file_name)
        params = parameters or ["pressure", "head", "demand"]
        bad = [p for p in params if p not in NODE_PARAMS]
        if bad:
            return f"Error: unknown parameters {bad}; use {', '.join(NODE_PARAMS)}"
        if statistic not in STATS:
            return f"Error: statistic must be one of {', '.join(STATS)}"
        types = {"all": ("JUNCTION", "TANK", "RESERVOIR"), "junction": ("JUNCTION",),
                 "tank": ("TANK",), "reservoir": ("RESERVOIR",)}.get(node_type.lower())
        if types is None:
            return "Error: node_type must be all, junction, tank or reservoir"
        ids = _ids(node_ids)
        sel = [r.node_index(i) for i in ids] if ids else list(r.nodes_of(*types))
        if not sel:
            return "No nodes of that type."
        k = _window(r, start_time, end_time)
        return _table(r, "node", sel, params, statistic, k, time, sort_by, offset, max_rows,
                      every, 3000)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_link_results(
    file_name: str,
    link_ids: list[str] | None = None,
    parameters: list[str] | None = None,
    statistic: str = "summary",
    time: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    link_type: str = "all",
    sort_by: str | None = None,
    offset: int = 0,
    max_rows: int = 50,
    every: int = 1,
) -> str:
    """Link results over the simulation period: flow rate, velocity, unit headloss (head loss
    per 1000 length units in pipes, head gain/loss in pumps and valves), link status
    (open/closed/active...), setting (pump speed, valve setting), water quality, reaction
    rate, Darcy-Weisbach friction factor (f-factor), pump power and efficiency, pipe leakage.

    Args:
        file_name: Path or name of the .inp.
        link_ids: Links to report (default all, limited by max_rows).
        parameters: Any of flow, velocity, headloss, status, setting, quality, reaction_rate,
            friction_factor, power, efficiency, leakage (default flow, velocity, headloss).
        statistic: "summary", "min", "max", "average", "range", "series" or "at_time".
        time: For at_time, elapsed time such as "7:00".
        start_time / end_time: Limit the analysis to a time window.
        link_type: all, pipe, pump or valve.
        sort_by: "<parameter>:<min|max|average|range>", e.g. "velocity:max".
        offset / max_rows: Paging of the rows.
        every: For series, keep one reporting time out of `every`.
    """
    try:
        r = _results(file_name)
        params = parameters or ["flow", "velocity", "headloss"]
        bad = [p for p in params if p not in LINK_PARAMS]
        if bad:
            return f"Error: unknown parameters {bad}; use {', '.join(LINK_PARAMS)}"
        if statistic not in STATS:
            return f"Error: statistic must be one of {', '.join(STATS)}"
        groups = {"all": None, "pipe": r.pipes, "pump": r.pumps, "valve": r.valves}
        if link_type.lower() not in groups:
            return "Error: link_type must be all, pipe, pump or valve"
        ids = _ids(link_ids)
        if ids:
            sel = [r.link_index(i) for i in ids]
        else:
            g = groups[link_type.lower()]
            sel = list(range(len(r.link_ids))) if g is None else list(g)
        if not sel:
            return "No links of that type."
        k = _window(r, start_time, end_time)
        return _table(r, "link", sel, params, statistic, k, time, sort_by, offset, max_rows,
                      every, 3000)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_tank_results(
    file_name: str,
    tank_ids: list[str] | None = None,
    statistic: str = "summary",
    every: int = 1,
) -> str:
    """Tank level over the simulation period: water level, volume, percentage of filling
    between minimum and maximum level, net inflow (positive = filling) and whether each tank
    empties or overflows.

    Args:
        file_name: Path or name of the .inp.
        tank_ids: Tanks to report (default all).
        statistic: "summary" or "series" (one row per reporting time).
        every: For series, keep one reporting time out of `every`.
    """
    try:
        r = _results(file_name)
        ids = _ids(tank_ids)
        sel = [r.node_index(i) for i in ids] if ids else list(r.tanks)
        for i in sel:
            if r.node_types[i] != "TANK":
                return f"Error: '{r.node_ids[i]}' is a {r.node_types[i].lower()}, not a tank"
        if not sel:
            return "The network has no tanks."
        lines = [f"Tanks ({_period(r)}; level in {r.length_unit}, volume "
                 f"{'m3' if r.si else 'ft3'}, inflow {r.flow_units})"]
        for i in sel:
            nid = r.node_ids[i]
            lv = r.node[:, 1, i] - r.elevation[i]
            vol = r.extra_node["tank_volume"][:, i]
            q = r.node[:, 0, i]
            lo, hi = r.tank_min_level[nid], r.tank_max_level[nid]
            pct = (lv - lo) / (hi - lo) * 100 if hi > lo else np.zeros_like(lv)
            if statistic == "series":
                lines.append(f"{nid}: time | level | volume | % full | inflow")
                for j in range(0, len(r.times), max(1, every)):
                    lines.append(f"  {fmt_time(r.times[j])} | {lv[j]:.3f} | {vol[j]:.1f} | "
                                 f"{pct[j]:.1f} | {q[j]:.3f}")
            else:
                empty = int((lv <= lo + 1e-3).sum())
                full = int((lv >= hi - 1e-3).sum())
                lines.append(
                    f"{nid}: level min {lv.min():.3f} ({fmt_time(r.times[lv.argmin()])}) / max "
                    f"{lv.max():.3f} ({fmt_time(r.times[lv.argmax()])}); start {lv[0]:.3f}, end "
                    f"{lv[-1]:.3f} (net change {lv[-1] - lv[0]:+.3f}); filling "
                    f"{pct.min():.1f}-{pct.max():.1f}% of [{lo:.2f}, {hi:.2f}]; volume "
                    f"{vol.min():.1f}-{vol.max():.1f} of {r.tank_max_volume[nid]:.1f}; inflow "
                    f"{q.min():.3f} to {q.max():.3f}; at min level in {empty} and at max level "
                    f"in {full} of {len(lv)} reporting times")
        return "\n".join(lines)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_energy_report(file_name: str) -> str:
    """Pump energy report as EPANET computes it over the simulation period: percent
    utilization, average efficiency, kWh per m3 (or per million gallons), average and peak
    kW, cost per day, energy used (kWh) and the demand charge."""
    try:
        r = _results(file_name)
        if not r.energy:
            return "The network has no pumps."
        hours = max(r.duration, 0) / 3600 or 0
        per = "kWh/m3" if r.si else "kWh/MG"
        lines = [f"Energy report ({_period(r)}; simulated {hours:g} h)",
                 f"pump | utilization % | avg efficiency % | {per} | avg kW | peak kW | "
                 f"cost/day | energy kWh"]
        tot_cost = tot_kwh = 0.0
        for e in r.energy:
            kwh = e["avg_kw"] * e["utilization"] / 100 * hours
            tot_kwh += kwh
            tot_cost += e["cost_per_day"]
            lines.append(f"{e['pump']} | {e['utilization']:.2f} | {e['efficiency']:.2f} | "
                         f"{e['kwh_per_volume']:.4f} | {e['avg_kw']:.2f} | {e['peak_kw']:.2f} | "
                         f"{e['cost_per_day']:.2f} | {kwh:.1f}")
        lines.append(f"Total cost/day {tot_cost:.2f} | demand charge (peak kW x DEMAND CHARGE) "
                     f"{r.peak_demand_charge:.2f} | "
                     f"total energy {tot_kwh:.1f} kWh")
        if hours == 0:
            lines.append("Note: single-period run (DURATION 0): the figures are instantaneous.")
        return "\n".join(lines)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_reaction_report(file_name: str) -> str:
    """Water quality reaction report: average reaction rates in the bulk flow, at the pipe
    walls and in tanks, and the mass inflow from sources, as EPANET computes them for a
    CHEMICAL quality analysis ([OPTIONS] QUALITY and [REACTIONS])."""
    try:
        r = _results(file_name)
        if r.quality_type != "CHEMICAL":
            return (f"No reaction report: the quality analysis is {r.quality_type} (it needs "
                    "QUALITY <chemical> <units> in [OPTIONS], e.g. set_option QUALITY 'Chlorine "
                    "mg/L')")
        x = r.reactions
        total = x["bulk"] + x["wall"] + x["tank"]
        unit = "mg/h" if r.chem_units.lower().startswith("mg") else "ug/h" if \
            r.chem_units.lower().startswith("ug") else "mass/h"

        def pct(v):
            return f"{100 * v / total:.1f}%" if total else "-"

        return "\n".join([
            f"Reaction report for {r.chem_name} ({r.chem_units}), {_period(r)}",
            f"Average reaction rates ({unit}):",
            f"  bulk  {x['bulk']:.4g}  ({pct(x['bulk'])})",
            f"  wall  {x['wall']:.4g}  ({pct(x['wall'])})",
            f"  tanks {x['tank']:.4g}  ({pct(x['tank'])})",
            f"  total {total:.4g}",
            f"Average source inflow: {x['source_inflow']:.4g} {unit}",
        ])
    except Exception as e:
        return _fail(e)


@mcp.tool()
def get_status_report(file_name: str, contains: str | None = None, max_lines: int = 150) -> str:
    """EPANET's status report for the simulation: changes of state of pumps, valves, pipes and
    tanks over time (with the control or rule that caused them), convergence messages and
    every warning (negative pressures, unbalanced system, valves or pumps that cannot deliver,
    disconnected nodes). Starts with a count of warnings by type.

    Args:
        file_name: Path or name of the .inp.
        contains: Keep only lines containing this text (e.g. "PUMP1", "WARNING", "Tank").
        max_lines: Maximum number of lines returned.
    """
    try:
        r = _results(file_name)
        body = []
        on = False
        for line in r.report_text.splitlines():
            s = line.strip()
            if s.startswith("Hydraulic Status"):
                on = True
                continue
            if not on or not s or set(s) <= {"-"}:
                continue
            if s.startswith(("Analysis ended", "Page ")):
                continue
            body.append(s)
        warns: dict[str, int] = {}
        for s in body:
            if s.upper().startswith("WARNING"):
                key = re.sub(r"\s+at\s+[\d:]+\s+hrs\.?$", "", s)
                warns[key] = warns.get(key, 0) + 1
        if contains:
            body = [s for s in body if contains.lower() in s.lower()]
        head = [f"Status report ({_period(r)})"]
        if warns:
            head.append("Warnings by type: " + " | ".join(f"{k} ×{v}" for k, v in warns.items()))
        else:
            head.append("No warnings.")
        out = head + body[:max_lines]
        if len(body) > max_lines:
            out.append(f"... {len(body) - max_lines} more lines (use contains= or max_lines)")
        return "\n".join(out)
    except Exception as e:
        return _fail(e)


_TO_VOL = {"LPS": 3.6, "LPM": 0.06, "MLD": 1000 / 24, "CMH": 1.0, "CMD": 1 / 24, "CMS": 3600,
           "CFS": 26929.9, "GPM": 60.0, "MGD": 1e6 / 24, "IMGD": 1.20095e6 / 24,
           "AFD": 325851 / 24}


@mcp.tool()
def get_system_balance(file_name: str, statistic: str = "summary", every: int = 1) -> str:
    """System flow balance over the simulation period: water supplied by reservoirs, net flow
    into tanks (storage), consumer demand delivered, emitter flow, leakage, required demand
    and demand deficit, as flows and as volumes.

    Args:
        file_name: Path or name of the .inp.
        statistic: "summary" (averages, peaks and volumes) or "series" (one row per
            reporting time).
        every: For series, keep one reporting time out of `every`.
    """
    try:
        r = _results(file_name)
        J, T, R = r.junctions, r.tanks, r.reservoirs
        dem = r.node[:, 0, :]
        terms = {
            "supply": -dem[:, R].sum(axis=1) if len(R) else np.zeros(len(r.times)),
            "to_tanks": dem[:, T].sum(axis=1) if len(T) else np.zeros(len(r.times)),
            "junction_outflow": dem[:, J].sum(axis=1),
        }
        for k in ("demand_flow", "emitter_flow", "leakage", "full_demand", "deficit"):
            if k in r.extra_node:
                terms[k] = r.extra_node[k][:, J].sum(axis=1)
        names = {"supply": "supplied by reservoirs", "to_tanks": "net into tanks",
                 "junction_outflow": "junction outflow", "demand_flow": "consumer demand "
                 "delivered", "emitter_flow": "emitter flow", "leakage": "leakage",
                 "full_demand": "required demand", "deficit": "demand deficit"}
        if statistic == "series":
            keys = list(terms)
            lines = [f"System balance ({r.flow_units}; {_period(r)})",
                     "time | " + " | ".join(keys)]
            for j in range(0, len(r.times), max(1, every)):
                lines.append(f"{fmt_time(r.times[j])} | "
                             + " | ".join(f"{terms[k][j]:.3f}" for k in keys))
            return "\n".join(lines)
        hours = (r.times - r.times[0]) / 3600
        multi = len(r.times) > 1
        f = _TO_VOL.get(r.flow_units, 1.0)
        vunit = "m3" if r.si else ("ft3" if r.flow_units == "CFS" else "gal")
        if r.flow_units == "CFS":
            f = 3600
        lines = [f"System flow balance ({_period(r)}; flows in {r.flow_units})",
                 f"term | average | peak | volume ({vunit})"]
        for k, v in terms.items():
            vol = float(np.trapezoid(v, hours)) * f if multi else 0
            lines.append(f"{names[k]} | {v.mean():.3f} | {v.max():.3f} | "
                         + (f"{vol:.1f}" if multi else "-"))
        resid = terms["supply"] - terms["to_tanks"] - terms["junction_outflow"]
        lines.append(f"balance error (supply - tanks - outflow): max {np.abs(resid).max():.4f}")
        if multi:
            lines.append("Volumes integrate the reporting-time flows over the reporting window "
                         "(trapezoidal rule).")
        return "\n".join(lines)
    except Exception as e:
        return _fail(e)


@mcp.tool()
def compare_with_observations(file_name: str, observations: list[Observation]) -> str:
    """Calibration report: compares field measurements (pressure, head, demand, quality,
    tank level, flow or velocity at given times) with the simulated values, interpolated
    between reporting times, like EPANET's calibration report: per location number of
    observations, mean observed, mean simulated, mean absolute error and RMS error, plus the
    correlation between means for the whole network."""
    try:
        r = _results(file_name)
        if len(r.times) == 0:
            return "No reporting periods to compare with."
        by_loc: dict[tuple, list] = {}
        for o in observations:
            if o.parameter in ("flow", "velocity"):
                i = r.link_index(o.location)
                series = np.abs(_link_values(r, o.parameter)[:, i])
                obs = abs(o.value)
            else:
                i = r.node_index(o.location)
                p = "level" if o.parameter == "level" else o.parameter
                if p == "level" and r.node_types[i] != "TANK":
                    return f"Error: '{o.location}' is not a tank (level is only for tanks)"
                series = _node_values(r, p)[:, i]
                obs = o.value
            t = parse_time(o.time)
            sim = float(np.interp(t, r.times, series))
            by_loc.setdefault((o.location, o.parameter), []).append((obs, sim))
        lines = [f"Calibration report ({_period(r)})",
                 "location | parameter | n | mean observed | mean simulated | mean abs error | "
                 "RMS error"]
        means_o, means_s, all_err = [], [], []
        for (loc, par), pairs in by_loc.items():
            o = np.array([p[0] for p in pairs])
            s = np.array([p[1] for p in pairs])
            err = s - o
            all_err += list(err)
            means_o.append(o.mean())
            means_s.append(s.mean())
            lines.append(f"{loc} | {par} | {len(o)} | {o.mean():.3f} | {s.mean():.3f} | "
                         f"{np.abs(err).mean():.3f} | {math.sqrt((err ** 2).mean()):.3f}")
        e = np.array(all_err)
        corr = (float(np.corrcoef(means_o, means_s)[0, 1]) if len(means_o) > 2
                and np.std(means_o) > 0 and np.std(means_s) > 0 else float("nan"))
        lines.append(f"Network: {len(e)} observations | mean abs error {np.abs(e).mean():.3f} | "
                     f"RMS error {math.sqrt((e ** 2).mean()):.3f} | correlation between means "
                     f"{_n(corr, 3)}")
        return "\n".join(lines)
    except Exception as e:
        return _fail(e)
