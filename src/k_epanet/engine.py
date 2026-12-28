"""Thin ctypes layer over the EPANET toolkit bundled with epyt.

Everything goes through project handles (EN_createproject), so nothing here touches the
global project epyt uses. A run solves hydraulics step by step (to read what the binary
output file does not keep: PDA deficit, emitter and leakage flow, tank volume, pump power),
then water quality, writes EPANET's own report and reads the binary output file, which holds
every reporting period of the whole simulation as EPANET defines it in [TIMES].
"""

import ctypes
import os
import re
import shutil
import struct
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- library ---------------------------------------------------------------------------

_LIB = None
_LOCK = threading.Lock()


@contextmanager
def _workdir(path: Path):
    """Run EPANET with `path` as working directory. EPANET 2.2 creates its scratch files
    (hydraulics, temporary output) in the working directory, which may be read-only when an
    MCP client starts the server (e.g. "/" on macOS). Use it inside _LOCK: chdir is global."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _lib_path() -> str:
    try:
        from epyt.src.epanetapi import _DEFAULT_LIB_PATH  # type: ignore

        if _DEFAULT_LIB_PATH and Path(_DEFAULT_LIB_PATH).exists():
            return _DEFAULT_LIB_PATH
    except Exception:
        pass
    import epyt

    base = Path(epyt.__file__).parent / "libraries"
    for sub, name in (("mac", "libepanet2.dylib"), ("glnx", "libepanet2.so"), ("win", "epanet2.dll")):
        p = base / sub / name
        if p.exists():
            return str(p)
    raise RuntimeError("EPANET library not found inside epyt")


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(_lib_path())
        vp, cp, ci = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        L.EN_createproject.argtypes = [ctypes.POINTER(vp)]
        L.EN_deleteproject.argtypes = [vp]
        L.EN_open.argtypes = [vp, cp, cp, cp]
        L.EN_close.argtypes = [vp]
        L.EN_setreport.argtypes = [vp, cp]
        L.EN_openH.argtypes = [vp]
        L.EN_initH.argtypes = [vp, ci]
        L.EN_runH.argtypes = [vp, ctypes.POINTER(ctypes.c_long)]
        L.EN_nextH.argtypes = [vp, ctypes.POINTER(ctypes.c_long)]
        L.EN_closeH.argtypes = [vp]
        L.EN_solveQ.argtypes = [vp]
        L.EN_report.argtypes = [vp]
        L.EN_geterror.argtypes = [ci, cp, ci]
        L.EN_getcount.argtypes = [vp, ci, ctypes.POINTER(ci)]
        L.EN_gettimeparam.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_long)]
        L.EN_settimeparam.argtypes = [vp, ci, ctypes.c_long]
        L.EN_getnodevalues.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_double)]
        L.EN_getlinkvalues.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_double)]
        L.EN_getnodetype.argtypes = [vp, ci, ctypes.POINTER(ci)]
        L.EN_getlinktype.argtypes = [vp, ci, ctypes.POINTER(ci)]
        L.EN_getoption.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_double)]
        L.EN_getstatistic.argtypes = [vp, ci, ctypes.POINTER(ctypes.c_double)]
        _LIB = L
    return _LIB


def error_text(code: int) -> str:
    buf = ctypes.create_string_buffer(256)
    lib().EN_geterror(code, buf, 255)
    text = buf.value.decode("latin-1").strip()
    return re.sub(r"^(?:Error|Warning)\s+\d+:\s*", "", text) or f"EPANET error {code}"


class EpanetError(Exception):
    pass


# --- constants -------------------------------------------------------------------------

FLOW_UNITS = ["CFS", "GPM", "MGD", "IMGD", "AFD", "LPS", "LPM", "MLD", "CMH", "CMD", "CMS"]
SI_FLOW = {"LPS", "LPM", "MLD", "CMH", "CMD", "CMS"}
PRESSURE_UNITS = ["psi", "kPa", "m", "bar", "ft"]
QUALITY_TYPES = ["NONE", "CHEMICAL", "AGE", "TRACE"]
LINK_TYPES = ["CV", "PIPE", "PUMP", "PRV", "PSV", "PBV", "FCV", "TCV", "GPV", "PCV"]
LINK_STATUS = {
    0: "CLOSED (max head exceeded)",
    1: "TEMPORARILY CLOSED",
    2: "CLOSED",
    3: "OPEN",
    4: "ACTIVE",
    5: "OPEN (max flow exceeded)",
    6: "OPEN (flow setting not met)",
    7: "OPEN (pressure setting not met)",
}
WARNINGS = {
    1: "system hydraulically unbalanced",
    2: "system may be hydraulically unstable",
    3: "system disconnected",
    4: "pumps cannot deliver enough flow or head",
    5: "valves cannot deliver enough flow or pressure",
    6: "system has negative pressures",
}

NODE_VARS = ["demand", "head", "pressure", "quality"]
LINK_VARS = ["flow", "velocity", "headloss", "quality", "status", "setting", "reaction_rate",
             "friction_factor"]


# --- validation ------------------------------------------------------------------------


def _read_report(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _report_messages(rpt: str) -> list[str]:
    out = []
    for line in rpt.splitlines():
        s = line.strip()
        if s.startswith(("Error", "WARNING", "Warning")) or s.startswith("ERROR"):
            out.append(s)
    return out


def _structure_errors(path: Path) -> list[str]:
    """What EPANET silently accepts but is not a usable network."""
    from .inpfile import InpFile

    inp = InpFile.load(path)
    errs = []
    stray = [ln.strip() for ln in inp.preamble if ln.strip() and not ln.strip().startswith(";")]
    if stray:
        errs.append(f"text before the first [SECTION]: {stray[0][:60]!r}")
    if not any(inp.rows(s) for s in ("JUNCTIONS", "RESERVOIRS", "TANKS")):
        errs.append("the file has no nodes ([JUNCTIONS], [RESERVOIRS] or [TANKS])")
    return errs


def validate_file(path: Path) -> tuple[list[str], list[str]]:
    """Open `path` with the EPANET toolkit. Returns (errors, warnings); no errors = valid."""
    path = Path(path)
    structural = _structure_errors(path)
    if structural:
        return structural, []
    tmp = Path(tempfile.mkdtemp(prefix="k-epanet-v-"))
    L = lib()
    try:
        inp = tmp / "network.inp"
        shutil.copyfile(path, inp)
        rpt = tmp / "network.rpt"
        ph = ctypes.c_void_p()
        with _LOCK, _workdir(tmp):
            L.EN_createproject(ctypes.byref(ph))
            try:
                code = L.EN_open(ph, str(inp).encode(), str(rpt).encode(), b"")
                hyd_err, run_code = 0, 0
                if code <= 100:
                    # Some checks (valve connections, curves) only run when hydraulics start.
                    hyd_err = L.EN_openH(ph)
                    if hyd_err <= 100:
                        hyd_err = L.EN_initH(ph, 0)
                    if hyd_err <= 100:
                        t = ctypes.c_long()
                        run_code = L.EN_runH(ph, ctypes.byref(t))
                    L.EN_closeH(ph)
                L.EN_close(ph)
            finally:
                L.EN_deleteproject(ph)
        msgs = [re.sub(r"^(Error \d+:\s*)\1", r"\1", m) for m in
                _report_messages(_read_report(rpt))]

        def code_of(m):
            mm = re.match(r"(?i)error\s+(\d+)", m)
            return int(mm.group(1)) if mm else 0

        # 2xx/3xx are input errors; 1xx are solver failures (the file itself is valid)
        # A network still being built (unconnected nodes) is a valid file that cannot run yet
        pending = [m for m in msgs if code_of(m) in (233, 234)]
        errors = [m for m in msgs if code_of(m) >= 200 and m not in pending]
        warns = [m for m in msgs if code_of(m) < 200 and not m.lower().startswith("error")]
        warns += [f"cannot be simulated yet: {m}" for m in pending]
        solver = [m for m in msgs if 100 <= code_of(m) < 200]
        specific = [m for m in errors if not m.startswith("Error 200")]
        if specific:
            errors = specific
        if code > 100 and not specific:
            errors.append(f"Error {code}: {error_text(code)}")
        elif 0 < code <= 100:
            warns.append(f"Warning {code}: {error_text(code)}")
        if hyd_err in (233, 234):
            pass
        elif hyd_err >= 200:
            errors.append(f"Error {hyd_err}: {error_text(hyd_err)}")
        elif hyd_err > 100 and not errors:
            warns.append(f"the hydraulic solver cannot start (Error {hyd_err}: "
                         f"{error_text(hyd_err)})")
        if run_code > 100 and not errors:
            warns.append(f"the hydraulics cannot be solved at the first time step (Error "
                         f"{run_code}: {error_text(run_code)})")
        elif run_code:
            warns.append(f"first time step: {WARNINGS.get(run_code, error_text(run_code))}")
        if solver and not errors and run_code <= 100:
            warns += solver
        return list(dict.fromkeys(errors)), list(dict.fromkeys(warns))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def validate_text(text: str, encoding: str = "utf-8") -> tuple[list[str], list[str]]:
    tmp = Path(tempfile.mkdtemp(prefix="k-epanet-t-"))
    try:
        p = tmp / "network.inp"
        p.write_bytes(text.encode(encoding, errors="replace"))
        return validate_file(p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- results ---------------------------------------------------------------------------


@dataclass
class Results:
    source: Path
    flow_units: str
    pressure_units: str
    quality_type: str
    chem_name: str
    chem_units: str
    trace_node: str
    report_start: int
    report_step: int
    duration: int
    times: np.ndarray  # seconds, one per reporting period
    node_ids: list[str]
    node_types: list[str]  # JUNCTION / RESERVOIR / TANK
    elevation: np.ndarray
    link_ids: list[str]
    link_types: list[str]
    link_from: list[str]
    link_to: list[str]
    length: np.ndarray
    diameter: np.ndarray
    node: np.ndarray  # [period, 4, nnodes]  demand, head, pressure, quality
    link: np.ndarray  # [period, 8, nlinks]  flow, velocity, headloss, quality, status, ...
    extra_node: dict = field(default_factory=dict)  # name -> [period, nnodes]
    extra_link: dict = field(default_factory=dict)  # name -> [period, nlinks]
    tank_min_level: dict = field(default_factory=dict)
    tank_max_level: dict = field(default_factory=dict)
    tank_max_volume: dict = field(default_factory=dict)
    energy: list = field(default_factory=list)  # dicts per pump
    peak_demand_charge: float = 0.0
    reactions: dict = field(default_factory=dict)
    warning_flag: int = 0
    step_warnings: list = field(default_factory=list)  # (time, code)
    report_text: str = ""
    run_error: str = ""
    demand_model: str = "DDA"

    @property
    def si(self) -> bool:
        return self.flow_units in SI_FLOW

    @property
    def length_unit(self) -> str:
        return "m" if self.si else "ft"

    @property
    def velocity_unit(self) -> str:
        return "m/s" if self.si else "ft/s"

    @property
    def headloss_unit(self) -> str:
        return "m/km" if self.si else "ft/kft"

    @property
    def quality_unit(self) -> str:
        if self.quality_type == "AGE":
            return "hours"
        if self.quality_type == "TRACE":
            return "%"
        return self.chem_units or ""

    def node_index(self, nid: str) -> int:
        try:
            return self._nidx[nid]
        except AttributeError:
            self._nidx = {n: i for i, n in enumerate(self.node_ids)}
            self._nidx.update({n.upper(): i for i, n in enumerate(self.node_ids)})
            return self.node_index(nid)
        except KeyError:
            if nid.upper() in self._nidx:
                return self._nidx[nid.upper()]
            raise KeyError(f"node '{nid}' does not exist") from None

    def link_index(self, lid: str) -> int:
        try:
            return self._lidx[lid]
        except AttributeError:
            self._lidx = {n: i for i, n in enumerate(self.link_ids)}
            self._lidx.update({n.upper(): i for i, n in enumerate(self.link_ids)})
            return self.link_index(lid)
        except KeyError:
            if lid.upper() in self._lidx:
                return self._lidx[lid.upper()]
            raise KeyError(f"link '{lid}' does not exist") from None

    def nodes_of(self, *types: str) -> np.ndarray:
        return np.array([i for i, t in enumerate(self.node_types) if t in types], dtype=int)

    def links_of(self, *types: str) -> np.ndarray:
        return np.array([i for i, t in enumerate(self.link_types) if t in types], dtype=int)

    @property
    def junctions(self) -> np.ndarray:
        return self.nodes_of("JUNCTION")

    @property
    def tanks(self) -> np.ndarray:
        return self.nodes_of("TANK")

    @property
    def reservoirs(self) -> np.ndarray:
        return self.nodes_of("RESERVOIR")

    @property
    def pipes(self) -> np.ndarray:
        return self.links_of("PIPE", "CV")

    @property
    def pumps(self) -> np.ndarray:
        return self.links_of("PUMP")

    @property
    def valves(self) -> np.ndarray:
        return self.links_of("PRV", "PSV", "PBV", "FCV", "TCV", "GPV", "PCV")


def _fixed(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("latin-1").strip()


def _read_output(path: Path, res_kwargs: dict) -> dict:
    data = path.read_bytes()
    if len(data) < 884:
        raise EpanetError("EPANET produced no results (empty binary output file)")
    h = struct.unpack("15i", data[:60])
    magic, _ver, nn, nt, nl, npump, _nv, qual, trace, funits, punits, _stat, rstart, rstep, dur = h
    tail = struct.unpack("4f3i", data[-28:])
    if tail[-1] != magic:
        raise EpanetError("EPANET binary output file is incomplete (simulation stopped)")
    pos = 60 + 240
    pos += 520
    chem = _fixed(data[pos:pos + 32])
    cunits = _fixed(data[pos + 32:pos + 64])
    pos += 64
    node_ids = [_fixed(data[pos + 32 * i:pos + 32 * (i + 1)]) for i in range(nn)]
    pos += 32 * nn
    link_ids = [_fixed(data[pos + 32 * i:pos + 32 * (i + 1)]) for i in range(nl)]
    pos += 32 * nl
    ints = np.frombuffer(data, dtype="<i4", count=3 * nl, offset=pos)
    head_n, tail_n, ltype = ints[:nl], ints[nl:2 * nl], ints[2 * nl:]
    pos += 12 * nl
    tank_idx = np.frombuffer(data, dtype="<i4", count=nt, offset=pos)
    pos += 4 * nt
    tank_area = np.frombuffer(data, dtype="<f4", count=nt, offset=pos)
    pos += 4 * nt
    elev = np.frombuffer(data, dtype="<f4", count=nn, offset=pos).astype(float)
    pos += 4 * nn
    length = np.frombuffer(data, dtype="<f4", count=nl, offset=pos).astype(float)
    pos += 4 * nl
    diam = np.frombuffer(data, dtype="<f4", count=nl, offset=pos).astype(float)
    pos += 4 * nl
    energy = []
    for _ in range(npump):
        (pidx,) = struct.unpack("i", data[pos:pos + 4])
        vals = struct.unpack("6f", data[pos + 4:pos + 28])
        energy.append({"index": pidx - 1, "utilization": vals[0], "efficiency": vals[1],
                       "kwh_per_volume": vals[2], "avg_kw": vals[3], "peak_kw": vals[4],
                       "cost_per_day": vals[5]})
        pos += 28
    (peak,) = struct.unpack("f", data[pos:pos + 4])
    pos += 4
    nper = tail[4]
    per = 16 * nn + 32 * nl
    dyn = np.frombuffer(data, dtype="<f4", count=nper * per // 4, offset=pos).reshape(nper, -1)
    node = dyn[:, :4 * nn].reshape(nper, 4, nn).astype(float)
    link = dyn[:, 4 * nn:].reshape(nper, 8, nl).astype(float)
    ntype = ["JUNCTION"] * nn
    for k, ti in enumerate(tank_idx):
        ntype[ti - 1] = "RESERVOIR" if tank_area[k] == 0 else "TANK"
    res_kwargs.update(
        flow_units=FLOW_UNITS[funits] if 0 <= funits < len(FLOW_UNITS) else str(funits),
        pressure_units=PRESSURE_UNITS[punits] if 0 <= punits < len(PRESSURE_UNITS) else "?",
        quality_type=QUALITY_TYPES[qual] if 0 <= qual < 4 else str(qual),
        chem_name=chem, chem_units=cunits,
        trace_node=node_ids[trace - 1] if qual == 3 and 0 < trace <= nn else "",
        report_start=rstart, report_step=rstep, duration=dur,
        times=np.array([rstart + k * rstep for k in range(nper)], dtype=float),
        node_ids=node_ids, node_types=ntype, elevation=elev,
        link_ids=link_ids, link_types=[LINK_TYPES[t] if 0 <= t < 10 else str(t) for t in ltype],
        link_from=[node_ids[i - 1] for i in head_n], link_to=[node_ids[i - 1] for i in tail_n],
        length=length, diameter=diam, node=node, link=link,
        energy=[{**e, "pump": link_ids[e["index"]]} for e in energy],
        peak_demand_charge=peak,
        reactions={"bulk": tail[0], "wall": tail[1], "tank": tail[2], "source_inflow": tail[3]},
        warning_flag=tail[5],
    )
    return res_kwargs


def run(path: Path) -> Results:
    """Full EPANET analysis of the .inp at `path` (its own demand model, times and options)."""
    path = Path(path)
    tmp = Path(tempfile.mkdtemp(prefix="k-epanet-r-"))
    L = lib()
    try:
        inp, rpt, out = tmp / "network.inp", tmp / "network.rpt", tmp / "network.out"
        shutil.copyfile(path, inp)
        ph = ctypes.c_void_p()
        extra_node: dict[str, list] = {k: [] for k in
                                       ("deficit", "full_demand", "demand_flow",
                                        "emitter_flow", "leakage", "tank_volume")}
        extra_link: dict[str, list] = {k: [] for k in ("pump_power", "pump_efficiency",
                                                       "leakage")}
        step_warnings: list[tuple[int, int]] = []
        tank_info: dict[str, dict] = {"min": {}, "max": {}, "maxvol": {}}
        run_error = ""
        demand_model = "DDA"
        with _LOCK, _workdir(tmp):
            L.EN_createproject(ctypes.byref(ph))
            try:
                code = L.EN_open(ph, str(inp).encode(), str(rpt).encode(), str(out).encode())
                if code > 100:
                    msgs = [m for m in _report_messages(_read_report(rpt))
                            if m.lower().startswith("error")]
                    raise EpanetError(
                        "EPANET cannot read the file: "
                        + ("; ".join(msgs) if msgs else f"Error {code}: {error_text(code)}"))
                L.EN_setreport(ph, b"STATUS YES")
                # Full time series in the output file; statistics are computed by the tools.
                L.EN_settimeparam(ph, 8, 0)
                n = ctypes.c_int()
                L.EN_getcount(ph, 0, ctypes.byref(n))
                nn = n.value
                L.EN_getcount(ph, 2, ctypes.byref(n))
                nl = n.value
                rstart, rstep = ctypes.c_long(), ctypes.c_long()
                L.EN_gettimeparam(ph, 6, ctypes.byref(rstart))
                L.EN_gettimeparam(ph, 5, ctypes.byref(rstep))
                nbuf = (ctypes.c_double * max(nn, 1))()
                lbuf = (ctypes.c_double * max(nl, 1))()
                t, tstep = ctypes.c_long(), ctypes.c_long()
                code = L.EN_openH(ph)
                if code > 100:
                    L.EN_close(ph)
                    detail = [m for m in _report_messages(_read_report(rpt))
                              if m.lower().startswith("error")]
                    raise EpanetError(" | ".join(detail) if detail else
                                      f"Error {code}: {error_text(code)}")
                code = L.EN_initH(ph, 1)
                if code > 100:
                    L.EN_closeH(ph)
                    L.EN_close(ph)
                    raise EpanetError(f"Error {code}: {error_text(code)} (cannot start the "
                                      f"hydraulic solver)")
                while True:
                    code = L.EN_runH(ph, ctypes.byref(t))
                    if code > 100:
                        run_error = (f"Error {code} at {fmt_time(t.value)}: {error_text(code)}")
                        break
                    if code:
                        step_warnings.append((t.value, code))
                    tt = t.value
                    if tt >= rstart.value and rstep.value > 0 and (tt - rstart.value) % rstep.value == 0:
                        for key, prop in (("deficit", 27), ("full_demand", 32),
                                          ("demand_flow", 31), ("emitter_flow", 29),
                                          ("leakage", 30),
                                          ("tank_volume", 24)):
                            L.EN_getnodevalues(ph, prop, nbuf)
                            extra_node[key].append(list(nbuf[:nn]))
                        for key, prop in (("pump_power", 13), ("pump_efficiency", 17),
                                          ("leakage", 28)):
                            L.EN_getlinkvalues(ph, prop, lbuf)
                            extra_link[key].append(list(lbuf[:nl]))
                    code = L.EN_nextH(ph, ctypes.byref(tstep))
                    if code > 100:
                        run_error = (f"Error {code} at {fmt_time(t.value)}: {error_text(code)}")
                        break
                    if tstep.value <= 0:
                        break
                if not tank_info["min"]:
                    for prop, key in ((20, "min"), (21, "max"), (25, "maxvol")):
                        L.EN_getnodevalues(ph, prop, nbuf)
                        tank_info[key] = list(nbuf[:nn])
                L.EN_closeH(ph)
                if not run_error:
                    code = L.EN_solveQ(ph)
                    if code > 100:
                        run_error = f"Error {code} (water quality): {error_text(code)}"
                    L.EN_report(ph)
                L.EN_close(ph)
            finally:
                L.EN_deleteproject(ph)
        report_text = _read_report(rpt)
        if run_error:
            raise EpanetError(run_error + _report_tail(report_text))
        kw = _read_output(out, {})
        nper = len(kw["times"])
        en = {k: np.array(v[:nper], dtype=float) for k, v in extra_node.items() if v}
        el = {k: np.array(v[:nper], dtype=float) for k, v in extra_link.items() if v}
        if "pump_efficiency" in el:  # the toolkit returns a fraction; reports use %
            el["pump_efficiency"] = el["pump_efficiency"] * 100
        res = Results(source=path, extra_node=en, extra_link=el, step_warnings=step_warnings,
                      report_text=report_text, demand_model=demand_model, **kw)
        for i, tp in enumerate(res.node_types):
            if tp == "TANK":
                nid = res.node_ids[i]
                res.tank_min_level[nid] = tank_info["min"][i]
                res.tank_max_level[nid] = tank_info["max"][i]
                res.tank_max_volume[nid] = tank_info["maxvol"][i]
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _report_tail(rpt: str) -> str:
    msgs = _report_messages(rpt)
    return ("\nEPANET report: " + " | ".join(msgs[-5:])) if msgs else ""


_CACHE: dict = {}


def run_cached(path: Path) -> Results:
    path = Path(path).resolve()
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _CACHE:
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = run(path)
    return _CACHE[key]


def fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}" if sec == 0 else f"{h}:{m:02d}:{sec:02d}"


def parse_time(text: str) -> int:
    """'5', '5.5', '5:30', '5:30:10', '7 AM', '7:30 PM' -> seconds."""
    t = str(text).strip().upper()
    ampm = None
    for suf in ("AM", "PM"):
        if t.endswith(suf):
            ampm, t = suf, t[: -2].strip()
    if ":" in t:
        parts = [float(x) for x in t.split(":")]
        sec = parts[0] * 3600 + (parts[1] if len(parts) > 1 else 0) * 60 + (
            parts[2] if len(parts) > 2 else 0)
    else:
        sec = float(t) * 3600
    if ampm:
        sec = sec % (12 * 3600) + (12 * 3600 if ampm == "PM" else 0)
    return int(round(sec))
