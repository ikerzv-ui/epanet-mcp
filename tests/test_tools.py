"""Reading, editing and results tools on a network that uses every .inp section."""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from epyt import epanet

from k_epanet import paths, server
from k_epanet.models import Intervention as I
from k_epanet.models import Observation

DATA = Path(__file__).parent / "data"

PDA = """[TITLE]
PDA network with low pressures
[JUNCTIONS]
 A  0  20
 B  0  20
[RESERVOIRS]
 R  25
[PIPES]
 L1 R A 1000 100 0.1 0 OPEN
 L2 A B 1000 80  0.1 0 OPEN
[OPTIONS]
 UNITS LPS
 HEADLOSS D-W
 DEMAND MODEL PDA
 MINIMUM PRESSURE 0
 REQUIRED PRESSURE 20
 PRESSURE EXPONENT 0.5
[END]
"""

WEEK = """[JUNCTIONS]
 A  0  1  PD
[RESERVOIRS]
 R  40
[PIPES]
 L1 R A 500 100 0.1 0 OPEN
[PATTERNS]
 PD 0.5 1 2 1
[TIMES]
 DURATION 168:00
 HYDRAULIC TIMESTEP 1:00
 PATTERN TIMESTEP 1:00
 REPORT TIMESTEP 1:00
[OPTIONS]
 UNITS LPS
 HEADLOSS D-W
[END]
"""


@pytest.fixture
def full(tmp_path) -> Path:
    p = tmp_path / "full.inp"
    shutil.copyfile(DATA / "full_network.inp", p)
    return p


def write(tmp_path, name, text) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def reference(path, dda=False):
    """Pressures and flows at every reporting time, straight from the EPANET toolkit."""
    d = epanet(str(path), display_msg=False, display_warnings=False)
    if dda:
        d.setDemandModel("DDA", 0, 0, 0)
    api, c = d.api, d.ToolkitConstants
    step = d.getTimeReportingStep()
    P, Q = [], []
    api.ENopenH()
    api.ENinitH(0)
    while True:
        t = api.ENrunH()
        if t % step == 0:
            P.append(api.ENgetnodevalues(c.EN_PRESSURE))
            Q.append(api.ENgetlinkvalues(c.EN_FLOW))
        if api.ENnextH() <= 0:
            break
    api.ENcloseH()
    return d, np.array(P), np.array(Q)


def modify(src, *interventions, out=None):
    r = server.modify_network(str(src), list(interventions), str(out) if out else None)
    m = re.search(r"Successfully modified -> (.+?):", r)
    return r, (Path(m.group(1)) if m else None)


def row(path, section, ident):
    on = False
    for line in Path(path).read_text().splitlines():
        if line.strip().startswith("["):
            on = line.strip().upper() == f"[{section}]"
        elif on and line.split(";")[0].split()[:1] == [ident]:
            return line.split(";")[0].split()
    return None


# --- results follow the file: demand model and whole period ---


def test_pda_of_the_file_is_respected(tmp_path):
    p = write(tmp_path, "pda.inp", PDA)
    out = server.run_epanet_simulation(str(p))
    pmin = float(re.search(r"Min Pressure: ([-\d.]+)", out).group(1))
    _d, P, _ = reference(p)
    assert abs(pmin - P[0][:2].min()) < 0.05, out
    assert "PDA" in out and "Demand deficit" in out


def test_week_long_period_comes_from_times(tmp_path):
    p = write(tmp_path, "week.inp", WEEK)
    out = server.run_epanet_simulation(str(p))
    assert "169 reporting times 0:00-168:00" in out, out
    series = server.get_node_results(str(p), ["A"], ["pressure"], "series")
    assert len(series.splitlines()) == 2 + 169


def test_node_and_link_results_match_epanet(full):
    d, P, Q = reference(full)
    i = d.getNodeIndex("J14") - 1
    out = server.get_node_results(str(full), ["J14"], ["pressure"], "min")
    assert abs(float(out.splitlines()[-1].split("|")[-1]) - P[:, i].min()) < 0.01, out
    k = d.getLinkIndex("P2") - 1
    out = server.get_link_results(str(full), ["P2"], ["flow"], "max")
    assert abs(float(out.splitlines()[-1].split("|")[-1]) - Q[:, k].max()) < 0.01, out


def test_series_limit_and_window(full):
    out = server.get_node_results(str(full), parameters=["pressure"], statistic="series")
    assert "Error" in out and "limit" in out or len(out.splitlines()) > 20
    out = server.get_node_results(str(full), ["J2"], ["pressure"], "series", start_time="2:00",
                                  end_time="4:00")
    assert [ln.split(" |")[0] for ln in out.splitlines()[2:]] == ["2:00", "3:00", "4:00"]


def test_sort_and_paging(full):
    out = server.get_node_results(str(full), parameters=["pressure"], statistic="min",
                                  node_type="junction", sort_by="pressure:min", max_rows=3)
    vals = [float(ln.split("|")[-1]) for ln in out.splitlines()[2:5]]
    assert vals == sorted(vals) and "showing 3 of 14" in out


def test_tank_energy_reaction_status_balance(full):
    assert "T1: level min 3.000" in server.get_tank_results(str(full))
    energy = server.get_energy_report(str(full))
    assert "PUMP1 | 100.00" in energy and "kWh" in energy
    assert "bulk" in server.get_reaction_report(str(full))
    status = server.get_status_report(str(full), contains="PUMP1")
    assert "changed by rule R_1" in status
    bal = server.get_system_balance(str(full))
    err = float(re.search(r"max ([\d.]+)", bal.splitlines()[-2]).group(1))
    assert err < 0.01, bal


def test_calibration_report(full):
    r = server._results(str(full))
    j = r.node_index("J2")
    sim = r.node[1, 2, j]
    out = server.compare_with_observations(str(full), [
        Observation(location="J2", parameter="pressure", time="1:00", value=sim + 1),
        Observation(location="J2", parameter="pressure", time="1:00", value=sim - 1),
    ])
    assert "J2 | pressure | 2" in out and "| 1.000 | 1.000" in out, out


# --- reading ---


def test_read_and_describe(full):
    text = server.read_inp(str(full), sections=["controls"])
    assert "LINK P10 CLOSED AT TIME 10" in text and "[PIPES]" not in text
    assert "P10 60 -10" in server.read_inp(str(full), ids=["P10"])
    desc = server.describe_network(str(full))
    assert "6 valves" in desc and "EPANET validation: OK" in desc and "PDA" in desc
    el = server.describe_element(str(full), "PUMP1")
    assert "PUMP PUMP1 EFFIC E_PUMP" in el and "THEN PUMP PUMP1" in el


# --- editing ---


def test_rename_updates_every_reference(full):
    r, out = modify(full, I(action="rename", id="PUMP1", value="B_1"))
    assert out, r
    text = out.read_text()
    assert "PUMP1" not in text and "PUMP B_1" in text and "THEN PUMP B_1" in text


def test_delete_node_cascades_and_reports(full):
    r, out = modify(full, I(action="delete_node", id="J1"))
    text = out.read_text()
    assert row(out, "PIPES", "P1") is None and "PUMP2" not in text and "RULE R_1" not in text
    assert "P1, PUMP1, PUMP2" in r and "rule R_1" in r


def test_demand_category_keeps_the_junction_demand(full):
    _r, out = modify(full, I(action="add_demand_category", id="J6", value="0.7 PAT2 Industrial"))
    d = epanet(str(out), display_msg=False, display_warnings=False)
    j = d.getNodeIndex("J6")
    total = sum(d.api.ENgetbasedemand(j, k) for k in range(1, d.api.ENgetnumdemands(j) + 1))
    assert abs(total - 1.7) < 1e-6 and ";Industrial" in out.read_text()


def test_rule_is_written_on_lines_and_runs(full):
    _r, out = modify(full, I(action="add_rule", id="R_2", value="IF TANK T1 LEVEL BELOW 2 THEN "
                           "PUMP PUMP2 STATUS IS OPEN PRIORITY 3"))
    assert "RULE R_2\nIF TANK T1 LEVEL BELOW 2\nTHEN PUMP PUMP2" in out.read_text()
    assert "Min Pressure" in server.run_epanet_simulation(str(out))


def test_group_edit_by_tag_and_description(full):
    _r, out = modify(full, I(action="set_roughness", id="tag:FUND-1960", value="0.5"),
                    I(action="set_description", id="J2", value="Hydrant"))
    assert row(out, "PIPES", "P1")[5] == "0.5" and row(out, "PIPES", "P2")[5] == "0.1"
    d = epanet(str(out), display_msg=False, display_warnings=False)
    assert d.getNodeComment(d.getNodeIndex("J2")) == ["Hydrant"]


def test_add_pipe_uses_length_and_roughness(full):
    r, out = modify(full, I(action="add_pipe", id="X", from_node="J2", to_node="J9",
                            diameter=150, value="length=250 roughness=0.05"))
    assert row(out, "PIPES", "X")[3:6] == ["250", "150", "0.05"], r


def test_add_pipe_reports_its_defaults(full):
    r, _out = modify(full, I(action="add_pipe", id="X", from_node="J2", to_node="J9"))
    assert "length 70 from the node coordinates" in r and "diameter 300 mm" in r


def test_engine_rejects_what_it_cannot_run(full):
    r, out = modify(full, I(action="set_curve", id="C_PUMP", value="0 10; 50 70; 100 30"))
    assert out is None and "Error 227" in r


def test_power_pump_is_kept(full):
    _r, out = modify(full, I(action="set_pump_power", id="PUMP2", value="75"))
    assert row(out, "PUMPS", "PUMP2")[3:] == ["POWER", "75"]
    power = []
    for p in (full, out):  # epyt reports it in its own unit: compare the ratio 75/50
        d = epanet(str(p), display_msg=False, display_warnings=False)
        power.append(d.getLinkPumpPower(d.getLinkIndex("PUMP2")))
    assert abs(power[1] / power[0] - 1.5) < 1e-6


def test_options_and_times(full):
    _r, out = modify(full, I(action="set_option", id="DEMAND MODEL", value="DDA"),
                    I(action="set_time", id="DURATION", value="168:00"))
    assert "DEMAND MODEL" in out.read_text() and row(out, "TIMES", "DURATION")[1] == "168:00"
    assert "169 reporting times" in server.run_epanet_simulation(str(out))


def test_edit_section_as_text(full, tmp_path):
    target = tmp_path / "e.inp"
    r = server.edit_inp_section(str(full), "CONTROLS", "LINK P2 CLOSED IF NODE T1 ABOVE 5",
                                mode="append", output_path=str(target))
    assert "Successfully" in r and "LINK P2 CLOSED IF NODE T1 ABOVE 5" in target.read_text()
    bad = tmp_path / "bad.inp"
    r = server.edit_inp_section(str(full), "CONTROLS", "LINK NOPE CLOSED AT TIME 1",
                                output_path=str(bad))
    assert "nothing saved" in r and "Error 204" in r and not bad.exists()


def test_save_inp_to_a_path_does_not_overwrite(full, tmp_path):
    dest = tmp_path / "proj" / "v2.inp"
    assert str(dest) in server.save_inp(str(dest), full.read_text())
    assert "already exists" in server.save_inp(str(dest), full.read_text())
    assert str(dest) in server.save_inp(str(dest), full.read_text(), overwrite=True)


def test_network_can_be_built_step_by_step(full):
    r, out = modify(full, I(action="add_junction", id="JN", value="elevation=12 demand=2"))
    assert out and "cannot be simulated yet" in r, r
    r, out2 = modify(out, I(action="add_pipe", id="PN", from_node="J5", to_node="JN",
                            diameter=100, value="length=50 roughness=0.1"))
    assert out2 and "cannot be simulated yet" not in r, r


def test_statistic_option_does_not_hide_the_series(full):
    r, out = modify(full, I(action="set_time", id="STATISTIC", value="AVERAGED"))
    assert "25 reporting times" in server.run_epanet_simulation(str(out))
