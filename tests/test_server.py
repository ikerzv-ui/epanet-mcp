from pathlib import Path

import pytest

from k_epanet import paths, server
from k_epanet.models import Intervention

# Two junctions fed by a tank through a pump that is switched by a rule, plus a valve,
# over an extended period: the case the bundled examples do not cover.
PUMPED = """[TITLE]
Pumped test network

[JUNCTIONS]
 N_1   10  0
 N_2   10  5
 N_3   10  0

[RESERVOIRS]
 E_1   20

[TANKS]
 D_A   60  2  0  4  10  0

[PIPES]
 T_1   E_1  N_1  100  100  0.1  0  OPEN
 T_2   N_3  D_A  500  100  0.1  0  OPEN
 T_3   D_A  N_2  500  80   0.1  0  OPEN

[PUMPS]
 B_A   N_1  N_3  HEAD B_A

[CURVES]
 B_A   10  60

[RULES]
RULE D_A_1
IF TANK D_A LEVEL >= 3.5
THEN PUMP B_A STATUS IS CLOSED

[TIMES]
 DURATION            24:00:00
 HYDRAULIC TIMESTEP  1:00:00

[OPTIONS]
 UNITS     LPS
 HEADLOSS  D-W

[END]
"""


@pytest.fixture
def pumped(tmp_path) -> str:
    path = tmp_path / "pumped.inp"
    path.write_text(PUMPED)
    return str(path)


def pipe_line(inp: Path, pipe_id: str) -> list[str]:
    in_pipes = False
    for line in inp.read_text(errors="replace").splitlines():
        if line.startswith("["):
            in_pipes = line.startswith("[PIPES]")
        elif in_pipes and line.split()[:1] == [pipe_id]:
            return line.split(";")[0].split()
    return []


def test_simulation_with_pump_and_extended_period(pumped):
    out = server.run_epanet_simulation(pumped)
    assert "Nodes: 3" in out and "Max Velocity" in out, out


def test_velocity_filters_list_only_pipes(pumped):
    over = server.get_pipes_over(pumped, 0.0)
    assert "T_3" in over and "B_A" not in over, over
    assert "np.float64" not in over
    under = server.get_pipes_under(pumped, 100.0)
    assert "T_3" in under and "B_A" not in under, under
    assert "Pipes with zero flow:" in under


def test_pressure_filter_has_plain_numbers():
    out = server.get_pressures_less_than("hanoi", 40)
    assert "'13': 30.75" in out, out


def test_status_is_written_to_the_file(tmp_path, pumped):
    target = tmp_path / "closed.inp"
    out = server.modify_network(
        pumped, [Intervention(action="status", id="T_3", value="close")], str(target)
    )
    assert "Successfully" in out, out
    assert pipe_line(target, "T_3")[-1].upper() == "CLOSED"


@pytest.mark.parametrize(
    "intervention",
    [
        Intervention(action="set_diameter", id="NOPE", diameter=200),
        Intervention(action="set_diameter", id="T_3", diameter=-50),
        Intervention(action="set_diameter", id="T_3"),
        Intervention(action="status", id="T_3", value="shut"),
        Intervention(action="status", id="T_3"),
        Intervention(action="delete_pipe", id="NOPE"),
        Intervention(action="add_pipe", id="T_9", from_node="NOPE", to_node="N_2", diameter=80),
        Intervention(action="add_pipe", id="T_3", from_node="N_1", to_node="N_2", diameter=80),
    ],
)
def test_invalid_interventions_fail_and_save_nothing(tmp_path, pumped, intervention):
    target = tmp_path / "bad.inp"
    out = server.modify_network(pumped, [intervention], str(target))
    assert out.startswith("Modification failed"), out
    assert not target.exists()


def test_add_and_delete_pipe(tmp_path, pumped):
    target = tmp_path / "edited.inp"
    out = server.modify_network(
        pumped,
        [
            Intervention(action="add_pipe", id="T_9", from_node="N_1", to_node="N_2", diameter=80),
            Intervention(action="delete_pipe", id="T_1"),
        ],
        str(target),
    )
    assert "Successfully" in out, out
    assert pipe_line(target, "T_9")[1:3] == ["N_1", "N_2"]
    assert pipe_line(target, "T_1") == []
