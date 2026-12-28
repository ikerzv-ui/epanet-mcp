import os
import shutil
import stat

import pytest

from k_epanet import paths, server
from k_epanet.models import Intervention

HANOI = paths.EXAMPLES_DIR / "hanoi.inp"


def test_example_by_name():
    assert paths.resolve_inp("hanoi") == HANOI.resolve()
    assert paths.resolve_inp("hanoi.inp") == HANOI.resolve()


def test_absolute_path_with_spaces(tmp_path):
    d = tmp_path / "my project"
    d.mkdir()
    shutil.copy(HANOI, d / "my network.inp")
    assert paths.resolve_inp(str(d / "my network.inp")) == (d / "my network.inp").resolve()
    assert paths.resolve_inp(str(d / "my network")) == (d / "my network.inp").resolve()


def test_home_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    shutil.copy(HANOI, tmp_path / "home.inp")
    assert paths.resolve_inp("~/home.inp") == (tmp_path / "home.inp").resolve()


def test_cowork_sandbox_path_maps_to_mac_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "Documents" / "project_x").mkdir(parents=True)
    shutil.copy(HANOI, tmp_path / "Documents" / "project_x" / "network.inp")
    found = paths.resolve_inp("/sessions/rcw-abc/mnt/project_x/network.inp")
    assert found == (tmp_path / "Documents" / "project_x" / "network.inp").resolve()


def test_not_found_lists_places():
    with pytest.raises(FileNotFoundError) as e:
        paths.resolve_inp("/sessions/rcw-abc/mnt/uploads/nope.inp")
    assert "Looked in" in str(e.value) and "save_inp" in str(e.value)


def test_simulation_from_read_only_folder(tmp_path):
    d = tmp_path / "ro"
    d.mkdir()
    shutil.copy(HANOI, d / "network.inp")
    d.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        out = server.run_epanet_simulation(str(d / "network.inp"))
        assert "Min Pressure: 30.21" in out
        assert sorted(os.listdir(d)) == ["network.inp"]  # nothing written next to the source
    finally:
        d.chmod(stat.S_IRWXU)


def test_modify_saves_next_to_original(tmp_path):
    shutil.copy(HANOI, tmp_path / "network.inp")
    out = server.modify_network(
        str(tmp_path / "network.inp"),
        [Intervention(action="set_diameter", id="1", diameter=1200)],
    )
    assert "Successfully" in out, out
    assert (tmp_path / "Modified_network.inp").is_file()
    assert sorted(os.listdir(tmp_path)) == ["Modified_network.inp", "network.inp"]


def test_modify_example_needs_output_path():
    out = server.modify_network("hanoi", [Intervention(action="set_diameter", id="1", diameter=1200)])
    assert "output_path" in out and "Successfully" not in out, out
    assert not (paths.EXAMPLES_DIR / "Modified_hanoi.inp").exists()


def test_modify_output_path(tmp_path):
    target = tmp_path / "out" / "x.inp"
    server.modify_network("hanoi", [Intervention(action="status", id="1", value="close")], str(target))
    assert target.is_file()


def test_save_inp_roundtrip(tmp_path):
    out = server.save_inp(str(tmp_path / "uploaded.inp"), HANOI.read_text())
    assert "Saved" in out, out
    assert "Min Pressure: 30.21" in server.run_epanet_simulation(str(tmp_path / "uploaded"))


def test_save_inp_needs_full_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = server.save_inp("uploaded.inp", HANOI.read_text())
    assert "nothing saved" in out and "full path" in out
    assert os.listdir(tmp_path) == []


def test_save_inp_rejects_garbage(tmp_path):
    out = server.save_inp(str(tmp_path / "bad.inp"), "this is not an inp")
    assert "nothing saved" in out
    assert not (tmp_path / "bad.inp").exists()
