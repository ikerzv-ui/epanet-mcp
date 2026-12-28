"""Locating .inp files wherever they are: any Mac path, a Cowork folder, or an uploaded file."""

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = PROJECT_ROOT / "examples"

# Cowork shows the user's folders inside its sandbox as /sessions/<id>/mnt/<folder>/...
_SANDBOX_RE = re.compile(r"(?:^|/)mnt/([^/]+)/(.+)$")


def _search_dirs() -> list[Path]:
    return [EXAMPLES_DIR]


def _sandbox_roots() -> list[Path]:
    home = Path.home()
    return [home / d for d in ("Desktop", "Documents", "Downloads", "Claude", "")]


def _map_sandbox_path(path: Path) -> list[Path]:
    """Translate a Cowork sandbox path to candidate paths on the Mac."""
    m = _SANDBOX_RE.search(path.as_posix())
    if not m:
        return []
    folder, rest = m.groups()
    return [root / folder / rest for root in _sandbox_roots()]


def _with_inp(name: str) -> list[str]:
    return [name] if name.lower().endswith(".inp") else [name + ".inp", name]


def resolve_inp(file_name: str) -> Path:
    """Resolve `file_name` to an existing .inp.

    Accepts an absolute path (or ~/...), a Cowork sandbox path, or the name of one of the
    bundled examples.
    """
    raw = os.path.expandvars(os.path.expanduser(file_name.strip()))
    tried: list[Path] = []

    for variant in _with_inp(raw):
        p = Path(variant)
        if p.is_absolute():
            candidates = [p, *_map_sandbox_path(p)]
        else:
            candidates = [d / p for d in _search_dirs()] + [Path.cwd() / p]
        for c in candidates:
            tried.append(c)
            if c.is_file():
                return c.resolve()

    looked = "\n".join(f"  - {t}" for t in dict.fromkeys(tried))
    hint = ""
    if "/mnt/" in raw:
        hint = (
            "\nThat looks like a Cowork sandbox path and its folder was not found on the Mac. "
            "Pass the real Mac path, or send the file contents with save_inp."
        )
    raise FileNotFoundError(f"'{file_name}' not found. Looked in:\n{looked}{hint}")


def default_output_path(src: Path) -> Path:
    """Where modify_network saves: next to the source. A bundled example or a read-only
    folder has no default: the caller must give output_path."""
    name = src.name if src.name.startswith("Modified_") else f"Modified_{src.name}"
    in_project = EXAMPLES_DIR in src.parents
    if not in_project and os.access(src.parent, os.W_OK):
        return src.parent / name
    raise PermissionError(
        f"cannot save next to {src} (bundled example or read-only folder): "
        "pass output_path with the full path where the user wants it"
    )


@contextmanager
def working_copy(src: Path):
    """Copy `src` into a throw-away folder and yield the copy's path.

    epyt writes <name>_temp.inp / .txt / .bin next to the input, which fails in read-only
    folders and litters the user's project, so it only ever sees this copy.
    """
    tmp = tempfile.mkdtemp(prefix="k-epanet-")
    try:
        dst = Path(tmp) / "network.inp"
        shutil.copyfile(src, dst)
        yield dst
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def list_inp_files() -> dict[str, list[str]]:
    d = EXAMPLES_DIR
    return {"examples": sorted(f.name for f in d.glob("*.inp")) if d.is_dir() else []}
