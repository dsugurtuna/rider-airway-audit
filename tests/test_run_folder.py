"""The locked files are unchanged, and the study can be set up in any folder."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import make_run_folder as tool

REPO = Path(__file__).resolve().parents[1]

# Runs inside the new folder: imports every script and lists the folders each one would use.
IMPORT_ALL = """
import importlib, sys
from pathlib import Path
run = Path.cwd()
sys.path.insert(0, str(run / "code"))
for script in sorted((run / "code").glob("*.py")):
    module = importlib.import_module(script.stem)
    for name, value in vars(module).items():
        if isinstance(value, Path) and run not in (value, *value.parents):
            sys.exit(f"{script.name}: {name} points outside the run folder: {value}")
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("a folder with spaces") / "run"
    tool.make_run_folder(folder)
    return folder.resolve()


def test_locked_files_match_their_hashes():
    assert len(tool.locked_files()) == 23
    assert tool.changed_files() == []


def test_copies_only_differ_in_folder_names(run):
    for original in (REPO / "code").glob("*.py"):
        old = original.read_text(encoding="utf-8").splitlines()
        new = (run / "code" / original.name).read_text(encoding="utf-8").splitlines()
        assert len(old) == len(new)
        for a, b in zip(old, new):
            assert a == b or (tool.MAC in a and run.as_posix() in b)


def test_a_folder_below_the_old_mac_folder_works(run):
    inside = Path("/Users/macmini/Downloads/rider-airway-audit/run")
    line = 'ROOT = Path("/Users/macmini/Downloads/rider-airway-audit")'
    assert tool.point_to(inside, line) == f'ROOT = Path("{inside.as_posix()}")'


def test_every_script_loads_and_stays_in_its_folder(run):
    subprocess.run([sys.executable, "-c", IMPORT_ALL], cwd=run, check=True)


def test_figures_can_be_drawn_again(run):
    shutil.copytree(REPO / "results_full", run / "results_full")
    subprocess.run([sys.executable, "code/make_readme_figures.py"], cwd=run, check=True)
    # Figure 1 needs the masks, which are not in the repo.
    assert len(list((run / "figures").glob("fig[2-5]_*.png"))) == 4


def test_it_never_writes_into_a_folder_that_holds_files(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        tool.make_run_folder(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]


def test_it_stops_when_a_locked_file_has_changed(tmp_path):
    copy = tmp_path / "repo"
    shutil.copytree(REPO, copy, ignore=shutil.ignore_patterns(".git", "figures", "results_*", "run"))
    with open(copy / "code" / "measure_a.py", "a") as fh:
        fh.write("\n")
    with pytest.raises(SystemExit, match="measure_a.py"):
        tool.make_run_folder(tmp_path / "run", repo=copy)
