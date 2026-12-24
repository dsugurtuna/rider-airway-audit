"""Set up a folder where the whole study can be run again on your own computer.

The scripts in code/ are locked. Their hashes are in PROTOCOL_SHA256.txt, and they
still hold the folder names of the Mac they first ran on. This script leaves them
alone. It copies them to a new folder and changes only those folder names in the copy.
New results land in that folder too, so the published tables stay as they are.

    python tools/make_run_folder.py               makes run/ inside this repo
    python tools/make_run_folder.py /data/rider   or any other new folder
"""
import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAC = "/Users/macmini/Downloads/"

# Folder on the Mac -> folder inside the new run folder
FOLDERS = {
    MAC + "rider-airway-audit": "",
    MAC + "shrink-measure/totalseg_home": "/totalseg_home",
    MAC + "RIDER-Lung-CT": "/RIDER-Lung-CT",
}


def locked_files(repo=REPO):
    """Read PROTOCOL_SHA256.txt as {file name: hash}."""
    pairs = (line.split(maxsplit=1) for line in (repo / "PROTOCOL_SHA256.txt").read_text().splitlines())
    return {name.strip(): digest for digest, name in pairs}


def changed_files(repo=REPO):
    """List the locked files that no longer match their hash."""
    return [name for name, digest in locked_files(repo).items()
            if hashlib.sha256((repo / name).read_bytes()).hexdigest() != digest]


def point_to(run, text):
    """Swap the Mac folder names in one script for folders inside `run`."""
    old = re.compile("|".join(re.escape(p) for p in sorted(FOLDERS, key=len, reverse=True)))
    new, n = old.subn(lambda m: run.as_posix() + FOLDERS[m.group()], text)
    if n != text.count("/Users/"):
        raise ValueError("a script holds a folder name that this tool does not know")
    return new


def make_run_folder(run, repo=REPO):
    run = Path(run).expanduser().resolve()
    changed = changed_files(repo)
    if changed:
        raise SystemExit("These locked files have changed, so I stopped: " + ", ".join(changed))
    if run.exists() and any(run.iterdir()):
        raise SystemExit(f"{run} is not empty. Pick a new folder.")

    scripts = {p.name: point_to(run, p.read_text(encoding="utf-8")) for p in sorted((repo / "code").glob("*.py"))}
    for name, text in scripts.items():
        compile(text, name, "exec")

    (run / "code").mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        (run / "code" / name).write_text(text, encoding="utf-8")
    for name in ("manifest_26patients.json", "PROTOCOL_SHA256.txt"):
        shutil.copy2(repo / name, run / name)
    return run, len(scripts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("folder", nargs="?", default=REPO / "run", help="a new or empty folder (default: run/ in this repo)")
    run, n = make_run_folder(ap.parse_args().folder)
    print(f"Ready: {run}")
    print(f"{n} scripts copied. All {len(locked_files())} locked files still match their hashes.")


if __name__ == "__main__":
    sys.exit(main())
