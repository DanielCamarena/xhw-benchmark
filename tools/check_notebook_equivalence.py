# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check that each notebook reproduces its script: same report, apart from when and how it ran.

    python tools/check_notebook_equivalence.py --scripts outputs --notebooks outputs/notebooks

A script and its notebook compute the same case with their own code. Instead of running both in
every check, run each once (the scripts with ``--output-dir``, the notebooks with
``examples/execute_notebooks.py``) and compare the ``report.json`` files they write. Reports are
found under each folder and paired by their ``case``. Everything must be equal except the time of
execution and whether the checkout had uncommitted changes (``execute_notebooks.py`` saves each
notebook in place, so later notebooks see a modified checkout). The exit status is 1 if a case
differs or is missing on one side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IGNORED = {("executed_utc",), ("code", "example_worktree_dirty")}


def reports(folder: Path, exclude: Path | None = None) -> dict[str, Path]:
    """The report of each case under ``folder``, skipping any under ``exclude``."""
    found: dict[str, Path] = {}
    skip = exclude.resolve() if exclude is not None else None
    for path in sorted(folder.rglob("report.json")):
        if skip is not None and skip in path.resolve().parents:
            continue
        case = json.loads(path.read_text("utf-8")).get("case")
        if case is None:
            continue
        if case in found:
            raise SystemExit(f"two reports of case {case!r}: {found[case]} and {path}")
        found[case] = path
    return found


def differences(script: object, notebook: object, path: tuple = ()) -> list[str]:
    if path in IGNORED:
        return []
    if isinstance(script, dict) and isinstance(notebook, dict):
        out = []
        for key in sorted(set(script) | set(notebook), key=str):
            if key not in script or key not in notebook:
                side = "script" if key in script else "notebook"
                out.append(f"{'/'.join(map(str, path + (key,)))}: only in the {side}")
            else:
                out += differences(script[key], notebook[key], path + (key,))
        return out
    if script != notebook:
        return [f"{'/'.join(map(str, path))}: {script!r} != {notebook!r}"]
    return []


def compare(scripts: Path, notebooks: Path) -> dict:
    # The notebook folder can sit inside the scripts folder (outputs/notebooks in outputs).
    left, right = reports(scripts, exclude=notebooks), reports(notebooks)
    cases = {}
    for case in sorted(set(left) | set(right)):
        if case not in left or case not in right:
            cases[case] = {"equal": False, "missing": "script" if case not in left else "notebook"}
            continue
        found = differences(
            json.loads(left[case].read_text("utf-8")), json.loads(right[case].read_text("utf-8"))
        )
        cases[case] = {
            "equal": not found,
            "script": str(left[case]),
            "notebook": str(right[case]),
            "differences": found,
        }
    return {"passed": bool(cases) and all(c["equal"] for c in cases.values()), "cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scripts", type=Path, required=True, help="folder of the script runs")
    parser.add_argument("--notebooks", type=Path, required=True, help="folder of the notebook runs")
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args()
    result = compare(args.scripts, args.notebooks)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
