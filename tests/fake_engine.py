"""A stand-in for podman in the runner's tests: it runs a job's script as a fake solver.

    fake_engine.py run --rm -v ROOT:/work:z -w /work --label K=V --entrypoint /bin/bash IMAGE -c S
    fake_engine.py ps -a -q --filter label=K=V
    fake_engine.py kill ID ...
    fake_engine.py rm -f -t 0 ID ...

Its containers and a log of the calls (``calls.log``) live under ``$FAKE_ENGINE_STATE``; a
container is a file holding its label and the pid of the process that plays it. The solver
writes a log line per iteration from its latest time folder (0 for a new case) up to the
controlDict's ``endTime``, and a last time folder with non-uniform U, p and nuTilda, sized by
``grid.json``. A case folder holding ``FAIL`` fails like a diverged solver (return code 13); one
holding ``HANG`` runs until it is killed, after writing ``hanging`` in the state folder. A file
``ps-fails`` in the state folder makes the next ``ps`` fail, as an engine that is briefly
unavailable would.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import sys
import time
import uuid
from pathlib import Path

STATE = Path(os.environ["FAKE_ENGINE_STATE"])
CONTAINERS = STATE / "containers"


def note(line: str) -> None:
    with (STATE / "calls.log").open("a") as f:
        f.write(line + "\n")


def field(kind: str, cells: int) -> str:
    value = "(1 0 0)" if kind == "vector" else "1"
    body = "\n".join([value] * cells)
    return (
        f"FoamFile\n{{\n}}\ninternalField   nonuniform List<{kind}>\n{cells}\n(\n{body}\n)\n;\n"
        "boundaryField\n{\n}\n"
    )


def solve(folder: Path, log: str) -> int:
    if (folder / "HANG").exists():
        (STATE / "hanging").touch()
        time.sleep(30)
        return 1
    if (folder / "FAIL").exists():
        (folder / log).write_text("Time = 1\n\n--> FOAM FATAL ERROR: diverged\n")
        return 13
    control = (folder / "system" / "controlDict").read_text()
    match = re.search(r"^endTime\s+(\d+);", control, re.M)
    assert match is not None
    end = int(match.group(1))
    # A resumed run (no mesh check in its script) goes on from the latest time folder.
    times = [int(path.name) for path in folder.iterdir() if path.is_dir() and path.name.isdigit()]
    start = max(times, default=0)
    lines = [f"Time = {i}\n\nExecutionTime = {0.01 * i:.2f} s\n" for i in range(start + 1, end + 1)]
    (folder / log).write_text("".join(lines) + "End\n")
    grid = json.loads((folder / "grid.json").read_text())
    last = folder / str(end)
    last.mkdir()
    for name, kind in (("U", "vector"), ("p", "scalar"), ("nuTilda", "scalar")):
        (last / name).write_text(field(kind, grid["ni"] * grid["nj"]))
    return 0


def run(args: list[str]) -> int:
    root = Path(args[args.index("-v") + 1].split(":")[0])
    label = args[args.index("--label") + 1]
    script = args[args.index("-c") + 1]
    where = re.search(r"^cd /work/(\S+)$", script, re.M)
    solver = re.search(r"^\w+ > (\S+) 2>&1 \|\| ", script, re.M)  # checkMesh has no ||
    assert where is not None and solver is not None
    ident = uuid.uuid4().hex[:12]
    CONTAINERS.mkdir(parents=True, exist_ok=True)
    (CONTAINERS / ident).write_text(json.dumps({"label": label, "pid": os.getpid()}))
    note(f"run {where.group(1)} {label}")
    code = solve(root / where.group(1), solver.group(1))
    (CONTAINERS / ident).unlink()  # --rm; a killed container leaves its record behind
    return code


def ids(args: list[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in ("-t", "--time", "-s", "--signal"):
            skip = True
        elif not arg.startswith("-"):
            out.append(arg)
    return out


def kill(names: list[str], remove: bool) -> None:
    for name in names:
        path = CONTAINERS / name
        if not path.exists():
            continue
        with contextlib.suppress(ProcessLookupError):
            os.kill(json.loads(path.read_text())["pid"], signal.SIGKILL)
        if remove:
            path.unlink()
        note(f"{'rm' if remove else 'kill'} {name}")


def main(argv: list[str]) -> int:
    command, args = argv[0], argv[1:]
    if command == "run":
        return run(args)
    if command == "ps":
        if (STATE / "ps-fails").exists():  # once: an engine that is briefly unavailable
            (STATE / "ps-fails").unlink()
            print("Error: cannot connect to the engine", file=sys.stderr)
            return 125
        wanted = args[args.index("--filter") + 1].removeprefix("label=")
        for path in sorted(CONTAINERS.glob("*")) if CONTAINERS.exists() else []:
            if json.loads(path.read_text())["label"] == wanted:
                print(path.name)
        return 0
    if command in ("kill", "rm"):
        kill(ids(args), remove=command == "rm")
        return 0
    return 125


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
