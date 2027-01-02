"""Run the offline benchmark checks in clean processes. No model credentials are needed."""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = Path(__file__).with_name("checks.json")
# Only options for archived files, fixed splits and scoring modes belong in CI.
READ_ONLY = frozenset(
    "--first --consent --quality --extension --stress-checks --answers --selection "
    "--release --listwise --enforce --expanded --focus --second --folder --details "
    "--service --recovery --report".split()
)


def commands(suites, selected):
    unknown = set(selected).difference(suites)
    if unknown:
        raise ValueError(f"Unknown benchmark groups {sorted(unknown)}")
    for suite in dict.fromkeys(selected or suites):
        for line in suites[suite]:
            module, *args = line.split()
            if not re.fullmatch(
                r"benchmarks\.[a-z_]+\.[a-z_0-9]+|echomind\.evaluation\.retrieval", module
            ):
                raise ValueError(f"Invalid check module {module}")
            for arg in args:
                if arg.startswith("-") and arg not in READ_ONLY:
                    raise ValueError(f"Unsupported offline flag {arg}")
                if not arg.startswith("-") and not re.fullmatch(
                    r"(?:docs/evidence/)?[a-zA-Z0-9_/-]+(?:\.json)?", arg
                ):
                    raise ValueError(f"Unsupported offline value {arg}")
            yield suite, module, args


def run(task):
    group, module, args = task
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("ECHOMIND_", "OPENAI_", "ANTHROPIC_"))
        and not key.upper().endswith(("_TOKEN", "_KEY", "_SECRET", "_PASSWORD"))
    }
    env.update(
        ECHOMIND_MODE="demo",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    command = [sys.executable, "-m", module, *args]
    label = f"{group}   {' '.join(command[2:])}"
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
    except subprocess.TimeoutExpired:
        return label, "Check exceeded 240 seconds"
    return label, None if result.returncode == 0 else (
        result.stdout[-1600:] or f"exit {result.returncode}"
    )


def main():
    suites = json.loads(CHECKS.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help=", ".join(sorted(suites)))
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--list", action="store_true", help="Show commands without executing them")
    args = parser.parse_args()
    try:
        plan = list(commands(suites, args.groups))
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        for group, module, flags in plan:
            print(group, "  python -m", module, *flags)
        return 0

    failures = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for index, (label, error) in enumerate(pool.map(run, plan), 1):
            print(f"[{index}/{len(plan)}] {'FAIL' if error else 'OK'} {label}", flush=True)
            if error:
                failures += 1
                print(error, flush=True)
    print(f"{len(plan) - failures}/{len(plan)} offline checks passed")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
