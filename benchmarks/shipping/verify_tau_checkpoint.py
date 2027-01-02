"""Re-run the unchanged pre-experiment application with its original evaluation harness.

Needs local Git history. Does not switch branches, fetch code or spend model calls.
"""

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from echomind.config import ROOT

BASE = "a5f137188323f2c8141a658b0aea103ee2f3fd54"
PACKAGES = "agents api core evaluation mcp memory monitor skills tools".split()
# The order state is also used by today's service. Never copy a newer version
# into an old experiment, even when it still imports successfully.
HARNESS_REVISION = "077d29b5426eaa2e9d2683388dd07cd54e252a21"
HARNESS = (
    "core/shipping_state.py",
    "evaluation/tau_shipping_benchmark.py",
    "evaluation/tau_shipping_score.py",
    "evaluation/shipping_workflow.py",
    "evaluation/datasets/tau_shipping.json",
)


def fingerprint(episodes):
    comparable = [
        row | {"turns": [{k: v for k, v in t.items() if k != "ms"} for t in row["turns"]]}
        for row in episodes
    ]
    payload = json.dumps(comparable, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def export_snapshot(path):
    for revision, files in ((BASE, PACKAGES), (HARNESS_REVISION, HARNESS)):
        tree = subprocess.check_output(
            ["git", "archive", "--format=zip", revision, "--", *files], cwd=ROOT
        )
        with zipfile.ZipFile(BytesIO(tree)) as archive:
            if revision == HARNESS_REVISION:
                found = {entry.filename for entry in archive.infolist() if not entry.is_dir()}
                if found != set(HARNESS):
                    raise ValueError("Incomplete historical harness")
            archive.extractall(path)


def verify():
    evidence_dir = ROOT / "docs/evidence"
    expected = json.loads((evidence_dir / "tau_shipping_checkpoint.json").read_bytes())
    current = json.loads((evidence_dir / "tau_shipping_chat_demo.json").read_bytes())["baseline"]
    if expected["checkpoint"] != BASE or current["code_sha256"] != expected["current_code"]:
        raise ValueError("Checkpoint or candidate digest mismatch")
    with tempfile.TemporaryDirectory(prefix="tau-baseline-") as folder:
        path = Path(folder)
        export_snapshot(path)
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("ECHOMIND_", "ANTHROPIC_", "OPENAI_", "REDIS_", "CHROMA_", "PROM_", "ALERT_")
            )
        }
        clean_env["ECHOMIND_MODE"] = "demo"
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "evaluation.tau_shipping_benchmark",
                "--mode",
                "baseline",
                "--k",
                "3",
                "--output",
                "old.json",
            ],
            env=clean_env,
            cwd=path,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        old = json.loads((path / "old.json").read_bytes())
    if old["code_sha256"] != expected["original_code_plus_harness"]:
        raise ValueError("Historical source or harness drift")
    check = {
        "trials": len(old["episodes"]),
        "steps": sum(len(r["turns"]) for r in old["episodes"]),
        "original_without_timing": fingerprint(old["episodes"]),
        "baseline_without_timing": fingerprint(current["episodes"]),
    }
    if (
        check != expected["shipping"]
        or check["original_without_timing"] != check["baseline_without_timing"]
    ):
        raise ValueError("Changed baseline. Inspect task, trace and state checks.")
    return check


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
