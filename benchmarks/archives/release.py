"""Verify measured data without treating the refactored code as the measured checkout."""

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

from benchmarks.archives import baseline

ROOT = Path(__file__).resolve().parents[2]
# Relative names in the published revision. CRLF checkouts normalize to LF.
FROZEN = "0aadcefb64d2589e66e88e64b677317136b3857bf754c2aad3b7b02b43b5ee76"


def artifacts(root=ROOT):
    paths = [
        *(root / "docs/evidence").rglob("*.json"),
        *(root / "fixtures").glob("*.json"),
    ]
    result = {}
    for path in paths:
        key = path.relative_to(root).as_posix().replace("fixtures/", "evaluation/datasets/", 1)
        result[key] = baseline.sha(path.read_text(encoding="utf-8"))
    if baseline.sha(json.dumps(result, sort_keys=True)) != FROZEN:
        raise ValueError("Archived results or evaluation inputs differ from the published revision")
    return len(result)


def verify_git():
    """Optional source audit. Read the exact commit without importing its code or changing branches."""
    packages = ["agents", "api", "core", "evaluation", "mcp", "memory", "tools"]
    raw = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            baseline.COMMIT,
            *packages,
            "monitor",
            "scripts",
            "skills/shipping_support/SKILL.md",
        ],
        cwd=ROOT,
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as snapshot:

        def source(name):
            return snapshot.read(name).decode("utf-8").replace("\r\n", "\n")

        for filename, digest in baseline.SOURCES.items():
            if baseline.sha(source(filename)) != digest:
                raise ValueError(f"Changed pre-migration source {filename}")
        files = [
            name
            for name in snapshot.namelist()
            if name.count("/") == 1 and name.split("/")[0] in packages and name.endswith(".py")
        ]
        signature = hashlib.sha256()
        for filename in sorted([*files, "skills/shipping_support/SKILL.md"]):
            signature.update(filename.encode() + b"\0")
            signature.update(bytes.fromhex(baseline.sha(source(filename))))
        if signature.hexdigest() != baseline.SERVICE:
            raise ValueError("Original API fingerprint mismatch")
        inputs = [
            "core/intent_recognizer.py",
            "core/intent_boundaries.py",
            "core/intent_examples.py",
            "core/openai_responses.py",
            "core/shipping.py",
            "core/llm_utils.py",
        ]
        if baseline.sha("".join(map(source, inputs))) != baseline.intent_sources()["code"]:
            raise ValueError("Original classifier fingerprint mismatch")


def verify():
    from benchmarks.intent import contact_generalization, intent_focus, verify_intent_defaults
    from benchmarks.shipping import verify_shipping_snapshot

    count = artifacts()

    def read(path):
        return json.loads(path.read_bytes())

    verify_intent_defaults.summarize_frozen(read(verify_intent_defaults.ARCHIVE))
    contact_generalization.verify_frozen(
        read(intent_focus.RECOVERY), read(contact_generalization.ARCHIVE)
    )
    reads = ROOT / "docs/evidence/rag/reads"
    for name in ("contact", "service_catalog", "service_passage", "service_listwise"):
        if read(reads / f"{name}.json")["code"] != baseline.SERVICE:
            raise ValueError(f"Unexpected measured application for {name}")
    runs = read(reads / "shipping.json")
    if any(a["code"] != baseline.SERVICE for a in runs["attempts"]):
        raise ValueError("Unexpected shipping application")
    verify_shipping_snapshot.validate(runs)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", action="store_true", help="Also check the original local commit")
    if parser.parse_args().git:
        verify_git()
    print("Verified", verify(), "immutable inputs and reports from", baseline.COMMIT)
