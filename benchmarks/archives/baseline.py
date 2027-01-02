"""Immutable source identities for measurements taken before the package migration.

Keep these separate from live checkpoints. Only historical readers may use the
previous tree. New model requests and resumed measurements fingerprint this checkout.
"""

import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name("v7_sources.json")
EXPECTED = "92f2a98bd0660a3cd0daecefa180a9eb04aae08e19e480be0abc4f95bef64243"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest(path=MANIFEST):
    raw = path.read_text(encoding="utf-8")
    if sha(raw) != EXPECTED:
        raise ValueError("Changed source manifest for the pre-migration experiments")
    return json.loads(raw)


_RELEASE = manifest()
COMMIT = _RELEASE["commit"]
SERVICE = _RELEASE["service"]
SOURCES = _RELEASE["sources"]


def group(name):
    return {path: SOURCES[path] for path in _RELEASE["groups"][name]}


def intent_sources(extra=None):
    modules = {
        "support": "core/intent_support.py",
        "contrasts": "core/intent_contrast.py",
        "driver": "evaluation/intent_revision.py",
        "service": "core/service_intents.py",
        "splitter": "evaluation/intent_focus_split.py",
        "experiment": "evaluation/intent_focus.py",
        "recovery": "core/service_recovery.py",
        "holdout": "evaluation/intent_recovery_split.py",
    }
    if extra:
        modules[extra] = {
            "defaults": "scripts/verify_intent_defaults.py",
            "extension": "evaluation/contact_generalization.py",
        }[extra]
    return {"code": _RELEASE["intent"], **{k: SOURCES[f] for k, f in modules.items()}}


def path_selector():
    paths = (
        "memory/episode_paths.py",
        "memory/episode_links.py",
        "memory/episode_ranking.py",
        "memory/episode_subjects.py",
        "core/lexicon.py",
        "core/personal_recall.py",
    )
    payload = {p: SOURCES[p] for p in paths}
    return sha(json.dumps(payload, sort_keys=True, ensure_ascii=False))
