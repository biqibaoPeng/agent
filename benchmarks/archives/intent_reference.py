"""Load the original recognizer and its dependencies from a verified local Git revision."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ORIGIN = "8adb51f552a85bd93c6beb888fc5e1e133536203"
ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "_echomind_reference_" + ORIGIN[:10]
FILES = {
    "intent_recognizer.py": "50a4989a0bce6e9d34c733cfce8d544102e9e573be85ba681cc6627943198b22",
    "intent_examples.py": "a0ff934c75b6780fe79705eff755e6271550035e4a39278464456bf8d9a40401",
    "shipping.py": "edb7ffa78078f328fade4c239c31fc97ad0a18ccd0a964dedd29a652b9cae352",
    "openai_responses.py": "fb67ddc292ee164a582a17d79f424d24eaa7425041b2f6a3538bc19517fd3afd",
    "llm_utils.py": "88cd14e9d9e7b9472c51abafe9e3a58ac5731019425d6ab6f379d1d0c37d2db2",
    "lexicon.py": "0e13ba460c9f83da322c87804f8a82b1f6c420e67d8c81d4509d23b949f1ce46",
    "evidence.py": "2e90bb1bd85a8793257619ff37956c789b433318602f1daabfdf6789a5821225",
}


def check(name, source):
    if hashlib.sha256(source.encode()).hexdigest() != FILES.get(name):
        raise ValueError(f"Use the pinned recognizer at {ORIGIN}. Unexpected source {name}")


def snapshot():
    raw = subprocess.check_output(
        ["git", "archive", "--format=zip", ORIGIN, *("core/" + name for name in FILES)],
        cwd=ROOT,
    )
    sources = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in FILES:
            source = archive.read("core/" + name).decode("utf-8").replace("\r\n", "\n")
            check(name, source)
            sources[name] = source
    return sources


def reference_class(path=None):
    """Load once at CLI startup. Never import modules or bytecode from a supplied directory."""
    if path is not None:
        if path.name != "intent_recognizer.py":
            raise ValueError(f"Use the pinned recognizer at {ORIGIN}")
        check(path.name, path.read_text(encoding="utf-8"))
    sources = snapshot()
    with tempfile.TemporaryDirectory(prefix="intent-reference-") as tmp:
        for name, source in sources.items():
            # The seven verified files use eager absolute imports. Scope them to this package.
            (Path(tmp) / name).write_text(source.replace("from core.", "from ."), encoding="utf-8")
        spec = importlib.util.spec_from_file_location(
            PACKAGE, Path(tmp) / "intent_recognizer.py", submodule_search_locations=[tmp]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = module
        try:
            spec.loader.exec_module(module)
            return module.IntentRecognizer
        finally:
            for key in list(sys.modules):
                if key == PACKAGE or key.startswith(PACKAGE + "."):
                    del sys.modules[key]
