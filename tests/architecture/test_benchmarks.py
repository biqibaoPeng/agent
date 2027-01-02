"""Keep historical measurements reproducible without reusing them as new Live runs."""

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks import __main__ as cli
from benchmarks.archives import baseline, intent_reference, release
from benchmarks.intent import live_intent_benchmark as intent
from benchmarks.multihop import recheck_episode_paths as repeat
from benchmarks.multihop import transfer_episode_paths as transfer
from benchmarks.ranking import answer_live


def test_all_offline_jobs_are_unique_importable_source_files():
    plan = list(cli.commands(json.loads(cli.CHECKS.read_bytes()), []))
    assert len(plan) == len({(module, *args) for _, module, args in plan})
    for _, module, _ in plan:
        assert (cli.ROOT / (module.replace(".", "/") + ".py")).is_file()


@pytest.mark.parametrize("flag", ["--live", "--run", "--fetch", "--output", "../../outside"])
def test_offline_runner_refuses_live_or_mutating_options(flag):
    with pytest.raises(ValueError, match="Unsupported offline"):
        list(cli.commands({"intent": ["benchmarks.intent.verify_live_intent " + flag]}, []))


def test_offline_runner_rejects_unknown_modules_and_groups():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        list(cli.commands({}, ["unknown"]))
    with pytest.raises(ValueError, match="Invalid check module"):
        list(cli.commands({"bad": ["scripts.demo"]}, []))


def test_jobs_scrub_provider_and_customer_credentials(monkeypatch):
    for name in ("OPENAI_API_KEY", "ECHOMIND_USERS", "ANTHROPIC_API_KEY", "REDIS_PASSWORD"):
        monkeypatch.setenv(name, "never-forward")

    def isolated(command, *, env, **kwargs):
        assert "never-forward" not in env.values()
        assert env["ECHOMIND_MODE"] == "demo"
        assert kwargs["stdin"] == subprocess.DEVNULL
        return subprocess.CompletedProcess(command, 0, stdout="ok")

    monkeypatch.setattr(cli.subprocess, "run", isolated)
    assert cli.run(("archives", "benchmarks.archives.release", []))[1] is None


def test_a_changed_original_cannot_be_substituted(tmp_path):
    tampered = tmp_path / "manifest.json"
    tampered.write_text(baseline.MANIFEST.read_text(encoding="utf8") + " ", encoding="utf8")
    with pytest.raises(ValueError, match="manifest"):
        baseline.manifest(tampered)
    with pytest.raises(ValueError, match="Unexpected source"):
        intent_reference.check("shipping.py", "pass")
    with pytest.raises(ValueError, match="Archived results"):
        release.artifacts(tmp_path)


def test_new_intent_and_retrieval_runs_have_current_source_identities():
    assert intent.fingerprint() != baseline.intent_sources()["code"]
    sources = answer_live.sources()
    assert {
        "echomind/retrieval/storage.py",
        "echomind/retrieval/passages/factory.py",
    } <= sources.keys()
    assert "echomind/intent/templates.py" in intent.INPUTS
    assert all((cli.ROOT / Path(name)).is_file() for name in sources)
    assert "mcp/knowledge_base.py" not in sources


def test_historical_reader_cannot_be_resumed_as_a_new_experiment():
    recorded = json.loads(repeat.ARCHIVE.read_bytes())
    base = repeat.load()
    with pytest.raises(ValueError, match="follow-up inputs"):
        repeat.verify(recorded, base, archived=False)
    former = json.loads(transfer.ARCHIVE.read_bytes())
    cases = transfer.sample()
    assert transfer.verify(former, cases, archived=True)["exact"]["adaptive"] == 16
    with pytest.raises(ValueError, match="Unknown transfer"):
        transfer.verify(former, cases)
