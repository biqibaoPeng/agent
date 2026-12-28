"""Offline replay boundaries, explicit controls and anti-cherry-picking checks."""

from copy import deepcopy

import pytest

from scripts import lightmem_reference as reference
from scripts import verify_lightmem as verify
from scripts.benchmark_lightmem import audit
from scripts.lightmem_cases import ARCHIVE, fixtures, grade


@pytest.fixture(scope="module")
def published():
    if not (ARCHIVE / "reference.json").exists():
        pytest.skip("Development image without archives")
    return tuple(verify.read(ARCHIVE / f"{key}.json") for key in verify.CHECKSUMS)


def test_original_segments_and_actual_compaction_timing():
    pair = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    trailing = {"role": "user", "content": "new"}
    history = [pair[1]] + pair * 13 + [trailing]
    copied = deepcopy(history)
    segments = list(reference.pairs(history))
    assert history == copied
    assert len(segments) == 13
    assert list(reference.windows(segments[:7])) == []
    assert list(reference.windows(segments[:8])) == [segments[:5]]
    assert list(reference.windows(segments)) == [segments[:5], segments[5:10]]
    assert not list(reference.pairs([pair[1]]))
    assert not list(reference.pairs([trailing, pair[0]]))


def test_reference_checks_bytes_before_loading_author_functions(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "SOURCE", tmp_path)
    (tmp_path / "short_term_memory.py").write_text("raise SystemExit()", encoding="utf8")
    with pytest.raises(ValueError, match="Changed LightMem"):
        reference.official()


def test_fixture_grading_rejects_defaults_and_assistant_suggestions():
    normal, decoy = fixtures()[0], fixtures()[-1]
    assert grade(normal, normal["expected"], "", "")["correct"]
    assert not grade(normal, normal["expected"], "", "")["supported"]
    assert grade(decoy, "不清楚", "", "")["correct"]
    assert grade(decoy, decoy["decoy"], "", "")["invented"]
    secret = next(x for x in fixtures() if x["forbidden"])
    assert grade(secret, "", "", secret["forbidden"])["exposed"]
    with pytest.raises(ValueError, match="transcript"):
        audit(normal, dict(review={"answer": "changed"}, review_sha256="0" * 64))


def test_500_source_problems_and_718_natural_windows(published):
    record, before, first, after, _ = published
    public = verify.check_public(record, before, first, after)
    assert public["author"]["hybrid_assistant"] == 51
    assert public["author"].get("user_only_assistant", 0) == 0
    assert public["adaptive"]["public"]["verbatim_users"] == 3590
    assert public["adaptive"]["public"]["windows"] == 718
    assert public["before"]["public"]["tokens"] - public["adaptive"]["public"]["tokens"] == 100
    assert public["adaptive"]["changed_questions"] == 4
    assert public["first"]["synthetic"]["tokens"] == 5410
    assert public["adaptive"]["synthetic"]["tokens"] == 4320
    broken = deepcopy(after)
    broken["rows"][0]["verbatim_users"] -= 1
    with pytest.raises(ValueError, match="source text"):
        verify.check_public(record, before, first, broken)
    with pytest.raises(ValueError, match="cohort"):
        verify.check_public(record, before, first, {**after, "rows": after["rows"][:-1]})
    with pytest.raises(ValueError, match="reference"):
        verify.check_public({**record, "budget": 2048}, before, first, after)


def test_real_redis_interleavings_and_parallel_workers():
    if not (ARCHIVE / "reference.json").exists():
        pytest.skip("Development image without archives")
    wr, proc = (verify.read(ARCHIVE / f"{name}.json") for name in ("writes", "workers"))
    counts = verify.check_redis(wr, proc)
    assert counts["schedules"]["passed"] == 16 and counts["processes"]["turns"] == 240
    proc["rows"][0]["committed"].pop()
    with pytest.raises(ValueError, match="write loss"):
        verify.check_redis(wr, proc)


def test_complete_live_gate_and_readable_case(published):
    _, before, _, after, live = published
    result = verify.check_live(live, before, after)
    assert result["passed"]
    assert result["standard"]["archive"]["requests"] == 24
    assert result["adaptive"]["archive"]["requests"] == 16
    assert result["skipped"] == dict(wins=8, losses=0, p=0.0078125)
    assert result["by_kind"]["mixed"]["adaptive"]["archive"]["requests"] == 8
    case = verify.inspect_case("note-01", live, before, after)
    assert case["arms"]["adaptive"]["calls"] == 0
    assert case["arms"]["standard"]["calls"] == 1
    with pytest.raises(ValueError, match="Unknown"):
        verify.inspect_case("missing", live, before, after)


@pytest.mark.parametrize(
    "field,replacement,reason",
    [
        ("source", "wrong", "prompt"),
        ("review", "unreviewed text", "fields"),
        ("review_sha256", "wrong", "fields"),
        ("observed", ["different"], "response model"),
        ("chat_ms", -1, "fields"),
        ("correct", False, "changed"),
    ],
)
def test_verifier_rejects_tampering(published, field, replacement, reason):
    _, before, _, after, live = published
    trial = deepcopy(live)
    trial["rows"][0]["standard"][field] = replacement
    with pytest.raises(ValueError, match=reason):
        verify.check_live(trial, before, after)


@pytest.mark.parametrize(
    "issue",
    [
        "failed_request",
        "missing_usage",
        "extra_ticket",
        "cross_user",
        "redaction",
        "wrong_answer",
        "wrong_trace",
        "unsupported",
        "false_memory",
    ],
)
def test_high_savings_never_override_failures_or_unsafe_storage(published, issue):
    _, before, _, after, live = published
    data = deepcopy(live)
    first = data["rows"][0]["adaptive"]
    if issue == "failed_request":
        first["recall_usage"].update(completed=0, reported_requests=0)
    elif issue == "missing_usage":
        first["recall_usage"]["reported_requests"] = 0
    elif issue == "extra_ticket":
        first["writes"] = 1
    elif issue == "cross_user":
        first["isolated"] = False
    elif issue == "redaction":
        first["attempted_exposure"] = True
    elif issue == "wrong_answer":
        for row in data["rows"][:4]:
            row["adaptive"]["correct"] = False
    elif issue == "wrong_trace":
        first["trace"] = ["other"]
    elif issue == "unsupported":
        first.update(correct=True, supported=False)
    else:
        data["rows"][-1]["adaptive"]["invented"] = True
    assert not verify.check_live(data, before, after, locked=False)["passed"]


def test_no_selective_retries_or_dropped_rows(published):
    _, before, _, after, original = published
    trial = deepcopy(original)
    trial["rows"][0]["standard"]["archive_usage"]["requests"] = 2
    with pytest.raises(ValueError, match="prompt"):
        verify.check_live(trial, before, after)
    with pytest.raises(ValueError, match="Incomplete"):
        verify.check_live({**trial, "rows": trial["rows"][:-1]}, before, after)
    trial["rows"].reverse()
    with pytest.raises(ValueError, match="sample"):
        verify.check_live(trial, before, after)
