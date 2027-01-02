"""Historical comparisons must never pick up today's tool implementations."""

from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from benchmarks.shipping import verify_tau_checkpoint as snapshot


def bundle(files, content):
    output = BytesIO()
    with ZipFile(output, "w") as tree:
        for name in files:
            tree.writestr(name, content)
    return output.getvalue()


def test_pinned_harness_is_overlaid_on_the_unmodified_old_app(tmp_path, monkeypatch):
    app = bundle(["api/service.py", "core/shipping_state.py"], "baseline")
    harness = bundle(snapshot.HARNESS, "historical")
    archive = Mock(side_effect=[app, harness])
    monkeypatch.setattr(snapshot.subprocess, "check_output", archive)
    snapshot.export_snapshot(tmp_path)
    first, second = archive.call_args_list
    assert first.args[0][3:] == [snapshot.BASE, "--", *snapshot.PACKAGES]
    assert second.args[0][3:] == [snapshot.HARNESS_REVISION, "--", *snapshot.HARNESS]
    assert snapshot.BASE != snapshot.HARNESS_REVISION
    assert (tmp_path / "api/service.py").read_text() == "baseline"
    assert all((tmp_path / f).read_text() == "historical" for f in snapshot.HARNESS)


@pytest.mark.parametrize("mismatch", ["extra", "missing"])
def test_snapshot_cannot_overlay_unreviewed_or_incomplete_code(tmp_path, monkeypatch, mismatch):
    paths = list(snapshot.HARNESS)
    if mismatch == "extra":
        paths.append("api/service.py")
    else:
        paths.pop()
    archive = Mock(side_effect=[bundle(["api/service.py"], "baseline"), bundle(paths, "wrong")])
    monkeypatch.setattr(snapshot.subprocess, "check_output", archive)
    with pytest.raises(ValueError, match="historical harness"):
        snapshot.export_snapshot(tmp_path)
    assert (tmp_path / "api/service.py").read_text() == "baseline"
