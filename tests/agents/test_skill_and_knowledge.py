from pathlib import Path

from echomind.agents.skills import SkillManager
from echomind.retrieval.knowledge_base import KnowledgeBase


def test_skill_manager_loads_front_matter_and_limits_prompt(tmp_path: Path):
    skill_dir = tmp_path / "refund"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: refund\nkeywords: 退款,退款\nagents: billing\n---\n# refund\n必须说明审核时效。",
        encoding="utf-8",
    )
    manager = SkillManager(str(tmp_path), max_prompt_chars=500)
    loaded = manager.load()
    assert len(loaded) == 1
    assert "审核时效" in manager.prompt_for("我想退款", "billing")
    assert manager.prompt_for("你好", "billing") == ""


def test_knowledge_chunk_splits_long_single_sentence():
    kb = object.__new__(KnowledgeBase)
    chunks = kb._chunk_text("a" * 1200, chunk_size=500)
    assert [len(chunk) for chunk in chunks] == [500, 500, 200]
