"""Typed runtime configuration. Demo never inherits live provider credentials."""

import json
import os
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    mode: Literal["demo", "live"] = "demo"
    data_dir: Path = ROOT / "data" / "runtime"
    skills_dir: Path = ROOT / "skills"
    max_skill_chars: int = Field(default=5000, ge=100, le=12000)
    redis_url: str = Field(default="", repr=False)
    redis_password: str = Field(default="", repr=False)
    chroma_host: str = ""
    chroma_port: int = Field(default=8001, ge=1, le=65535)
    chroma_path: Path | None = None
    provider: Literal["anthropic", "openai"] = "anthropic"
    model: str = ""
    api_key: str = Field(default="", repr=False)
    base_url: str | None = None
    admin_key: str = Field(default="", repr=False)
    users: dict[str, str] = Field(default_factory=dict, repr=False)
    origins: list[str] = Field(default_factory=list)
    allowed_hosts: list[str] = Field(default_factory=list)
    max_request_bytes: int = Field(default=11 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    monitor_interval: float = Field(default=10, ge=0.05, le=3600)
    prom_port: int = Field(default=0, ge=0, le=65535)
    webhook: str | None = Field(default=None, repr=False)
    baseline: Path | None = None
    chat_timeout: float = Field(default=45, gt=0, le=120)
    enable_profiles: bool = False
    memory_retrieval: Literal["semantic", "temporal"] = "temporal"
    memory_links: bool = False
    memory_summary: Literal["standard", "adaptive"] = "adaptive"
    intent_strategy: Literal["static", "retrieval", "dynamic", "adaptive"] = "retrieval"
    intent_support_path: Path | None = None
    intent_contrast: bool = False
    intent_service_review: bool = True
    intent_service_recovery: bool = True
    knowledge_fast_search: bool = True
    knowledge_domain_quality: bool = True
    knowledge_answer_ranking: Literal["off", "local", "live"] = "local"
    knowledge_fusion: Literal["rrf", "confidence", "balanced", "semantic", "catalog", "passage"] = (
        "confidence"
    )
    knowledge_bge_dir: Path | None = None
    knowledge_e5_dir: Path | None = None
    knowledge_catalog_dir: Path | None = None
    knowledge_encoder_device: Literal["cpu", "cuda"] = "cpu"
    knowledge_reranker_dir: Path | None = None
    knowledge_reranker_device: Literal["cpu", "cuda"] = "cpu"
    evidence_policy: Literal["legacy", "verified"] = "verified"
    retrieval_routing: Literal["full", "auto", "adaptive"] = "auto"

    @property
    def guard_answer_failure(self) -> bool:
        """A failed verified answer cannot imply a request for a ticket, on any index."""
        return (
            (
                self.retrieval_routing == "adaptive"
                or (
                    self.retrieval_routing == "auto"
                    and self.intent_strategy == "retrieval"
                    and self.provider == "openai"
                )
            )
            and self.mode == "live"
            and self.evidence_policy == "verified"
        )

    @property
    def adaptive_retrieval(self) -> bool:
        """Only calibrated FAQ scores can authorize the retrieval shortcut."""
        return (
            self.guard_answer_failure
            and self.knowledge_fusion == "confidence"
            and self.knowledge_bge_dir is None
            and self.knowledge_e5_dir is None
            # Only auto requires the KB's calibration check on every shortcut.
            and (self.knowledge_reranker_dir is None or self.retrieval_routing == "auto")
        )

    @model_validator(mode="after")
    def check_credentials(self):
        if self.intent_support_path is not None and self.intent_strategy != "retrieval":
            raise ValueError("Intent support requires the retrieval strategy")
        if self.intent_contrast and self.intent_support_path is None:
            raise ValueError("Contrastive routing needs an intent support bank")
        if self.knowledge_answer_ranking == "live" and (
            self.knowledge_fusion != "passage" or not self.knowledge_domain_quality
        ):
            raise ValueError("Live answer ranking requires passage with domain quality enabled")
        if self.knowledge_fusion == "passage" and (
            self.mode != "live"
            or self.knowledge_e5_dir is None
            or self.knowledge_reranker_dir is None
        ):
            raise ValueError("Use passage with the Live E5 encoder and BGE reranker directories")
        if self.knowledge_fusion == "catalog" or self.knowledge_catalog_dir is not None:
            if (
                self.mode != "live"
                or self.knowledge_fusion != "catalog"
                or self.knowledge_catalog_dir is None
                or self.knowledge_bge_dir is not None
                or self.knowledge_e5_dir is not None
                or self.knowledge_reranker_dir is not None
            ):
                raise ValueError(
                    "Use catalog with its own Live model directory and no other knowledge models"
                )
        if self.knowledge_e5_dir is not None and (
            self.knowledge_bge_dir is not None or self.mode != "live"
        ):
            raise ValueError("Select E5 as a single Live knowledge encoder")
        if self.knowledge_bge_dir is not None and self.mode != "live":
            raise ValueError("BGE is an opt-in Live knowledge index")
        if self.mode == "live":
            if (
                not self.model.strip()
                or not self.api_key.strip()
                or self.api_key.startswith("your_")
            ):
                prefix = "ECHOMIND_OPENAI" if self.provider == "openai" else "ANTHROPIC"
                raise ValueError(f"live 模式需要 {prefix}_API_KEY 和 {prefix}_MODEL")
            if self.provider == "openai":
                try:
                    url = httpx.URL(self.base_url or "")
                except httpx.InvalidURL:
                    raise ValueError("ECHOMIND_OPENAI_BASE_URL 无效") from None
                loopback = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
                if (
                    not url.host
                    or (url.scheme != "https" and not loopback)
                    or url.userinfo
                    or url.query
                    or url.fragment
                    or url.path.rstrip("/").endswith("/responses")
                ):
                    raise ValueError(
                        "请显式配置 ECHOMIND_OPENAI_BASE_URL，使用 HTTPS API 根地址，本机测试可用 HTTP"
                    )
            if not self.admin_key or not self.users:
                raise ValueError("live 模式需要 ECHOMIND_ADMIN_KEY 和 ECHOMIND_USERS")
            if not self.allowed_hosts:
                raise ValueError("live 模式需要显式配置 ALLOWED_HOSTS")
        if self.users or self.admin_key:
            keys = [self.admin_key, *self.users.values()]
            if (
                not self.users
                or any(len(k) < 16 or not k.isascii() or k.strip() != k for k in keys)
                or len(set(keys)) != len(keys)
            ):
                raise ValueError("请配置独立的管理员和用户令牌，至少 16 位 ASCII 字符")
            if any(
                not name.strip()
                or len(name) > 128
                or name.startswith("guest:")
                or name == "anonymous"
                for name in self.users
            ):
                raise ValueError("无效用户标识")
        return self

    @classmethod
    def from_env(cls):
        values = {**dotenv_values(ROOT / ".env"), **os.environ}
        mode = values.get("ECHOMIND_MODE", "demo")
        # Existing dotenv files may refer to production endpoints. Demo is opt-in
        # for remote stores via process environment (including Compose).
        env = values if mode == "live" else os.environ
        provider = (
            env.get("ECHOMIND_MODEL_PROVIDER", "anthropic").strip().lower()
            if mode == "live"
            else "anthropic"
        )
        prefix = "ECHOMIND_OPENAI" if provider == "openai" else "ANTHROPIC"
        raw_users = (env.get("ECHOMIND_USERS") or "").strip()
        try:
            users = json.loads(raw_users or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("ECHOMIND_USERS 必须是 JSON 对象") from exc
        if not isinstance(users, dict):
            raise ValueError("ECHOMIND_USERS 必须是 JSON 对象")
        return cls(
            mode=mode,
            data_dir=env.get("ECHOMIND_DATA_DIR", ROOT / "data" / "runtime"),
            skills_dir=env.get("ECHOMIND_SKILLS_DIR", ROOT / "skills"),
            max_skill_chars=env.get("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", 5000),
            redis_url=env.get("REDIS_URL", ""),
            redis_password=env.get("REDIS_PASSWORD", ""),
            chroma_host=env.get("CHROMA_HOST", ""),
            chroma_port=env.get("CHROMA_PORT", 8001),
            chroma_path=env.get("CHROMA_PERSIST_DIRECTORY") or None,
            provider=provider,
            model=env.get(prefix + "_MODEL", "") if mode == "live" else "",
            api_key=env.get(prefix + "_API_KEY", "") if mode == "live" else "",
            base_url=(env.get(prefix + "_BASE_URL") or None) if mode == "live" else None,
            admin_key=env.get("ECHOMIND_ADMIN_KEY", ""),
            users=users,
            origins=[s.strip() for s in env.get("CORS_ALLOW_ORIGINS", "").split(",") if s.strip()],
            allowed_hosts=[
                s.strip().lower() for s in env.get("ALLOWED_HOSTS", "").split(",") if s.strip()
            ],
            max_request_bytes=env.get("MAX_REQUEST_BYTES", 11 * 1024 * 1024),
            monitor_interval=env.get("MONITOR_INTERVAL", 10),
            prom_port=env.get("PROMETHEUS_PORT", 0),
            webhook=env.get("ALERT_WEBHOOK_URL") if mode == "live" else None,
            baseline=env.get("EVAL_BASELINE_PATH") or None,
            chat_timeout=env.get("CHAT_TIMEOUT", 45),
            enable_profiles=env.get("ENABLE_PROFILES", "false"),
            intent_strategy=env.get(
                "ECHOMIND_INTENT_STRATEGY", cls.model_fields["intent_strategy"].default
            ),
            intent_support_path=env.get("ECHOMIND_INTENT_SUPPORT_PATH") or None,
            intent_contrast=env.get("ECHOMIND_INTENT_CONTRAST", "false"),
            intent_service_review=env.get("ECHOMIND_INTENT_SERVICE_REVIEW", "true"),
            intent_service_recovery=env.get("ECHOMIND_INTENT_SERVICE_RECOVERY", "true"),
            knowledge_fast_search=env.get("ECHOMIND_KNOWLEDGE_FAST_SEARCH", "true"),
            knowledge_domain_quality=env.get("ECHOMIND_KNOWLEDGE_DOMAIN_QUALITY", "true"),
            knowledge_answer_ranking=env.get("ECHOMIND_KNOWLEDGE_ANSWER_RANKING", "local"),
            knowledge_e5_dir=(env.get("ECHOMIND_KNOWLEDGE_E5_DIR") or None)
            if mode == "live"
            else None,
            knowledge_catalog_dir=(env.get("ECHOMIND_KNOWLEDGE_CATALOG_DIR") or None)
            if mode == "live"
            else None,
            knowledge_encoder_device=env.get("ECHOMIND_KNOWLEDGE_ENCODER_DEVICE", "cpu"),
            knowledge_bge_dir=(env.get("ECHOMIND_KNOWLEDGE_BGE_DIR") or None)
            if mode == "live"
            else None,
            knowledge_reranker_dir=env.get("ECHOMIND_KNOWLEDGE_RERANKER_DIR") or None,
            knowledge_reranker_device=env.get("ECHOMIND_KNOWLEDGE_RERANKER_DEVICE", "cpu"),
            knowledge_fusion=env.get(
                "ECHOMIND_KNOWLEDGE_FUSION", cls.model_fields["knowledge_fusion"].default
            ),
            evidence_policy=env.get(
                "ECHOMIND_EVIDENCE_POLICY", cls.model_fields["evidence_policy"].default
            ),
            memory_summary=env.get(
                "ECHOMIND_MEMORY_SUMMARY", cls.model_fields["memory_summary"].default
            ),
            memory_links=env.get("ECHOMIND_MEMORY_LINKS", "false"),
            memory_retrieval=env.get(
                "ECHOMIND_MEMORY_RETRIEVAL", cls.model_fields["memory_retrieval"].default
            ),
            retrieval_routing=env.get(
                "ECHOMIND_RETRIEVAL_ROUTING", cls.model_fields["retrieval_routing"].default
            ),
        )
