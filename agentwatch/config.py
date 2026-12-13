"""Settings from environment variables, with defaults that run offline."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    return float(env.get(key, default))


@dataclass(frozen=True)
class Settings:
    backend: str  # "offline" or "claude"
    model: str
    effort: str
    max_turns: int
    daily_budget_usd: float
    user_hourly_budget_usd: float
    user_daily_cap_usd: float | None
    sim_latency_scale: float
    trace_content: bool
    request_log: Path | None
    drift_window: int
    eval_interval_s: float
    enable_admin: bool
    max_user_labels: int
    host: str
    port: int

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        backend = env.get("AGENT_BACKEND") or ("claude" if env.get("ANTHROPIC_API_KEY") else "offline")
        if backend not in ("offline", "claude"):
            raise ValueError("AGENT_BACKEND must be 'offline' or 'claude'")
        cap = env.get("AGENT_USER_DAILY_CAP_USD")
        log = env.get("AGENT_REQUEST_LOG")
        return cls(
            backend=backend,
            model=env.get("AGENT_MODEL", "claude-opus-5-5"),
            effort=env.get("AGENT_EFFORT", "medium"),
            max_turns=int(env.get("AGENT_MAX_TURNS", 8)),
            daily_budget_usd=_float(env, "AGENT_DAILY_BUDGET_USD", 50.0),
            user_hourly_budget_usd=_float(env, "AGENT_USER_HOURLY_BUDGET_USD", 10.0),
            user_daily_cap_usd=float(cap) if cap else None,
            sim_latency_scale=_float(env, "AGENT_SIM_LATENCY_SCALE", 1.0),
            trace_content=env.get("AGENT_TRACE_CONTENT") == "1",
            request_log=Path(log) if log else None,
            drift_window=int(env.get("AGENT_DRIFT_WINDOW", 200)),
            eval_interval_s=_float(env, "AGENT_EVAL_INTERVAL_S", 7 * 24 * 3600),
            enable_admin=env.get("AGENT_ENABLE_ADMIN") == "1",
            max_user_labels=int(env.get("AGENT_MAX_USER_LABELS", 50)),
            host=env.get("AGENT_HOST", "0.0.0.0"),
            port=int(env.get("AGENT_PORT", 8000)),
        )
