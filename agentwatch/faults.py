"""Fault injection, so the load run can show each alert firing on purpose.

Off by default. The server only lets you change it when AGENT_ENABLE_ADMIN=1.
"""

from __future__ import annotations

import random
import threading
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class FaultConfig:
    llm_error_rate: float = 0.0  # share of model calls that raise
    tool_error_rate: float = 0.0  # share of tool calls that fail
    slow_rate: float = 0.0  # share of model calls that get extra delay
    slow_seconds: float = 0.0  # how much extra delay
    answer_drift: float = 0.0  # share of offline answers that use the wrong note, uncited


class FaultInjector:
    def __init__(self, seed: int = 7):
        self._config = FaultConfig()
        self._lock = threading.Lock()
        self._rng = random.Random(seed)

    @property
    def config(self) -> FaultConfig:
        with self._lock:
            return FaultConfig(**asdict(self._config))

    def update(self, values: dict[str, Any]) -> FaultConfig:
        allowed = {f.name for f in fields(FaultConfig)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown fault settings: {sorted(unknown)}")
        with self._lock:
            for key, value in values.items():
                number = float(value)
                if number < 0 or (key != "slow_seconds" and number > 1):
                    raise ValueError(f"{key} out of range: {value}")
                setattr(self._config, key, number)
            return FaultConfig(**asdict(self._config))

    def reset(self) -> None:
        with self._lock:
            self._config = FaultConfig()

    def roll(self, rate: float) -> bool:
        if rate <= 0:
            return False
        with self._lock:
            return self._rng.random() < rate
