"""Runtime configuration, read only from environment variables (no secrets in the repo)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


@dataclass(frozen=True)
class Settings:
    llm: str
    model: str
    effort: str
    price_in_per_mtok: float
    price_out_per_mtok: float
    max_repairs: int
    seed: int
    runs_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm=_env("BTP_LLM", "mock"),
            model=_env("BTP_MODEL", "claude-opus-5-5"),
            effort=_env("BTP_EFFORT", "medium"),
            price_in_per_mtok=float(_env("BTP_PRICE_IN_PER_MTOK", "4.0")),
            price_out_per_mtok=float(_env("BTP_PRICE_OUT_PER_MTOK", "20.0")),
            max_repairs=int(_env("BTP_MAX_REPAIRS", "2")),
            seed=int(_env("BTP_SEED", "0")),
            runs_dir=Path(_env("BTP_RUNS_DIR", "runs")),
        )
