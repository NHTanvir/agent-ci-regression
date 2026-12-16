from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agent_ci_regression.case import AgentCase
from tests.sample_agent import REAL_CALLS, FakeProvider


@pytest.fixture
def provider() -> Iterator[FakeProvider]:
    fake = FakeProvider()
    REAL_CALLS.clear()
    yield fake
    fake.stop()


@pytest.fixture
def cases(tmp_path: Path) -> Path:
    return tmp_path / "agent_cases"


def recorded(directory: Path, name: str = "refund") -> AgentCase:
    return AgentCase(name, directory / name, "record")


def replayed(directory: Path, name: str = "refund") -> AgentCase:
    return AgentCase(name, directory / name, "replay")
