from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from btplanner.world import World, default_world


@pytest.fixture(scope="session")
def world() -> World:
    return default_world()
