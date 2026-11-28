import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# The tiny InteriorGS sample rendered by scripts/make_fixture.py (git-ignored: InteriorGS is
# non-commercial and may not be redistributed).
FIXTURE = Path(os.environ.get("MSG_FIXTURE", REPO / "data" / "fixtures" / "interiorgs_tiny"))


@pytest.fixture(scope="session")
def fixture_run():
    if not (FIXTURE / "instructions.jsonl").exists():
        pytest.skip(f"no fixture at {FIXTURE}; run: conda run -n msg-nav python scripts/make_fixture.py")
    return FIXTURE
