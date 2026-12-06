import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import magicdec_cpu  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_flashinfer(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", magicdec_cpu.fake_flashinfer())
