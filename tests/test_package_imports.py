"""Public imports and data-only commands in an interpreter with no preload."""

import subprocess
import sys
from pathlib import Path


def test_evidence_reader_does_not_initialize_the_service_graph():
    script = """
import sys
import memplex
from memplex.operations import OperationsEvidenceError, load_operations_report

assert 'memplex.service' not in sys.modules
assert 'memplex.core.engine' not in sys.modules
assert set(memplex.__all__) == {'MemplexService', 'CoreEngine', 'main'}
assert set(memplex.__all__).issubset(dir(memplex))
assert not hasattr(memplex, 'not_a_public_export')
assert 'memplex.service' not in sys.modules

from memplex import CoreEngine, MemplexService
from memplex.core import CoreEngine as Engine
from memplex.service import MemplexService as Service
assert memplex.MemplexService is MemplexService is Service
assert memplex.CoreEngine is CoreEngine is Engine
assert callable(memplex.main)
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=30,
    )
