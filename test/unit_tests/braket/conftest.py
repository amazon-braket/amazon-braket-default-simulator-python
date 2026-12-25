import os
import tempfile

import pytest
import numba as nb

# Every pytest-xdist worker needs its own cache because numba writes the cache files without a lock
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(
        tempfile.gettempdir(), "numba_cache", os.environ["PYTEST_XDIST_WORKER"]
    )
    nb.config.reload_config()


@pytest.fixture(autouse=True)
def _set_threshold_for_all_tests(monkeypatch):
    """Automatically set _QUBIT_THRESHOLD for all tests"""
    monkeypatch.setattr("braket.default_simulator.linalg_utils._QUBIT_THRESHOLD", nb.int32(5))
