import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CACHE = tempfile.mkdtemp(prefix="rdt_test_cache_")
os.environ["RDT_CACHE"] = _CACHE          # before rdt.data is imported
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)


@pytest.fixture(scope="session")
def tiny_cfg():
    from rdt.config import RunConfig
    return RunConfig.smoke("Quad3D_fixg", seeds=(41, 42), N=64, width=16, width_A=8, steps=6, batch=32,
                           tag="pytest")


@pytest.fixture()
def runs(tmp_path):
    return tmp_path / "runs"


def has_external():
    return (ROOT / "external" / "FEtransfer").exists() and (ROOT / "external" / "fe011" / "FunctionEncoder").exists()


def has_camel():
    return (ROOT / "external" / "CAMEL" / "models" / "camel.py").exists()
