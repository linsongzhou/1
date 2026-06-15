import pytest

from src.inversion.base_backend import get_default_backend
from src.inversion.simpeg_dc_backend import SimPEGDCBackend


def test_simpeg_backend_availability_contract():
    backend = SimPEGDCBackend()
    default_backend = get_default_backend("auto")
    assert hasattr(default_backend, "run_inversion")
    if not backend.is_available():
        with pytest.raises(RuntimeError, match="SimPEG"):
            backend.run_inversion(None, None, {}, None)

