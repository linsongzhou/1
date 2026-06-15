from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


@dataclass
class InversionResult:
    model_log_resistivity: np.ndarray
    resistivity_ohm_m: np.ndarray
    predicted_log_data: np.ndarray
    observed_log_data: np.ndarray
    residual: np.ndarray
    convergence: pd.DataFrame
    mesh_dataframe: pd.DataFrame
    backend_name: str
    converged: bool
    message: str
    extras: dict[str, Any] = field(default_factory=dict)


class DCInversionBackend(Protocol):
    backend_name: str

    def run_inversion(self, survey, mesh, settings: dict[str, Any], priors: dict[str, Any] | None = None) -> InversionResult:
        ...

    def predict(self, survey, mesh, model_log_resistivity: np.ndarray) -> np.ndarray:
        ...


def get_default_backend(prefer: str = "auto"):
    """Return SimPEG backend if available, otherwise a deterministic lightweight backend."""
    if prefer in {"auto", "simpeg"}:
        from src.inversion.simpeg_dc_backend import SimPEGDCBackend

        backend = SimPEGDCBackend()
        if backend.is_available():
            return backend
        if prefer == "simpeg":
            return backend
    from src.inversion.lightweight_dc_backend import LightweightDCKernelBackend

    return LightweightDCKernelBackend()

