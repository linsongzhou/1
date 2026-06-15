from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.inversion.base_backend import InversionResult
from src.inversion.data_weights import apparent_resistivity_to_log_data, build_data_weights, log_model_to_resistivity


class LightweightDCKernelBackend:
    """Deterministic engineering DC kernel backend used when SimPEG is unavailable.

    It is not advertised as a full finite-volume SimPEG inversion. It provides a
    stable local backend for demos, tests and workflow validation using ABMN
    geometry-dependent sensitivity kernels.
    """

    backend_name = "lightweight_dc_kernel"

    def build_sensitivity_matrix(self, survey, mesh) -> np.ndarray:
        centers = mesh.cell_centers
        pos = survey.electrode_positions
        abmn = survey.abmn_indices
        rows = []
        for a_i, b_i, m_i, n_i in abmn:
            a, b, m, n = pos[a_i], pos[b_i], pos[m_i], pos[n_i]
            kernel = (
                green_distance(a, centers)
                + green_distance(b, centers)
                + green_distance(m, centers)
                + green_distance(n, centers)
            )
            mid = (a + b + m + n) / 4.0
            spread = max(np.linalg.norm(a[:2] - b[:2]), np.linalg.norm(m[:2] - n[:2]), 1.0)
            focus = np.exp(-np.linalg.norm(centers[:, :2] - mid[:2], axis=1) / max(spread * 1.3, 1.0))
            depth_decay = np.exp(-np.maximum(mesh.depth, 0) / max(spread * 0.75, 15.0))
            row = kernel * focus * depth_decay
            total = row.sum()
            rows.append(row / total if total > 0 else np.full(mesh.n_cells, 1.0 / mesh.n_cells))
        return np.vstack(rows)

    def predict(self, survey, mesh, model_log_resistivity: np.ndarray) -> np.ndarray:
        return self.build_sensitivity_matrix(survey, mesh) @ model_log_resistivity

    def run_inversion(self, survey, mesh, settings: dict[str, Any], priors: dict[str, Any] | None = None) -> InversionResult:
        start = time.perf_counter()
        priors = priors or {}
        opt = settings.get("optimizer", {})
        max_iter = int(opt.get("max_iterations", 18))
        step = float(opt.get("step_size", 0.18))
        beta = float(opt.get("beta_initial_ratio", 1.5))
        beta_cooling = float(opt.get("beta_cooling_factor", 0.8))
        target = float(opt.get("target_misfit", 1.0))
        tol = float(opt.get("relative_model_change_tolerance", 0.01))
        y = apparent_resistivity_to_log_data(survey.measurements)
        w = build_data_weights(survey.measurements)
        G = self.build_sensitivity_matrix(survey, mesh)
        if "initial_model" in priors:
            m = np.asarray(priors["initial_model"], dtype=float).copy()
        else:
            m = np.full(mesh.n_cells, float(np.nanmedian(y)))
        ref = np.asarray(priors.get("reference_model", np.full(mesh.n_cells, float(np.nanmedian(y)))), dtype=float)
        reg_weights = np.asarray(priors.get("regularization_weights", np.ones(mesh.n_cells)), dtype=float)
        soft_weight = np.asarray(priors.get("borehole_soft_weight", np.zeros(mesh.n_cells)), dtype=float)
        hard_mask = np.asarray(priors.get("hard_constraint_mask", np.zeros(mesh.n_cells, dtype=bool)), dtype=bool)
        hard_bounds = priors.get("hard_log_bounds")
        rows = []
        converged = False
        previous_phi = np.inf
        for it in range(1, max_iter + 1):
            pred = G @ m
            r = pred - y
            wr = w * r
            phi_data = 0.5 * float(np.dot(wr, wr)) / max(len(y), 1)
            dm = m - ref
            phi_reg = 0.5 * float(np.mean(reg_weights * dm * dm))
            phi_bh = 0.5 * float(np.mean(soft_weight * dm * dm))
            phi = phi_data + beta * phi_reg + phi_bh
            grad = G.T @ ((w * w) * r) / max(len(y), 1)
            grad += beta * reg_weights * dm / max(mesh.n_cells, 1)
            grad += soft_weight * dm / max(mesh.n_cells, 1)
            grad_norm = np.linalg.norm(grad) + 1e-12
            candidate = m - step * grad / grad_norm * max(np.std(m), 0.15)
            if hard_bounds is not None and hard_mask.any():
                low, high = hard_bounds
                candidate[hard_mask] = np.clip(candidate[hard_mask], low[hard_mask], high[hard_mask])
            rel_change = float(np.linalg.norm(candidate - m) / (np.linalg.norm(m) + 1e-12))
            m = candidate
            rows.append(
                {
                    "iteration": it,
                    "phi_total": phi,
                    "phi_data": phi_data,
                    "phi_regularization": phi_reg,
                    "phi_borehole": phi_bh,
                    "phi_cross_gradient": float(priors.get("phi_cross_gradient", 0.0)),
                    "phi_insar_prior": float(priors.get("phi_insar_prior", 0.0)),
                    "phi_geological_continuity": float(priors.get("phi_geological_continuity", 0.0)),
                    "beta": beta,
                    "lambda_bh": float(priors.get("lambda_bh", 0.0)),
                    "lambda_cg": float(priors.get("lambda_cg", 0.0)),
                    "lambda_insar": float(priors.get("lambda_insar", 0.0)),
                    "relative_model_change": rel_change,
                    "relative_latent_change": float(priors.get("relative_latent_change", 0.0)),
                    "normalized_data_misfit": phi_data,
                    "runtime_seconds": time.perf_counter() - start,
                }
            )
            if phi_data <= target and rel_change <= tol and it >= 2:
                converged = True
                break
            if phi > previous_phi * 1.25:
                step *= 0.6
            previous_phi = phi
            if it % int(opt.get("beta_cooling_rate", 2)) == 0:
                beta *= beta_cooling
        pred = G @ m
        residual = pred - y
        mesh_df = mesh.to_dataframe()
        mesh_df["log_resistivity"] = m
        mesh_df["resistivity_ohm_m"] = log_model_to_resistivity(m)
        return InversionResult(
            model_log_resistivity=m,
            resistivity_ohm_m=log_model_to_resistivity(m),
            predicted_log_data=pred,
            observed_log_data=y,
            residual=residual,
            convergence=pd.DataFrame(rows),
            mesh_dataframe=mesh_df,
            backend_name=self.backend_name,
            converged=converged,
            message="轻量 DC 核函数反演完成。" if converged else "达到最大迭代或未达到预设收敛条件，已输出当前最优结果。",
            extras={"sensitivity_matrix_shape": G.shape},
        )


def green_distance(electrode: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist = np.linalg.norm(centers - electrode[None, :], axis=1)
    return 1.0 / np.maximum(dist, 1.0) ** 1.15

