from __future__ import annotations

import numpy as np
from scipy import sparse

from src.tomography.models import TomographyGrid, TomographySurvey


def build_straight_ray_matrix(
    grid: TomographyGrid,
    survey: TomographySurvey,
    oversampling: float = 3.0,
) -> sparse.csr_matrix:
    """Build an approximate path-length matrix using midpoint ray sampling."""
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    x_edges = grid.x_edges
    z_edges = grid.z_edges
    nz, nx = grid.shape
    min_step = max(min(grid.dx, grid.dz) / max(float(oversampling), 1.0), 0.5)

    for ray_id, (src_i, rec_i) in enumerate(zip(survey.source_index, survey.receiver_index)):
        start = survey.source_profile[int(src_i)]
        end = survey.receiver_profile[int(rec_i)]
        vector = end - start
        ray_len = float(np.linalg.norm(vector))
        if ray_len <= 0:
            continue
        n_segments = max(int(np.ceil(ray_len / min_step)), 1)
        seg_len = ray_len / n_segments
        t = (np.arange(n_segments, dtype=float) + 0.5) / n_segments
        samples = start[None, :] + t[:, None] * vector[None, :]
        xi = np.searchsorted(x_edges, samples[:, 0], side="right") - 1
        zi = np.searchsorted(z_edges, samples[:, 1], side="right") - 1
        valid = (xi >= 0) & (xi < nx) & (zi >= 0) & (zi < nz)
        if not np.any(valid):
            continue
        flat = zi[valid] * nx + xi[valid]
        unique, counts = np.unique(flat, return_counts=True)
        rows.extend([ray_id] * len(unique))
        cols.extend(unique.astype(int).tolist())
        data.extend((counts * seg_len).astype(float).tolist())
    return sparse.coo_matrix((data, (rows, cols)), shape=(survey.n_data, grid.n_cells)).tocsr()


def cell_coverage(ray_matrix: sparse.csr_matrix) -> np.ndarray:
    """Return normalized path coverage for every grid cell."""
    coverage = np.asarray(ray_matrix.sum(axis=0)).ravel()
    max_val = float(np.nanmax(coverage)) if coverage.size else 0.0
    return coverage / max(max_val, 1e-12)
