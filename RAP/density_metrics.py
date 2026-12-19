"""Offline single-agent position density metrics; independent of RiskField.

The Gaussian mixture is a density in m^-2, not a footprint collision score.
HDRs normalize mass inside the finite grid. Grid NLL uses the raw density at
the GT cell centre. All GT points, including out-of-grid points, are counted.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr


METRICS = ("hdr_recall_5pct", "hdr_recall_10pct", "hdr_recall_20pct",
           "grid_nll", "area_at_95_recall")


@dataclass(frozen=True)
class DensityConfig:
    protocol: str = "rap_position_density_v1"
    grid_min_m: float = -25.
    grid_max_m: float = 25.
    resolution_m: float = .5
    sigma_base_m: float = 1.
    sigma_growth_m_per_s: float = .1
    density_floor_per_m2: float = 1e-12
    hdr_mass_fractions: tuple = (.05, .1, .2)
    area_recall_target: float = .95
    area_search_step: float = .001
    area_search_max: float = .2
    batch_positions: int = 256

    def __post_init__(self):
        numbers = [self.grid_min_m, self.grid_max_m, self.resolution_m,
                   self.sigma_base_m, self.sigma_growth_m_per_s,
                   self.density_floor_per_m2, self.area_recall_target,
                   self.area_search_step, self.area_search_max]
        if (not np.isfinite(numbers).all() or self.protocol != "rap_position_density_v1"
                or self.grid_max_m <= self.grid_min_m or self.resolution_m <= 0
                or self.sigma_base_m <= 0 or self.sigma_growth_m_per_s < 0
                or not 0 < self.density_floor_per_m2 < 1
                or self.area_recall_target != .95
                or not 0 < self.area_search_step <= self.area_search_max <= 1
                or tuple(self.hdr_mass_fractions) != (.05, .1, .2)
                or type(self.batch_positions) is not int or self.batch_positions < 1):
            raise ValueError("Invalid density evaluation configuration")
        for length, step in ((self.grid_max_m-self.grid_min_m, self.resolution_m),
                             (self.area_search_max, self.area_search_step)):
            if not np.isclose(length/step, round(length/step), rtol=0, atol=1e-8):
                raise ValueError("Grid and area search must contain whole steps")

    @property
    def axis(self):
        n = round((self.grid_max_m-self.grid_min_m)/self.resolution_m)
        return self.grid_min_m + (np.arange(n)+.5)*self.resolution_m

    @property
    def cells(self):
        return len(self.axis)**2


def grid_density(centres, probabilities, sigma, config):
    """Evaluate [B,K,2] means at cell centres; no truth is accepted here."""
    axis = config.axis
    delta = (axis[None, None, :, None]-centres[:, :, None, :])/sigma[:, None, None, None]
    kernels = np.exp(-.5*delta**2)
    # Separable kernels avoid constructing a B x K x H x W array.
    density = np.einsum("bk,bky,bkx->byx", probabilities,
                        kernels[..., 1], kernels[..., 0], optimize=False)
    return density/(2*np.pi*sigma[:, None, None]**2)


def score_maps(density, truth, config):
    """Exact stable-order HDR membership and rank, without sorting every map.

    A GT cell belongs to a mass-q HDR iff mass strictly preceding its stable
    descending rank is below q times total mass. The crossing cell is included.
    """
    flat = density.reshape(len(truth), -1)
    n = len(config.axis)
    inside = ((truth >= config.grid_min_m) & (truth < config.grid_max_m)).all(1)
    ij = np.floor((truth-config.grid_min_m)/config.resolution_m).astype(np.int64)
    ij = np.clip(ij, 0, n-1)
    index = ij[:, 1]*n+ij[:, 0]
    gt_density = flat[np.arange(len(truth)), index]
    preceding = ((flat > gt_density[:, None]) |
                 ((flat == gt_density[:, None]) &
                  (np.arange(config.cells)[None, :] < index[:, None])))
    rank = preceding.sum(1)+1
    total = flat.sum(1)
    mass_before = np.sum(flat, axis=1, where=preceding)
    usable = inside & (gt_density > 0) & (total > 0)
    hdr = ((mass_before[:, None] < total[:, None]*np.asarray(config.hdr_mass_fractions))
           & usable[:, None])
    rank = np.where(usable, rank, config.cells+1)
    nll = -np.log(np.maximum(np.where(inside, gt_density, 0), config.density_floor_per_m2))
    return {"hdr_hit": hdr, "rank": rank.astype(np.int32), "nll": nll,
            "gt_in_grid": inside, "grid_mass_quadrature": total*config.resolution_m**2}


def evaluate_density(trajectories, probabilities, truth, offsets_s, config, progress=None):
    """Return per-window/time diagnostics; labels are used only after rasterizing."""
    paths = np.asarray(trajectories, np.float64)
    p = np.asarray(probabilities, np.float64)
    truth, times = np.asarray(truth, np.float64), np.asarray(offsets_s, np.float64)
    if (paths.ndim != 4 or paths.shape[-1] != 2 or paths.shape[1] < 1
            or paths.shape[0] < 1 or truth.shape != (paths.shape[0], paths.shape[2], 2)
            or p.shape != paths.shape[:2] or times.shape != (paths.shape[2],)
            or not all(np.isfinite(v).all() for v in (paths, p, truth, times))
            or np.any(p < 0) or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
            or np.any(times <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError("Malformed position-density inputs")
    # Float32 archived probabilities can sum to 1 +/- 1e-7. Normalize only this
    # roundoff, preserving mode ratios, argmax and temperature one.
    p = p/p.sum(1, keepdims=True)
    n, k, t, _ = paths.shape
    centres = paths.transpose(0, 2, 1, 3).reshape(n*t, k, 2)
    weights = np.repeat(p, t, axis=0)
    sigmas = np.tile(config.sigma_base_m+config.sigma_growth_m_per_s*times, n)
    labels = truth.reshape(-1, 2)
    output = {"hdr_hit": np.empty((n*t, 3), bool), "rank": np.empty(n*t, np.int32),
              "nll": np.empty(n*t), "gt_in_grid": np.empty(n*t, bool),
              "grid_mass_quadrature": np.empty(n*t), "outside_mass": np.empty(n*t)}
    for start in range(0, n*t, config.batch_positions):
        stop = min(start+config.batch_positions, n*t)
        c, w, s = centres[start:stop], weights[start:stop], sigmas[start:stop]
        maps = grid_density(c, w, s, config)
        scores = score_maps(maps, labels[start:stop], config)
        for key, value in scores.items():
            output[key][start:stop] = value
        axis_mass = (ndtr((config.grid_max_m-c)/s[:, None, None])-
                     ndtr((config.grid_min_m-c)/s[:, None, None]))
        output["outside_mass"][start:stop] = np.clip(1-np.sum(w*np.prod(axis_mass, axis=-1), axis=1), 0, 1)
        if progress and (start == 0 or stop == n*t or start//50000 != stop//50000):
            progress(stop, n*t)
    return {key: value.reshape((n, t)+value.shape[1:]) for key, value in output.items()}


def summarize(scores, config, mask=None):
    chosen = {k: v if mask is None else v[mask] for k, v in scores.items()}
    count = chosen["nll"].size
    if count == 0:
        raise ValueError("Empty metric population")
    hits = chosen["hdr_hit"].reshape(-1, 3).mean(0)
    ranks = np.sort(chosen["rank"].ravel())
    threshold_rank = int(ranks[math.ceil(config.area_recall_target*count)-1])
    fractions = np.arange(1, round(config.area_search_max/config.area_search_step)+1)*config.area_search_step
    requested_cells = fractions*config.cells
    # E.g. 0.018*10000 can be 180.00000000000003. Avoid accidentally
    # selecting an extra cell at an exactly integral search boundary.
    nearest = np.rint(requested_cells)
    requested_cells = np.where(np.isclose(requested_cells, nearest, rtol=0, atol=1e-9),
                               nearest, requested_cells)
    selected_cells = np.ceil(requested_cells).astype(int)
    qualifies = np.flatnonzero(selected_cells >= threshold_rank)
    area = float(fractions[qualifies[0]]) if len(qualifies) else None
    rank_limit = int(selected_cells[qualifies[0]]) if len(qualifies) else int(selected_cells[-1])
    return {**dict(zip(METRICS[:3], map(float, hits))),
            "grid_nll": float(chosen["nll"].mean()), "area_at_95_recall": area,
            "area_at_95_recall_m2": None if area is None else rank_limit*config.resolution_m**2,
            "area_reached": area is not None,
            "recall_at_reported_or_max_area": float(np.mean(ranks <= rank_limit)),
            "num_positions": int(count), "gt_out_of_grid_count": int((~chosen["gt_in_grid"]).sum()),
            "mean_outside_probability_mass": float(chosen["outside_mass"].mean()),
            "mean_grid_mass_quadrature": float(chosen["grid_mass_quadrature"].mean())}
