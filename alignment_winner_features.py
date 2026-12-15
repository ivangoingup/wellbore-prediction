"""Признаки PF и аналитических XY-соседей в стиле победителя для моделей выравнивания.

Реализация XY адаптирована к :class:`AlignmentExample` из файла
``seq_NN_geo_prior.py`` решения ROGII, занявшего первое место и опубликованного
под лицензией Apache-2.0. Сохранены ключевые условия:

* суффиксную опору дают только обучающие скважины с целевыми значениями;
* обучающий запрос исключает собственный суффикс, но видимый префикс безопасен;
* валидационные и тестовые скважины используют только внешнюю/полную обучающую опору;
* локальная величина ``dS = a*dX + b*dY`` оценивается устойчивым регуляризованным
  WLS с анизотропной точечной метрикой;
* ``dTVT = dS - dZ`` подаётся нейросети вместе с накопленным prior TVT и
  расстоянием до кандидата.

Адаптер PF намеренно работает без нейросетевого управления. Поэтому его
апостериорное распределение доступно *до* ConvNeXt и добавляется двумя каналами
изображения: логарифмически масштабированным двумерным апостериорным
распределением и ``abs(candidate_TVT - PF_TVT)``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    AlignmentExample,
    _fixed_bin_indices,
    _prediction_start,
    load_alignment_example,
    save_alignment_example,
)
from alignment_particle_filter import (
    PF_PROFILES,
    ParticleFilterConfig,
    ParticleFilterResult,
    TransitionPrior,
    fit_transition_prior_from_cache,
    particle_profile_ensemble,
)


PF_ALIGNMENT_CHANNELS: tuple[str, ...] = (
    "pf_posterior_log_density",
    "abs_candidate_minus_pf_tvt",
)

XY_ALIGNMENT_CHANNELS: tuple[str, ...] = (
    "xy_predicted_tvt_delta",
    "xy_predicted_tvt_relative",
    "abs_candidate_minus_xy_tvt",
)

FEATURE_FAMILY_CHANNELS: dict[str, tuple[str, ...]] = {
    "default": ALIGNMENT_CHANNELS,
    "pf": ALIGNMENT_CHANNELS + PF_ALIGNMENT_CHANNELS,
    "xy": ALIGNMENT_CHANNELS + XY_ALIGNMENT_CHANNELS,
    "xy_pf": ALIGNMENT_CHANNELS + XY_ALIGNMENT_CHANNELS + PF_ALIGNMENT_CHANNELS,
}

XY_QUALITY_COLUMNS: tuple[str, ...] = (
    "xy_mean_neighbor_distance_ft",
    "xy_p10_neighbor_distance_ft",
    "xy_mean_prefix_weight_ratio",
    "xy_mean_radial_extrapolation",
    "xy_mean_path_misalignment",
)

WINNER_FEATURE_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class WinnerFeatureConfig:
    """Зафиксированные значения активного XY-рецепта 0803 победителя.

    Стандартные вычислительные параметры PF соответствуют разнообразному профилю
    FFBSi этого проекта, а не значительно большему Numba-кэшу победителя со 128
    инициализациями. Их намеренно можно настраивать через CLI обучения.
    """

    neighbor_wells: int = 12
    point_neighbors: int = 112
    idw_power: float = 2.0
    anisotropy_angle_deg: float = 50.0
    anisotropy_ratio: float = 1.3
    train_bin_size: int = 64
    query_bin_size: int = 32
    prefix_bin_size: int = 32
    prefix_support_rows: int = 512
    filter_ds_threshold: float = 0.15
    normalize_wls_dxy: bool = True
    wls_ridge_fraction: float = 0.01
    wls_min_eigenvalue_ratio: float = 0.05
    wls_max_gradient: float = 0.25
    wls_robust_mode: str = "tukey"
    wls_robust_scale: float = 0.10
    wls_robust_iterations: int = 1
    max_support_points: int = 12000
    distance_epsilon: float = 1e-6
    xy_delta_scale_ft: float = 5.0
    pf_profiles: tuple[str, ...] = ("stable", "stable", "recovery", "recovery")
    pf_particles: int = 384
    pf_trajectories: int = 48
    pf_block_bins: int = 2
    seed: int = 42

    def validate(self) -> None:
        positive_ints = {
            "neighbor_wells": self.neighbor_wells,
            "point_neighbors": self.point_neighbors,
            "train_bin_size": self.train_bin_size,
            "query_bin_size": self.query_bin_size,
            "prefix_bin_size": self.prefix_bin_size,
            "pf_particles": self.pf_particles,
            "pf_trajectories": self.pf_trajectories,
            "pf_block_bins": self.pf_block_bins,
        }
        bad = [name for name, value in positive_ints.items() if int(value) <= 0]
        if bad:
            raise ValueError(f"winner feature config must be positive: {bad}")
        if self.anisotropy_ratio <= 0 or self.idw_power <= 0:
            raise ValueError("anisotropy_ratio and idw_power must be positive")
        if self.wls_robust_mode not in {"none", "huber", "tukey"}:
            raise ValueError(f"unknown robust WLS mode: {self.wls_robust_mode}")
        unknown = sorted(set(self.pf_profiles) - set(PF_PROFILES))
        if unknown:
            raise ValueError(f"unknown PF profiles: {unknown}")


@dataclass(frozen=True)
class XYWell:
    well_id: str
    md: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    tvt: np.ndarray | None
    tvt_input: np.ndarray
    suffix_start: int
    centroid_x: float
    centroid_y: float

    @property
    def surface(self) -> np.ndarray:
        if self.tvt is None:
            raise ValueError(f"{self.well_id}: target TVT is required for suffix support")
        return self.tvt + self.z

    @property
    def anchor_index(self) -> int:
        return self.suffix_start - 1

    @property
    def surface_anchor(self) -> float:
        return float(self.tvt_input[self.anchor_index] + self.z[self.anchor_index])


@dataclass(frozen=True)
class XYSupport:
    xy: np.ndarray
    equations: np.ndarray
    path_dxy: np.ndarray
    is_query_prefix: np.ndarray


@dataclass(frozen=True)
class XYNeighborResult:
    surface_relative: np.ndarray
    neighbor_spread_ft: np.ndarray
    neighbor_ds_spread_ft: np.ndarray
    radial_extrapolation: np.ndarray
    neighbor_distance_ft: np.ndarray
    path_alignment: np.ndarray
    prefix_weight_ratio: np.ndarray


def channels_for_family(family: str) -> tuple[str, ...]:
    try:
        return FEATURE_FAMILY_CHANNELS[str(family)]
    except KeyError as exc:
        raise ValueError(
            f"unknown feature family {family!r}; choose {sorted(FEATURE_FAMILY_CHANNELS)}"
        ) from exc


def family_from_channels(channels: Sequence[str]) -> str | None:
    values = tuple(channels)
    for family, schema in FEATURE_FAMILY_CHANNELS.items():
        if values == schema:
            return family
    return None


def channel_names_for_example(example: AlignmentExample) -> tuple[str, ...] | None:
    stored = example.calibration_metadata.get("alignment_channels")
    if isinstance(stored, list) and len(stored) == example.image.shape[0]:
        return tuple(str(value) for value in stored)
    if example.image.shape[0] == len(ALIGNMENT_CHANNELS):
        return ALIGNMENT_CHANNELS
    return None


def _xy_well_from_frame(frame: pd.DataFrame, well_id: str) -> XYWell:
    horizontal = frame.sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT_input"}
    if missing := required - set(horizontal.columns):
        raise ValueError(f"{well_id}: horizontal dataframe missing {sorted(missing)}")
    suffix_start = _prediction_start(horizontal) + 1
    tvt_input = horizontal["TVT_input"].to_numpy(dtype=np.float32, copy=True)
    if suffix_start >= len(horizontal):
        raise ValueError(f"{well_id}: horizontal well has no target suffix")
    missing_suffix = ~np.isfinite(tvt_input)
    if missing_suffix[:suffix_start].any() or not missing_suffix[suffix_start:].all():
        raise ValueError(f"{well_id}: TVT_input must have one contiguous missing suffix")
    tvt = None
    if "TVT" in horizontal and horizontal["TVT"].notna().all():
        tvt = horizontal["TVT"].to_numpy(dtype=np.float32, copy=True)
    return XYWell(
        well_id=str(well_id),
        md=horizontal["MD"].to_numpy(dtype=np.float32, copy=True),
        x=horizontal["X"].to_numpy(dtype=np.float32, copy=True),
        y=horizontal["Y"].to_numpy(dtype=np.float32, copy=True),
        z=horizontal["Z"].to_numpy(dtype=np.float32, copy=True),
        tvt=tvt,
        tvt_input=tvt_input,
        suffix_start=int(suffix_start),
        centroid_x=float(horizontal["X"].mean()),
        centroid_y=float(horizontal["Y"].mean()),
    )


def load_xy_well(data_dir: str | Path, well_id: str) -> XYWell:
    path = Path(data_dir) / f"{well_id}__horizontal_well.csv"
    return _xy_well_from_frame(pd.read_csv(path), well_id)


def _mean_bins(values: np.ndarray, valid: np.ndarray, bin_size: int) -> np.ndarray:
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        return np.empty((0, values.shape[1]), dtype=np.float32)
    bin_ids = valid_indices // int(bin_size)
    count = np.bincount(bin_ids).astype(np.float64)
    output = np.zeros((len(count), values.shape[1]), dtype=np.float64)
    for column in range(values.shape[1]):
        output[:, column] = np.bincount(
            bin_ids, weights=values[valid_indices, column], minlength=len(count)
        )
    keep = count > 0
    output[keep] /= count[keep, None]
    return output[keep].astype(np.float32)


def _empty_support() -> XYSupport:
    return XYSupport(
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 5), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty(0, dtype=bool),
    )


def _build_support(
    well: XYWell,
    row_mask: np.ndarray,
    surface: np.ndarray,
    bin_size: int,
    config: WinnerFeatureConfig,
    *,
    is_query_prefix: bool,
) -> XYSupport:
    surface = np.asarray(surface, dtype=np.float32)
    ds = np.full(len(surface), np.nan, dtype=np.float32)
    dx = np.full(len(surface), np.nan, dtype=np.float32)
    dy = np.full(len(surface), np.nan, dtype=np.float32)
    ds[1:] = np.diff(surface)
    dx[1:] = np.diff(well.x)
    dy[1:] = np.diff(well.y)
    denominator = dx * dx + dy * dy
    step = np.sqrt(denominator)
    path_dx = np.full_like(dx, np.nan)
    path_dy = np.full_like(dy, np.nan)
    np.divide(dx, step, out=path_dx, where=denominator > 1e-10)
    np.divide(dy, step, out=path_dy, where=denominator > 1e-10)
    gradient_x = np.full_like(ds, np.nan)
    gradient_y = np.full_like(ds, np.nan)
    np.divide(ds * dx, denominator, out=gradient_x, where=denominator > 1e-10)
    np.divide(ds * dy, denominator, out=gradient_y, where=denominator > 1e-10)

    if config.normalize_wls_dxy:
        equation_dx, equation_dy = path_dx, path_dy
        equation_ds = np.full_like(ds, np.nan)
        np.divide(ds, step, out=equation_ds, where=denominator > 1e-10)
    else:
        equation_dx, equation_dy, equation_ds = dx, dy, ds
    valid = (
        row_mask
        & np.r_[False, np.ones(len(surface) - 1, dtype=bool)]
        & np.isfinite(well.x)
        & np.isfinite(well.y)
        & np.isfinite(surface)
        & np.isfinite(gradient_x)
        & np.isfinite(gradient_y)
        & (denominator > 1e-10)
    )
    if config.filter_ds_threshold > 0:
        valid &= np.abs(ds) <= float(config.filter_ds_threshold)
    values = np.column_stack(
        [
            well.x,
            well.y,
            equation_dx,
            equation_dy,
            equation_ds,
            gradient_x,
            gradient_y,
            path_dx,
            path_dy,
        ]
    ).astype(np.float32)
    merged = _mean_bins(values, valid, bin_size)
    if not len(merged):
        return _empty_support()
    return XYSupport(
        xy=merged[:, :2],
        equations=merged[:, 2:7],
        path_dxy=merged[:, 7:9],
        is_query_prefix=np.full(len(merged), is_query_prefix, dtype=bool),
    )


def _suffix_support(well: XYWell, config: WinnerFeatureConfig) -> XYSupport:
    mask = np.zeros(len(well.md), dtype=bool)
    mask[well.suffix_start :] = True
    return _build_support(
        well,
        mask,
        well.surface,
        config.train_bin_size,
        config,
        is_query_prefix=False,
    )


def _prefix_support(well: XYWell, config: WinnerFeatureConfig) -> XYSupport:
    if config.prefix_support_rows <= 0:
        return _empty_support()
    mask = np.zeros(len(well.md), dtype=bool)
    start = max(0, well.suffix_start - config.prefix_support_rows)
    mask[start : well.suffix_start] = True
    return _build_support(
        well,
        mask,
        well.tvt_input + well.z,
        config.prefix_bin_size,
        config,
        is_query_prefix=True,
    )


def _anisotropic_xy(xy: np.ndarray, config: WinnerFeatureConfig) -> np.ndarray:
    theta = math.radians(float(config.anisotropy_angle_deg))
    cosine, sine = math.cos(theta), math.sin(theta)
    values = np.asarray(xy, dtype=np.float64)
    along = values[:, 0] * cosine + values[:, 1] * sine
    across = -values[:, 0] * sine + values[:, 1] * cosine
    return np.column_stack([along / float(config.anisotropy_ratio), across])


def _robust_factor(residual: np.ndarray, config: WinnerFeatureConfig) -> np.ndarray:
    scale = float(config.wls_robust_scale)
    if scale <= 0 or config.wls_robust_mode == "none":
        return np.ones_like(residual, dtype=np.float64)
    absolute = np.abs(residual)
    if config.wls_robust_mode == "huber":
        return np.minimum(1.0, scale / np.maximum(absolute, 1e-12))
    u = absolute / scale
    factor = np.zeros_like(residual, dtype=np.float64)
    keep = u < 1.0
    factor[keep] = np.square(1.0 - np.square(u[keep]))
    return factor


def _solve_wls_once(
    weights: np.ndarray,
    dxy: np.ndarray,
    ds: np.ndarray,
    fallback_gradient: np.ndarray,
    config: WinnerFeatureConfig,
) -> np.ndarray:
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
    fallback = (fallback_gradient * weights[:, :, None]).sum(axis=1)
    a00 = (weights * dxy[:, :, 0] ** 2).sum(axis=1)
    a01 = (weights * dxy[:, :, 0] * dxy[:, :, 1]).sum(axis=1)
    a11 = (weights * dxy[:, :, 1] ** 2).sum(axis=1)
    b0 = (weights * dxy[:, :, 0] * ds).sum(axis=1)
    b1 = (weights * dxy[:, :, 1] * ds).sum(axis=1)
    trace = a00 + a11
    ridge = np.maximum(trace * float(config.wls_ridge_fraction), 1e-12)
    m00, m11 = a00 + ridge, a11 + ridge
    determinant = m00 * m11 - a01 * a01
    beta = fallback.copy()
    solvable = (trace > 1e-12) & (np.abs(determinant) > 1e-18)
    beta[solvable, 0] = (
        m11[solvable] * b0[solvable] - a01[solvable] * b1[solvable]
    ) / determinant[solvable]
    beta[solvable, 1] = (
        -a01[solvable] * b0[solvable] + m00[solvable] * b1[solvable]
    ) / determinant[solvable]
    discriminant = np.sqrt(np.maximum((a00 - a11) ** 2 + 4.0 * a01**2, 0.0))
    eigen_max = 0.5 * (trace + discriminant)
    eigen_min = 0.5 * (trace - discriminant)
    eigen_ratio = eigen_min / np.maximum(eigen_max, 1e-12)
    gradient_ok = np.max(np.abs(beta), axis=1) <= float(config.wls_max_gradient)
    use_wls = (
        solvable
        & (eigen_ratio >= float(config.wls_min_eigenvalue_ratio))
        & gradient_ok
    )
    beta[~use_wls] = fallback[~use_wls]
    return beta


def _solve_wls(
    weights: np.ndarray,
    equations: np.ndarray,
    config: WinnerFeatureConfig,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    dxy = equations[:, :, :2].astype(np.float64, copy=False)
    ds = equations[:, :, 2].astype(np.float64, copy=False)
    fallback = equations[:, :, 3:5].astype(np.float64, copy=False)
    base = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
    beta = _solve_wls_once(base, dxy, ds, fallback, config)
    for _ in range(int(config.wls_robust_iterations)):
        if config.wls_robust_mode == "none" or config.wls_robust_scale <= 0:
            break
        predicted = beta[:, None, 0] * dxy[:, :, 0] + beta[:, None, 1] * dxy[:, :, 1]
        robust = base * _robust_factor(ds - predicted, config)
        empty = robust.sum(axis=1) <= 1e-300
        robust[empty] = base[empty]
        beta = _solve_wls_once(robust, dxy, ds, fallback, config)
    return beta.astype(np.float32)


def _query_bins(well: XYWell, config: WinnerFeatureConfig):
    raw_indices = np.arange(well.suffix_start, len(well.md), dtype=np.int64)
    relative = raw_indices - well.suffix_start
    bin_ids = relative // int(config.query_bin_size)
    count = np.bincount(bin_ids).astype(np.float64)
    mean_x = np.bincount(bin_ids, weights=well.x[raw_indices]) / count
    mean_y = np.bincount(bin_ids, weights=well.y[raw_indices]) / count
    position = np.bincount(bin_ids, weights=raw_indices) / count
    previous = raw_indices - 1
    dx = np.bincount(bin_ids, weights=well.x[raw_indices] - well.x[previous]) / count
    dy = np.bincount(bin_ids, weights=well.y[raw_indices] - well.y[previous]) / count
    return (
        np.column_stack([mean_x, mean_y]).astype(np.float32),
        position.astype(np.float32),
        raw_indices,
        np.column_stack([dx, dy]).astype(np.float32),
    )


def _upsample(raw_indices: np.ndarray, positions: np.ndarray, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim == 1:
        return np.interp(raw_indices, positions, values).astype(np.float32)
    output = np.empty((len(raw_indices), values.shape[1]), dtype=np.float32)
    for column in range(values.shape[1]):
        output[:, column] = np.interp(raw_indices, positions, values[:, column])
    return output


def _concatenate_support(
    supports: Sequence[XYSupport],
    query_xy: np.ndarray,
    config: WinnerFeatureConfig,
) -> XYSupport:
    active = [support for support in supports if len(support.xy)]
    if not active:
        raise ValueError("XY prior has no suffix or visible-prefix support points")
    combined = XYSupport(
        xy=np.vstack([support.xy for support in active]),
        equations=np.vstack([support.equations for support in active]),
        path_dxy=np.vstack([support.path_dxy for support in active]),
        is_query_prefix=np.concatenate([support.is_query_prefix for support in active]),
    )
    if 0 < config.max_support_points < len(combined.xy):
        tree = cKDTree(query_xy.astype(np.float64))
        distance, _ = tree.query(combined.xy.astype(np.float64), k=1, workers=-1)
        keep = np.argpartition(distance, config.max_support_points - 1)[
            : config.max_support_points
        ]
        keep.sort()
        combined = XYSupport(
            combined.xy[keep],
            combined.equations[keep],
            combined.path_dxy[keep],
            combined.is_query_prefix[keep],
        )
    return combined


def _predict_gradients(
    support: XYSupport,
    query_xy: np.ndarray,
    query_dxy: np.ndarray,
    config: WinnerFeatureConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    k = min(int(config.point_neighbors), len(support.xy))
    tree = cKDTree(_anisotropic_xy(support.xy, config))
    distance, indices = tree.query(_anisotropic_xy(query_xy, config), k=k, workers=-1)
    if k == 1:
        distance, indices = distance[:, None], indices[:, None]
    weights = 1.0 / np.maximum(distance, config.distance_epsilon) ** config.idw_power
    weights[distance <= config.distance_epsilon] = 1e18
    weights /= weights.sum(axis=1, keepdims=True)
    neighbor_xy = support.xy[indices].astype(np.float64)
    equations = support.equations[indices].astype(np.float64)
    neighbor_gradient = equations[:, :, 3:5]
    gradient = _solve_wls(weights, equations, config)
    mean_xy = (weights[:, :, None] * neighbor_xy).sum(axis=1)
    offset = query_xy[:, None, :] - neighbor_xy
    neighbor_distance = np.sqrt((weights * np.sum(offset**2, axis=2)).sum(axis=1))
    centered = neighbor_xy - mean_xy[:, None, :]
    neighbor_spread = np.sqrt(
        np.maximum((weights * np.sum(centered**2, axis=2)).sum(axis=1), 0.0)
    )
    center_distance = np.linalg.norm(query_xy - mean_xy, axis=1)
    radial = center_distance / np.maximum(neighbor_spread, config.distance_epsilon)
    neighbor_path = support.path_dxy[indices].astype(np.float64)
    dot = np.sum(neighbor_path * query_dxy[:, None, :], axis=2)
    norm = np.linalg.norm(neighbor_path, axis=2)
    norm *= np.linalg.norm(query_dxy, axis=1)[:, None]
    cosine = np.abs(dot) / np.maximum(norm, config.distance_epsilon)
    alignment = (weights * np.clip(cosine, 0.0, 1.0)).sum(axis=1)
    implied_ds = (
        neighbor_gradient[:, :, 0] * query_dxy[:, None, 0]
        + neighbor_gradient[:, :, 1] * query_dxy[:, None, 1]
    )
    mean_ds = (weights * implied_ds).sum(axis=1)
    ds_spread = np.sqrt(
        np.maximum((weights * (implied_ds - mean_ds[:, None]) ** 2).sum(axis=1), 0.0)
    )
    prefix_ratio = (weights * support.is_query_prefix[indices]).sum(axis=1)
    return gradient, {
        "neighbor_spread_ft": neighbor_spread.astype(np.float32),
        "neighbor_ds_spread_ft": ds_spread.astype(np.float32),
        "radial_extrapolation": radial.astype(np.float32),
        "neighbor_distance_ft": neighbor_distance.astype(np.float32),
        "path_alignment": alignment.astype(np.float32),
        "prefix_weight_ratio": prefix_ratio.astype(np.float32),
    }


class XYNeighborPriorModel:
    """Переиспользуемый индекс суффиксной опоры для безопасных по фолдам XY-прогнозов."""

    def __init__(
        self,
        wells: dict[str, XYWell],
        config: WinnerFeatureConfig | None = None,
    ):
        self.config = config or WinnerFeatureConfig()
        self.config.validate()
        self.wells = dict(wells)
        self.support = {well_id: _suffix_support(well, self.config) for well_id, well in wells.items()}

    @classmethod
    def from_data_dir(
        cls,
        data_dir: str | Path,
        well_ids: Iterable[str],
        config: WinnerFeatureConfig | None = None,
    ) -> "XYNeighborPriorModel":
        return cls(
            {str(well_id): load_xy_well(data_dir, str(well_id)) for well_id in well_ids},
            config,
        )

    def predict_frame(
        self,
        horizontal_df: pd.DataFrame,
        well_id: str,
        *,
        exclude_well_id: str | None = None,
    ) -> XYNeighborResult:
        query = _xy_well_from_frame(horizontal_df, well_id)
        return self.predict_well(query, exclude_well_id=exclude_well_id)

    def predict_well(
        self,
        query: XYWell,
        *,
        exclude_well_id: str | None = None,
    ) -> XYNeighborResult:
        length = len(query.md)
        arrays = [np.full(length, np.nan, dtype=np.float32) for _ in range(7)]
        surface_rel, neighbor_spread, ds_spread, radial, distance, alignment, prefix_ratio = arrays
        prefix_surface = query.tvt_input[: query.suffix_start] + query.z[: query.suffix_start]
        surface_rel[: query.suffix_start] = prefix_surface - query.surface_anchor
        for array in arrays[1:]:
            array[: query.suffix_start] = 0.0
        query_xy, positions, raw_indices, query_dxy = _query_bins(query, self.config)

        active_ids = [well_id for well_id in self.wells if well_id != exclude_well_id]
        if active_ids:
            centroids = np.asarray(
                [[self.wells[well_id].centroid_x, self.wells[well_id].centroid_y] for well_id in active_ids],
                dtype=np.float64,
            )
            k = min(self.config.neighbor_wells, len(active_ids))
            _, chosen = cKDTree(centroids).query(
                [[query.centroid_x, query.centroid_y]], k=k
            )
            chosen_ids = np.asarray(active_ids, dtype=str)[np.asarray(chosen).reshape(-1)]
            supports = [self.support[str(well_id)] for well_id in chosen_ids]
        else:
            supports = []
        supports.insert(0, _prefix_support(query, self.config))
        combined = _concatenate_support(supports, query_xy, self.config)
        bin_gradient, diagnostics = _predict_gradients(
            combined, query_xy, query_dxy, self.config
        )
        raw_gradient = _upsample(raw_indices, positions, bin_gradient)
        previous = raw_indices - 1
        ds = raw_gradient[:, 0] * (query.x[raw_indices] - query.x[previous])
        ds += raw_gradient[:, 1] * (query.y[raw_indices] - query.y[previous])
        surface_rel[raw_indices] = np.cumsum(ds, dtype=np.float64).astype(np.float32)
        targets = {
            "neighbor_spread_ft": neighbor_spread,
            "neighbor_ds_spread_ft": ds_spread,
            "radial_extrapolation": radial,
            "neighbor_distance_ft": distance,
            "path_alignment": alignment,
            "prefix_weight_ratio": prefix_ratio,
        }
        for name, destination in targets.items():
            destination[raw_indices] = _upsample(raw_indices, positions, diagnostics[name])
        return XYNeighborResult(*arrays)


def _binned_mean(
    values: np.ndarray,
    horizontal_df: pd.DataFrame,
    example: AlignmentExample,
    config: AlignmentConfig,
) -> np.ndarray:
    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True)
    bins = _fixed_bin_indices(len(horizontal), example.ps_index, config)
    output = np.full(config.horizontal_bins, np.nan, dtype=np.float32)
    for index, row_indices in enumerate(bins):
        valid = row_indices[row_indices >= 0]
        finite = np.asarray(values)[valid]
        finite = finite[np.isfinite(finite)]
        if len(finite):
            output[index] = np.float32(np.mean(finite))
    return output


def summarize_xy_quality(result: XYNeighborResult, suffix_start: int) -> dict[str, float]:
    target = slice(int(suffix_start), None)

    def finite(values: np.ndarray) -> np.ndarray:
        selected = np.asarray(values[target], dtype=float)
        return selected[np.isfinite(selected)]

    distance = finite(result.neighbor_distance_ft)
    prefix = finite(result.prefix_weight_ratio)
    radial = finite(result.radial_extrapolation)
    alignment = finite(result.path_alignment)
    return {
        "xy_mean_neighbor_distance_ft": float(np.mean(distance)) if len(distance) else math.inf,
        "xy_p10_neighbor_distance_ft": float(np.quantile(distance, 0.10)) if len(distance) else math.inf,
        "xy_mean_prefix_weight_ratio": float(np.mean(prefix)) if len(prefix) else 1.0,
        "xy_mean_radial_extrapolation": float(np.mean(radial)) if len(radial) else math.inf,
        "xy_mean_path_misalignment": float(1.0 - np.mean(alignment)) if len(alignment) else 1.0,
    }


def augment_with_xy_neighbor(
    example: AlignmentExample,
    horizontal_df: pd.DataFrame,
    result: XYNeighborResult,
    alignment_config: AlignmentConfig | None = None,
    feature_config: WinnerFeatureConfig | None = None,
) -> AlignmentExample:
    alignment_config = alignment_config or AlignmentConfig()
    feature_config = feature_config or WinnerFeatureConfig()
    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True)
    if len(result.surface_relative) != len(horizontal):
        raise ValueError("XY result length does not match horizontal dataframe")
    z = horizontal["Z"].to_numpy(dtype=float)
    z_relative = z - z[example.ps_index]
    tvt_relative_rows = result.surface_relative.astype(float) - z_relative
    tvt_relative = _binned_mean(tvt_relative_rows, horizontal, example, alignment_config)
    visible = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0]
        * alignment_config.tvt_radius_ft
    )
    visible_mask = example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
    tvt_relative[visible_mask] = visible[visible_mask]
    tvt_relative[example.ps_bin] = 0.0
    tvt_relative = np.nan_to_num(tvt_relative, nan=0.0)
    delta = np.zeros_like(tvt_relative)
    delta[1:] = np.diff(tvt_relative)
    grid = example.relative_tvt_grid.astype(float)
    radius = float(alignment_config.tvt_radius_ft)
    features = np.zeros(
        (len(XY_ALIGNMENT_CHANNELS), len(tvt_relative), len(grid)), dtype=np.float32
    )
    features[0] = np.clip(
        delta[:, None] / max(feature_config.xy_delta_scale_ft, 1e-6), -4.0, 4.0
    )
    features[1] = tvt_relative[:, None] / radius
    features[2] = np.abs(grid[None, :] - tvt_relative[:, None]) / radius
    features[:, ~example.bin_valid] = 0.0
    metadata = dict(example.calibration_metadata)
    metadata.update(summarize_xy_quality(result, example.ps_index + 1))
    previous_channels = channel_names_for_example(example) or tuple(
        f"channel_{index}" for index in range(example.image.shape[0])
    )
    metadata["alignment_channels"] = list(previous_channels + XY_ALIGNMENT_CHANNELS)
    metadata["xy_prior_formula"] = "delta_tvt=a*delta_x+b*delta_y-delta_z"
    metadata["xy_delta_scale_ft"] = float(feature_config.xy_delta_scale_ft)
    return replace(
        example,
        image=np.concatenate([example.image, features], axis=0),
        calibration_metadata=metadata,
    )


def augment_with_particle_posterior(
    example: AlignmentExample,
    particle: ParticleFilterResult,
    alignment_config: AlignmentConfig | None = None,
) -> AlignmentExample:
    alignment_config = alignment_config or AlignmentConfig()
    probability = np.asarray(particle.heatmap, dtype=np.float64)
    if probability.shape != example.target_distribution.shape:
        raise ValueError("PF posterior shape does not match alignment example")
    valid_rows = (
        example.bin_valid
        & example.bin_is_target
        & (probability.sum(axis=1) > 0)
    )
    probability[valid_rows] /= probability[valid_rows].sum(axis=1, keepdims=True)
    probability[~valid_rows] = 0.0
    path = np.asarray(particle.relative_path, dtype=float).copy()
    if len(path) != probability.shape[0]:
        raise ValueError("PF path length does not match alignment example")
    known = np.isfinite(path) & example.bin_valid & example.bin_is_target
    if known.any():
        indices = np.arange(len(path))
        path[example.bin_valid] = np.interp(indices[example.bin_valid], indices[known], path[known])
    path = np.nan_to_num(path, nan=0.0)
    path[example.ps_bin] = 0.0
    width = probability.shape[1]
    grid = example.relative_tvt_grid.astype(float)
    features = np.zeros((len(PF_ALIGNMENT_CHANNELS), *probability.shape), dtype=np.float32)
    features[0] = np.log1p(probability * width).astype(np.float32)
    features[1, valid_rows] = (
        np.abs(grid[None, :] - path[:, None]) / alignment_config.tvt_radius_ft
    ).astype(np.float32)[valid_rows]
    metadata = dict(example.calibration_metadata)
    previous_channels = channel_names_for_example(example) or tuple(
        f"channel_{index}" for index in range(example.image.shape[0])
    )
    metadata["alignment_channels"] = list(previous_channels + PF_ALIGNMENT_CHANNELS)
    target = example.bin_valid & example.bin_is_target
    metadata.update(
        {
            "pf_profile": particle.profile,
            "pf_mean_uncertainty_ft": float(np.nanmean(particle.uncertainty[target])),
            "pf_mean_effective_sample_size": float(np.mean(particle.effective_sample_size)),
            "pf_neural_guidance": False,
        }
    )
    return replace(
        example,
        image=np.concatenate([example.image, features], axis=0),
        calibration_metadata=metadata,
    )


def particle_profiles(config: WinnerFeatureConfig) -> list[ParticleFilterConfig]:
    config.validate()
    return [
        replace(
            PF_PROFILES[name],
            particles=config.pf_particles,
            trajectories=config.pf_trajectories,
            block_bins=config.pf_block_bins,
            neural_weight=0.0,
        )
        for name in config.pf_profiles
    ]


def augment_example_for_family(
    example: AlignmentExample,
    horizontal_df: pd.DataFrame,
    family: str,
    feature_config: WinnerFeatureConfig,
    *,
    alignment_config: AlignmentConfig | None = None,
    transition_prior: TransitionPrior | None = None,
    xy_model: XYNeighborPriorModel | None = None,
    exclude_xy_well_id: str | None = None,
    precomputed_xy_result: XYNeighborResult | None = None,
    precomputed_particle_result: ParticleFilterResult | None = None,
) -> tuple[AlignmentExample, XYNeighborResult | None, ParticleFilterResult | None]:
    channels_for_family(family)
    augmented = example
    xy_result = None
    particle_result = None
    if family in {"xy", "xy_pf"}:
        if xy_model is None and precomputed_xy_result is None:
            raise ValueError(f"feature family {family!r} requires an XY support model")
        xy_result = precomputed_xy_result
        if xy_result is None:
            xy_result = xy_model.predict_frame(
                horizontal_df, example.well_id, exclude_well_id=exclude_xy_well_id
            )
        augmented = augment_with_xy_neighbor(
            augmented,
            horizontal_df,
            xy_result,
            alignment_config,
            feature_config,
        )
    if family in {"pf", "xy_pf"}:
        if transition_prior is None and precomputed_particle_result is None:
            raise ValueError(f"feature family {family!r} requires a transition prior")
        particle_result = precomputed_particle_result
        if particle_result is None:
            particle_result = particle_profile_ensemble(
                example,
                transition_prior,
                particle_profiles(feature_config),
                neural_probability=None,
                seed=feature_config.seed,
            )
        augmented = augment_with_particle_posterior(
            augmented, particle_result, alignment_config
        )
    expected = channels_for_family(family)
    actual = channel_names_for_example(augmented)
    if actual != expected:
        raise ValueError(f"constructed channel schema {actual} != expected {expected}")
    return augmented, xy_result, particle_result


def _cache_signature(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def build_winner_feature_fold_cache(
    data_dir: str | Path,
    base_cache_dir: str | Path,
    feature_cache_dir: str | Path,
    fold: int,
    fold_table: pd.DataFrame,
    family: str,
    alignment_config: AlignmentConfig | None = None,
    feature_config: WinnerFeatureConfig | None = None,
    *,
    force: bool = False,
) -> Path:
    """Материализовать кэш признаков одного внешнего фолда для нейросетевых семейств PF/XY."""

    alignment_config = alignment_config or AlignmentConfig()
    feature_config = feature_config or WinnerFeatureConfig()
    feature_config.validate()
    channels = channels_for_family(family)
    if family == "default":
        return Path(base_cache_dir)
    data_dir, base_cache_dir = Path(data_dir), Path(base_cache_dir)
    fold_dir = Path(feature_cache_dir) / family / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(fold_table.well_id.astype(str).tolist())
    train_ids = sorted(
        fold_table.loc[fold_table.fold != fold, "well_id"].astype(str).tolist()
    )
    validation_ids = sorted(set(all_ids) - set(train_ids))
    base_paths = [base_cache_dir / f"{well_id}.npz" for well_id in all_ids]
    manifest = {
        "schema_version": WINNER_FEATURE_CACHE_SCHEMA_VERSION,
        "fold": int(fold),
        "family": family,
        "channels": list(channels),
        "validation_well_ids": validation_ids,
        "feature_config": asdict(feature_config),
        "base_cache_signature": _cache_signature(base_paths),
        "xy_policy": "outer_train_support_and_train_query_leave_one_well_out",
        "pf_policy": "outer_train_transition_prior_without_neural_guidance",
    }
    manifest_path = fold_dir / "manifest.json"
    normalized = json.loads(json.dumps(manifest, sort_keys=True))
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != normalized:
            raise ValueError(f"winner feature cache mismatch in {manifest_path}; use force")
    manifest_path.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")

    xy_model = None
    if family in {"xy", "xy_pf"}:
        xy_model = XYNeighborPriorModel.from_data_dir(data_dir, train_ids, feature_config)
    transition_prior = None
    if family in {"pf", "xy_pf"}:
        transition_prior = fit_transition_prior_from_cache(
            base_cache_dir, train_ids, block_bins=feature_config.pf_block_bins
        )
        transition_prior.save(fold_dir / "transition_prior.npz")

    reports = []
    validation = set(validation_ids)
    for number, well_id in enumerate(all_ids, start=1):
        output = fold_dir / f"{well_id}.npz"
        if force or not output.exists():
            base = load_alignment_example(base_cache_dir / f"{well_id}.npz")
            horizontal = pd.read_csv(data_dir / f"{well_id}__horizontal_well.csv")
            augmented, _, _ = augment_example_for_family(
                base,
                horizontal,
                family,
                feature_config,
                alignment_config=alignment_config,
                transition_prior=transition_prior,
                xy_model=xy_model,
                exclude_xy_well_id=well_id if well_id not in validation else None,
            )
            save_alignment_example(augmented, output)
        else:
            augmented = load_alignment_example(output)
        reports.append(
            {
                "well_id": well_id,
                "fold": int(fold),
                "role": "validation" if well_id in validation else "train",
                **{
                    name: augmented.calibration_metadata.get(name, np.nan)
                    for name in XY_QUALITY_COLUMNS
                },
                "pf_mean_uncertainty_ft": augmented.calibration_metadata.get(
                    "pf_mean_uncertainty_ft", np.nan
                ),
            }
        )
        if number == 1 or number % 25 == 0 or number == len(all_ids):
            print(
                f"признаки победителя семейство={family} фолд={fold} {number}/{len(all_ids)}: {well_id}",
                flush=True,
            )
    pd.DataFrame(reports).to_csv(fold_dir / "feature_quality_report.csv", index=False)
    return fold_dir
