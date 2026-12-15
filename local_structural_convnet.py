"""Центрированная на запросе структурная ConvNet для локальных prior TVT без утечки.

Каждый пример представляет собой квадратный XY-фрагмент с центром в Prediction
Start, повёрнутый так, чтобы целевая траектория была направлена вправо.
Структурные контрольные точки запрашиваемой скважины не используются. Также
скрывается настраиваемый коридор вокруг траектории запроса, благодаря чему
геометрия обучения напоминает пространственно отложенную скважину.

Сеть предсказывает остатки относительно шести локальных плоских поверхностей
формаций. Её выход в пространстве задачи — проверенная структурная координата

    относительный TVT = дельта(кровли формации) − дельта(Z).

При стекинге выравнивания прогнозы внешней валидации выдаёт внешняя модель, а
прогнозы внешнего обучения можно получить внутренней кросс-валидацией с
фиксированным числом эпох. Метки внутренней отложенной выборки не используются
для ранней остановки.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from alignment_data import (
    AlignmentConfig,
    _fixed_bin_indices,
    _prediction_start,
    discover_well_pairs,
)
from alignment_unet import make_spatial_folds, resolve_device
from structural_model import FORMATION_TOPS

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None
    nn = None
    F = None
    DataLoader = None
    Dataset = object


LOCAL_INPUT_CHANNELS: Tuple[str, ...] = tuple(
    [f"{formation}_plane_residual" for formation in FORMATION_TOPS]
    + [f"{formation}_control_mask" for formation in FORMATION_TOPS]
    + ["local_x", "local_y", "distance_to_control", "query_mask", "query_delta_z"]
)
LOCAL_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LocalPatchConfig:
    patch_size: int = 64
    radius_ft: float = 30000.0
    subsample_stride: int = 24
    exclusion_radius_ft: float = 1200.0
    plane_ridge: float = 1e-3
    min_residual_scale_ft: float = 8.0
    distance_scale_ft: float = 15000.0


@dataclass(frozen=True)
class LocalModelConfig:
    base_channels: int = 8
    levels: int = 3
    dropout: float = 0.08


@dataclass(frozen=True)
class LocalTrainConfig:
    epochs: int = 30
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 8
    formation_loss_weight: float = 0.50
    task_loss_weight: float = 1.0
    visible_loss_weight: float = 0.20
    seed: int = 42
    num_workers: int = 0


@dataclass
class LocalPatchExample:
    well_id: str
    network_input: np.ndarray  # [C,H,W]
    query_grid: np.ndarray  # [Q,2], координаты x/y для grid_sample
    plane_delta_top: np.ndarray  # [F,Q]
    residual_scale: np.ndarray  # [F]
    target_delta_top: np.ndarray  # [F,Q]
    target_formation_valid: np.ndarray  # [F,Q]
    delta_z: np.ndarray  # [Q]
    true_tvt_relative: np.ndarray  # [Q]
    query_valid: np.ndarray  # [Q]
    bin_is_target: np.ndarray  # [Q]
    row_count: np.ndarray  # [Q]
    bin_md: np.ndarray  # [Q]
    distance_ft: np.ndarray  # [Q]
    control_coverage: np.ndarray  # [Q]
    ps_bin: int
    metadata: Dict[str, object]


@dataclass
class LocalPriorPrediction:
    well_id: str
    prior_relative: np.ndarray
    plane_prior_relative: np.ndarray
    formation_delta_top: np.ndarray
    formation_spread: np.ndarray
    distance_ft: np.ndarray
    control_coverage: np.ndarray
    bin_md: np.ndarray
    ps_bin: int


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for local structural ConvNet training")


class StructuralControlStore:
    """Прореженные контрольные точки формаций с пространственным индексом и происхождением."""

    def __init__(
        self,
        pairs: Dict[str, Tuple[Path, Path]],
        config: LocalPatchConfig | None = None,
    ):
        self.config = config or LocalPatchConfig()
        self.well_ids = sorted(pairs)
        self.well_to_code = {well_id: index for index, well_id in enumerate(self.well_ids)}
        xy_parts, value_parts, source_parts = [], [], []
        columns = ["X", "Y", *FORMATION_TOPS]
        for well_id in self.well_ids:
            data = pd.read_csv(
                pairs[well_id][0], usecols=lambda c: c in set(columns)
            ).iloc[:: self.config.subsample_stride]
            xy_parts.append(data[["X", "Y"]].to_numpy(np.float32))
            values = np.full((len(data), len(FORMATION_TOPS)), np.nan, dtype=np.float32)
            for index, formation in enumerate(FORMATION_TOPS):
                if formation in data:
                    values[:, index] = data[formation].to_numpy(np.float32)
            value_parts.append(values)
            source_parts.append(
                np.full(len(data), self.well_to_code[well_id], dtype=np.int32)
            )
        self.xy = np.concatenate(xy_parts)
        self.values = np.concatenate(value_parts)
        self.source = np.concatenate(source_parts)
        self.tree = cKDTree(self.xy.astype(float))

    def local_controls(
        self,
        ps_xy: np.ndarray,
        cos_azimuth: float,
        sin_azimuth: float,
        allowed_well_ids: Iterable[str],
        query_well_id: str,
        query_uv: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        radius = self.config.radius_ft
        candidates = np.asarray(
            self.tree.query_ball_point(np.asarray(ps_xy, dtype=float), radius * math.sqrt(2.0)),
            dtype=int,
        )
        if not len(candidates):
            raise ValueError(f"no local structural controls around {query_well_id}")
        allowed_codes = {
            self.well_to_code[str(well_id)]
            for well_id in allowed_well_ids
            if str(well_id) in self.well_to_code and str(well_id) != str(query_well_id)
        }
        keep = np.fromiter(
            (int(code) in allowed_codes for code in self.source[candidates]),
            dtype=bool,
            count=len(candidates),
        )
        candidates = candidates[keep]
        delta = self.xy[candidates].astype(float) - np.asarray(ps_xy, dtype=float)
        u = delta[:, 0] * cos_azimuth + delta[:, 1] * sin_azimuth
        v = -delta[:, 0] * sin_azimuth + delta[:, 1] * cos_azimuth
        uv = np.column_stack([u, v])
        inside = (np.abs(u) <= radius) & (np.abs(v) <= radius)
        candidates, uv = candidates[inside], uv[inside]
        if self.config.exclusion_radius_ft > 0 and len(candidates) and len(query_uv):
            distance, _ = cKDTree(query_uv).query(uv, k=1)
            outside_corridor = distance >= self.config.exclusion_radius_ft
            candidates, uv = candidates[outside_corridor], uv[outside_corridor]
        return uv.astype(np.float32), self.values[candidates], self.source[candidates]


def _query_geometry(
    horizontal: pd.DataFrame,
    alignment_config: AlignmentConfig,
) -> Dict[str, np.ndarray | float | int]:
    horizontal = horizontal.sort_values("MD").reset_index(drop=True)
    ps = _prediction_start(horizontal)
    bins = _fixed_bin_indices(len(horizontal), ps, alignment_config)
    count = alignment_config.horizontal_bins
    xyz = np.full((count, 3), np.nan, dtype=np.float32)
    md = np.full(count, np.nan, dtype=np.float32)
    rows = np.zeros(count, dtype=np.float32)
    truth = np.full(count, np.nan, dtype=np.float32)
    formation = np.full((len(FORMATION_TOPS), count), np.nan, dtype=np.float32)
    anchor_tvt = float(horizontal.loc[ps, "TVT_input"])
    for bin_index, indices in enumerate(bins):
        valid = indices[indices >= 0]
        if not len(valid):
            continue
        xyz[bin_index] = horizontal.loc[valid, ["X", "Y", "Z"]].mean().to_numpy(float)
        md[bin_index] = float(horizontal.loc[valid, "MD"].mean())
        rows[bin_index] = len(valid)
        if "TVT" in horizontal:
            values = horizontal.loc[valid, "TVT"].to_numpy(float)
            if np.isfinite(values).any():
                truth[bin_index] = float(np.nanmedian(values) - anchor_tvt)
        for formation_index, name in enumerate(FORMATION_TOPS):
            if name in horizontal:
                values = horizontal.loc[valid, name].to_numpy(float)
                if np.isfinite(values).any():
                    formation[formation_index, bin_index] = float(np.nanmedian(values))
    ps_xyz = horizontal.loc[ps, ["X", "Y", "Z"]].to_numpy(float)
    ps_top = np.asarray(
        [float(horizontal.loc[ps, name]) if name in horizontal else np.nan for name in FORMATION_TOPS],
        dtype=np.float32,
    )
    valid_xy = np.isfinite(xyz[:, :2]).all(axis=1)
    target_valid = valid_xy & (np.arange(count) >= alignment_config.visible_bins)
    direction_rows = np.flatnonzero(target_valid)
    if len(direction_rows):
        direction = xyz[direction_rows[-1], :2].astype(float) - ps_xyz[:2]
    else:
        direction = xyz[valid_xy][-1, :2].astype(float) - ps_xyz[:2]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        direction = np.array([1.0, 0.0])
        norm = 1.0
    cos_azimuth, sin_azimuth = direction / norm
    delta_xy = xyz[:, :2].astype(float) - ps_xyz[:2]
    query_uv = np.column_stack(
        [
            delta_xy[:, 0] * cos_azimuth + delta_xy[:, 1] * sin_azimuth,
            -delta_xy[:, 0] * sin_azimuth + delta_xy[:, 1] * cos_azimuth,
        ]
    )
    return {
        "ps": ps,
        "ps_xyz": ps_xyz,
        "ps_top": ps_top,
        "xyz": xyz,
        "query_uv": query_uv.astype(np.float32),
        "cos": float(cos_azimuth),
        "sin": float(sin_azimuth),
        "md": md,
        "row_count": rows,
        "truth": truth,
        "formation": formation,
    }


def _fit_planes(
    uv: np.ndarray,
    values: np.ndarray,
    config: LocalPatchConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    normalized = uv.astype(float) / config.radius_ft
    design = np.column_stack([np.ones(len(uv)), normalized])
    coefficients = np.zeros((len(FORMATION_TOPS), 3), dtype=np.float64)
    scales = np.full(len(FORMATION_TOPS), config.min_residual_scale_ft, dtype=np.float32)
    ridge = config.plane_ridge * np.eye(3)
    ridge[0, 0] = 0.0
    for index in range(len(FORMATION_TOPS)):
        valid = np.isfinite(values[:, index])
        if valid.sum() < 3:
            if valid.any():
                coefficients[index, 0] = float(np.nanmedian(values[valid, index]))
            continue
        matrix, target = design[valid], values[valid, index].astype(float)
        coefficients[index] = np.linalg.solve(
            matrix.T @ matrix + ridge, matrix.T @ target
        )
        residual = target - matrix @ coefficients[index]
        mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        scales[index] = max(float(mad), config.min_residual_scale_ft)
    return coefficients, scales


def _rasterize_controls(
    uv: np.ndarray,
    values: np.ndarray,
    coefficients: np.ndarray,
    scales: np.ndarray,
    config: LocalPatchConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    size, radius = config.patch_size, config.radius_ft
    col = np.rint((uv[:, 0] + radius) / (2 * radius) * (size - 1)).astype(int)
    row = np.rint((uv[:, 1] + radius) / (2 * radius) * (size - 1)).astype(int)
    col, row = np.clip(col, 0, size - 1), np.clip(row, 0, size - 1)
    design = np.column_stack([np.ones(len(uv)), uv.astype(float) / radius])
    plane = design @ coefficients.T
    residual = (values - plane) / scales[None, :]
    sums = np.zeros((len(FORMATION_TOPS), size, size), dtype=np.float64)
    counts = np.zeros_like(sums, dtype=np.int32)
    for formation_index in range(len(FORMATION_TOPS)):
        valid = np.isfinite(residual[:, formation_index])
        np.add.at(sums[formation_index], (row[valid], col[valid]), residual[valid, formation_index])
        np.add.at(counts[formation_index], (row[valid], col[valid]), 1)
    mask = counts > 0
    raster = np.zeros_like(sums, dtype=np.float32)
    raster[mask] = (sums[mask] / counts[mask]).astype(np.float32)
    return raster, mask, counts


def _sample_image(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Билинейно выбрать значения изображения [C,H,W] в координатах grid_sample."""
    height, width = image.shape[-2:]
    x = (grid[:, 0] + 1.0) * 0.5 * (width - 1)
    y = (grid[:, 1] + 1.0) * 0.5 * (height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    wx, wy = x - x0, y - y0
    return (
        image[:, y0, x0] * (1 - wx) * (1 - wy)
        + image[:, y0, x1] * wx * (1 - wy)
        + image[:, y1, x0] * (1 - wx) * wy
        + image[:, y1, x1] * wx * wy
    )


def build_local_patch_example(
    well_id: str,
    horizontal_path: str | Path,
    control_store: StructuralControlStore,
    allowed_well_ids: Iterable[str],
    patch_config: LocalPatchConfig | None = None,
    alignment_config: AlignmentConfig | None = None,
) -> LocalPatchExample:
    patch_config = patch_config or control_store.config
    alignment_config = alignment_config or AlignmentConfig()
    horizontal = pd.read_csv(horizontal_path)
    geometry = _query_geometry(horizontal, alignment_config)
    query_valid = np.isfinite(geometry["xyz"]).all(axis=1)
    query_uv_valid = geometry["query_uv"][query_valid]
    uv, values, sources = control_store.local_controls(
        geometry["ps_xyz"][:2],
        geometry["cos"],
        geometry["sin"],
        allowed_well_ids,
        str(well_id),
        query_uv_valid,
    )
    if len(uv) < 3:
        raise ValueError(f"insufficient eligible controls around {well_id}: {len(uv)}")
    coefficients, scales = _fit_planes(uv, values, patch_config)
    residual, control_mask, counts = _rasterize_controls(
        uv, values, coefficients, scales, patch_config
    )
    union = control_mask.any(axis=0)
    distance_pixels = distance_transform_edt(~union).astype(np.float32)
    pixel_ft = 2.0 * patch_config.radius_ft / max(patch_config.patch_size - 1, 1)
    distance_ft_raster = distance_pixels * pixel_ft
    yy, xx = np.mgrid[-1.0:1.0:complex(patch_config.patch_size), -1.0:1.0:complex(patch_config.patch_size)]

    radius = patch_config.radius_ft
    query_grid = np.clip(geometry["query_uv"] / radius, -1.0, 1.0).astype(np.float32)
    # У дополненных бинов выравнивания нет XY-координат. grid_sample всё равно
    # требует конечные координаты, а query_valid сохраняет такие заполнители неактивными.
    query_grid[~query_valid] = 0.0
    size = patch_config.patch_size
    q_col = np.rint((query_grid[:, 0] + 1.0) * 0.5 * (size - 1)).astype(int)
    q_row = np.rint((query_grid[:, 1] + 1.0) * 0.5 * (size - 1)).astype(int)
    q_col, q_row = np.clip(q_col, 0, size - 1), np.clip(q_row, 0, size - 1)
    query_mask = np.zeros((size, size), dtype=np.float32)
    delta_z_map = np.zeros((size, size), dtype=np.float32)
    delta_z_count = np.zeros((size, size), dtype=np.float32)
    delta_z = geometry["xyz"][:, 2] - geometry["ps_xyz"][2]
    delta_z[~query_valid] = 0.0
    for index in np.flatnonzero(query_valid):
        query_mask[q_row[index], q_col[index]] = 1.0
        delta_z_map[q_row[index], q_col[index]] += float(delta_z[index]) / 100.0
        delta_z_count[q_row[index], q_col[index]] += 1.0
    present = delta_z_count > 0
    delta_z_map[present] /= delta_z_count[present]
    network_input = np.concatenate(
        [
            residual,
            control_mask.astype(np.float32),
            xx[None].astype(np.float32),
            yy[None].astype(np.float32),
            np.clip(distance_ft_raster / patch_config.distance_scale_ft, 0.0, 2.0)[None],
            query_mask[None],
            delta_z_map[None],
        ],
        axis=0,
    ).astype(np.float32)

    normalized_query = geometry["query_uv"].astype(float) / radius
    normalized_query[~query_valid] = 0.0
    query_design = np.column_stack([np.ones(len(normalized_query)), normalized_query])
    ps_design = np.array([1.0, 0.0, 0.0])
    plane_delta = (query_design @ coefficients.T - ps_design @ coefficients.T).T
    plane_delta[:, ~query_valid] = 0.0
    target_delta = geometry["formation"] - geometry["ps_top"][:, None]
    target_valid = np.isfinite(target_delta) & query_valid[None]
    sampled_distance = _sample_image(distance_ft_raster[None], query_grid)[0]
    sampled_distance[~query_valid] = patch_config.distance_scale_ft * 2.0
    coverage = np.exp(-sampled_distance / max(patch_config.distance_scale_ft, 1.0))
    coverage[~query_valid] = 0.0
    return LocalPatchExample(
        well_id=str(well_id),
        network_input=network_input,
        query_grid=query_grid,
        plane_delta_top=plane_delta.astype(np.float32),
        residual_scale=scales.astype(np.float32),
        target_delta_top=target_delta.astype(np.float32),
        target_formation_valid=target_valid,
        delta_z=delta_z.astype(np.float32),
        true_tvt_relative=geometry["truth"].astype(np.float32),
        query_valid=query_valid,
        bin_is_target=np.arange(alignment_config.horizontal_bins) >= alignment_config.visible_bins,
        row_count=geometry["row_count"].astype(np.float32),
        bin_md=geometry["md"].astype(np.float32),
        distance_ft=sampled_distance.astype(np.float32),
        control_coverage=coverage.astype(np.float32),
        ps_bin=alignment_config.visible_bins - 1,
        metadata={
            "azimuth_cos": geometry["cos"],
            "azimuth_sin": geometry["sin"],
            "n_control_points": int(len(uv)),
            "n_control_wells": int(len(np.unique(sources))),
            "query_well_excluded": True,
            "corridor_radius_ft": patch_config.exclusion_radius_ft,
        },
    )


def save_local_patch(example: LocalPatchExample, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        well_id=np.array(example.well_id),
        network_input=example.network_input.astype(np.float16),
        query_grid=example.query_grid.astype(np.float32),
        plane_delta_top=example.plane_delta_top.astype(np.float32),
        residual_scale=example.residual_scale.astype(np.float32),
        target_delta_top=example.target_delta_top.astype(np.float32),
        target_formation_valid=example.target_formation_valid.astype(np.uint8),
        delta_z=example.delta_z.astype(np.float32),
        true_tvt_relative=example.true_tvt_relative.astype(np.float32),
        query_valid=example.query_valid.astype(np.uint8),
        bin_is_target=example.bin_is_target.astype(np.uint8),
        row_count=example.row_count.astype(np.float32),
        bin_md=example.bin_md.astype(np.float32),
        distance_ft=example.distance_ft.astype(np.float32),
        control_coverage=example.control_coverage.astype(np.float32),
        ps_bin=np.array(example.ps_bin, dtype=np.int64),
        metadata=np.array(json.dumps(example.metadata)),
    )
    return path


def load_local_patch(path: str | Path) -> LocalPatchExample:
    with np.load(path, allow_pickle=False) as data:
        return LocalPatchExample(
            well_id=str(data["well_id"].item()),
            network_input=data["network_input"].astype(np.float32),
            query_grid=data["query_grid"].astype(np.float32),
            plane_delta_top=data["plane_delta_top"].astype(np.float32),
            residual_scale=data["residual_scale"].astype(np.float32),
            target_delta_top=data["target_delta_top"].astype(np.float32),
            target_formation_valid=data["target_formation_valid"].astype(bool),
            delta_z=data["delta_z"].astype(np.float32),
            true_tvt_relative=data["true_tvt_relative"].astype(np.float32),
            query_valid=data["query_valid"].astype(bool),
            bin_is_target=data["bin_is_target"].astype(bool),
            row_count=data["row_count"].astype(np.float32),
            bin_md=data["bin_md"].astype(np.float32),
            distance_ft=data["distance_ft"].astype(np.float32),
            control_coverage=data["control_coverage"].astype(np.float32),
            ps_bin=int(data["ps_bin"].item()),
            metadata=json.loads(str(data["metadata"].item())),
        )


def save_local_prediction(prediction: LocalPriorPrediction, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        well_id=np.array(prediction.well_id),
        prior_relative=prediction.prior_relative.astype(np.float32),
        plane_prior_relative=prediction.plane_prior_relative.astype(np.float32),
        formation_delta_top=prediction.formation_delta_top.astype(np.float32),
        formation_spread=prediction.formation_spread.astype(np.float32),
        distance_ft=prediction.distance_ft.astype(np.float32),
        control_coverage=prediction.control_coverage.astype(np.float32),
        bin_md=prediction.bin_md.astype(np.float32),
        ps_bin=np.array(prediction.ps_bin, dtype=np.int64),
    )
    return path


def load_local_prediction(path: str | Path) -> LocalPriorPrediction:
    with np.load(path, allow_pickle=False) as data:
        return LocalPriorPrediction(
            well_id=str(data["well_id"].item()),
            prior_relative=data["prior_relative"].astype(np.float32),
            plane_prior_relative=data["plane_prior_relative"].astype(np.float32),
            formation_delta_top=data["formation_delta_top"].astype(np.float32),
            formation_spread=data["formation_spread"].astype(np.float32),
            distance_ft=data["distance_ft"].astype(np.float32),
            control_coverage=data["control_coverage"].astype(np.float32),
            bin_md=data["bin_md"].astype(np.float32),
            ps_bin=int(data["ps_bin"].item()),
        )


def _allowed_hash(well_ids: Iterable[str]) -> str:
    value = "\n".join(sorted(map(str, well_ids))).encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:16]


def build_local_patch_cache(
    pairs: Dict[str, Tuple[Path, Path]],
    control_store: StructuralControlStore,
    query_ids: Sequence[str],
    allowed_well_ids: Sequence[str],
    cache_dir: str | Path,
    patch_config: LocalPatchConfig,
    alignment_config: AlignmentConfig | None = None,
    force: bool = False,
) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    alignment_config = alignment_config or AlignmentConfig()
    manifest = {
        "schema_version": LOCAL_CACHE_SCHEMA_VERSION,
        "patch_config": asdict(patch_config),
        "alignment_config": asdict(alignment_config),
        "input_channels": list(LOCAL_INPUT_CHANNELS),
        "allowed_well_ids_hash": _allowed_hash(allowed_well_ids),
        "allowed_well_count": len(allowed_well_ids),
    }
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"local patch cache mismatch in {manifest_path}; use --force-cache")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for number, well_id in enumerate(query_ids, start=1):
        output = cache_dir / f"{well_id}.npz"
        if force or not output.exists():
            example = build_local_patch_example(
                well_id,
                pairs[well_id][0],
                control_store,
                allowed_well_ids,
                patch_config,
                alignment_config,
            )
            save_local_patch(example, output)
        if number == 1 or number % 25 == 0 or number == len(query_ids):
            print(f"локальный кэш {number}/{len(query_ids)}: {well_id}", flush=True)
    return cache_dir


class LocalPatchDataset(Dataset):
    def __init__(self, paths: Sequence[str | Path]):
        self.paths = [Path(path) for path in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        _require_torch()
        example = load_local_patch(self.paths[index])
        return {
            "input": torch.from_numpy(example.network_input),
            "query_grid": torch.from_numpy(example.query_grid),
            "plane_delta_top": torch.from_numpy(example.plane_delta_top),
            "residual_scale": torch.from_numpy(example.residual_scale),
            "target_delta_top": torch.from_numpy(example.target_delta_top),
            "target_formation_valid": torch.from_numpy(example.target_formation_valid),
            "delta_z": torch.from_numpy(example.delta_z),
            "true_tvt_relative": torch.from_numpy(example.true_tvt_relative),
            "query_valid": torch.from_numpy(example.query_valid),
            "bin_is_target": torch.from_numpy(example.bin_is_target),
            "row_count": torch.from_numpy(example.row_count),
            "bin_md": torch.from_numpy(example.bin_md),
            "distance_ft": torch.from_numpy(example.distance_ft),
            "control_coverage": torch.from_numpy(example.control_coverage),
            "ps_bin": torch.tensor(example.ps_bin, dtype=torch.long),
            "well_id": example.well_id,
        }


if nn is not None:
    class LocalBlock(nn.Module):
        def __init__(self, incoming: int, outgoing: int, dropout: float):
            super().__init__()
            groups = min(8, outgoing)
            while outgoing % groups:
                groups -= 1
            self.body = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                nn.GroupNorm(groups, outgoing),
                nn.SiLU(),
                nn.Dropout2d(dropout),
                nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
                nn.GroupNorm(groups, outgoing),
            )
            self.skip = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)

        def forward(self, x):
            return F.silu(self.body(x) + self.skip(x))


    class LocalStructuralUNet(nn.Module):
        def __init__(self, config: LocalModelConfig | None = None):
            super().__init__()
            self.config = config or LocalModelConfig()
            widths = [self.config.base_channels * 2**i for i in range(self.config.levels)]
            encoders, incoming = [], len(LOCAL_INPUT_CHANNELS)
            for width in widths:
                encoders.append(LocalBlock(incoming, width, self.config.dropout))
                incoming = width
            self.encoders = nn.ModuleList(encoders)
            self.bottleneck = LocalBlock(widths[-1], widths[-1] * 2, self.config.dropout)
            decoders, current = [], widths[-1] * 2
            for skip in reversed(widths):
                decoders.append(LocalBlock(current + skip, skip, self.config.dropout))
                current = skip
            self.decoders = nn.ModuleList(decoders)
            self.head = nn.Conv2d(widths[0], len(FORMATION_TOPS), 1)

        def forward(self, x):
            skips = []
            for encoder in self.encoders:
                x = encoder(x)
                skips.append(x)
                x = F.avg_pool2d(x, 2, ceil_mode=True)
            x = self.bottleneck(x)
            for decoder, skip in zip(self.decoders, reversed(skips)):
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = decoder(torch.cat([x, skip], dim=1))
            return self.head(x)
else:
    class LocalStructuralUNet:
        def __init__(self, *args, **kwargs):
            _require_torch()


def sample_local_predictions(residual_surface, batch: dict):
    grid = batch["query_grid"][:, None, :, :]
    sampled = F.grid_sample(
        residual_surface, grid, mode="bilinear", padding_mode="border", align_corners=True
    ).squeeze(2)
    batch_indices = torch.arange(len(sampled), device=sampled.device)
    anchor = sampled[batch_indices, :, batch["ps_bin"]]
    residual_delta = sampled - anchor[:, :, None]
    delta_top = (
        batch["plane_delta_top"]
        + residual_delta * batch["residual_scale"][:, :, None]
    )
    structural_by_formation = delta_top - batch["delta_z"][:, None, :]
    prior = torch.median(structural_by_formation, dim=1).values
    prior = prior - prior[batch_indices, batch["ps_bin"]][:, None]
    return delta_top, prior


def local_structural_loss(
    residual_surface,
    batch: dict,
    config: LocalTrainConfig | None = None,
):
    config = config or LocalTrainConfig()
    delta_top, prior = sample_local_predictions(residual_surface, batch)
    bin_weight = torch.where(
        batch["bin_is_target"],
        torch.ones_like(batch["row_count"]),
        torch.full_like(batch["row_count"], config.visible_loss_weight),
    )
    formation_mask = batch["target_formation_valid"].float()
    formation_weight = formation_mask * bin_weight[:, None, :]
    formation_error = F.smooth_l1_loss(
        delta_top,
        torch.nan_to_num(batch["target_delta_top"]),
        reduction="none",
        beta=5.0,
    )
    formation_loss = (formation_error * formation_weight).sum() / formation_weight.sum().clamp_min(1.0)
    task_mask = batch["query_valid"] & torch.isfinite(batch["true_tvt_relative"])
    task_weight = task_mask.float() * bin_weight
    task_error = F.smooth_l1_loss(
        prior,
        torch.nan_to_num(batch["true_tvt_relative"]),
        reduction="none",
        beta=5.0,
    )
    task_loss = (task_error * task_weight).sum() / task_weight.sum().clamp_min(1.0)
    total = config.formation_loss_weight * formation_loss + config.task_loss_weight * task_loss
    return total, {"formation": formation_loss, "task": task_loss}


def _to_device(batch: dict, device: str) -> dict:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _prediction_from_batch(
    delta_top: np.ndarray,
    prior: np.ndarray,
    batch: dict,
    index: int,
) -> LocalPriorPrediction:
    ps_bin = int(batch["ps_bin"][index].detach().cpu())
    delta_z = batch["delta_z"][index].detach().cpu().numpy()
    plane_delta = batch["plane_delta_top"][index].detach().cpu().numpy()
    plane_prior = np.median(plane_delta - delta_z[None], axis=0)
    plane_prior -= plane_prior[ps_bin]
    formation = delta_top[index]
    structural = formation - delta_z[None]
    spread = np.std(structural, axis=0)
    return LocalPriorPrediction(
        well_id=str(batch["well_id"][index]),
        prior_relative=prior[index].astype(np.float32),
        plane_prior_relative=plane_prior.astype(np.float32),
        formation_delta_top=formation.astype(np.float32),
        formation_spread=spread.astype(np.float32),
        distance_ft=batch["distance_ft"][index].detach().cpu().numpy().astype(np.float32),
        control_coverage=batch["control_coverage"][index].detach().cpu().numpy().astype(np.float32),
        bin_md=batch["bin_md"][index].detach().cpu().numpy().astype(np.float32),
        ps_bin=ps_bin,
    )


def evaluate_local_model(
    model,
    loader,
    device: str,
    prediction_dir: str | Path | None = None,
) -> Tuple[float, pd.DataFrame]:
    model.eval()
    total_squared = total_rows = 0.0
    reports: List[dict] = []
    prediction_dir = Path(prediction_dir) if prediction_dir is not None else None
    with torch.no_grad():
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            surface = model(batch["input"])
            delta_top_t, prior_t = sample_local_predictions(surface, batch)
            delta_top = delta_top_t.float().cpu().numpy()
            prior = prior_t.float().cpu().numpy()
            truth = batch["true_tvt_relative"].detach().cpu().numpy()
            target = batch["bin_is_target"].detach().cpu().numpy().astype(bool)
            valid = batch["query_valid"].detach().cpu().numpy().astype(bool) & np.isfinite(truth)
            weights = batch["row_count"].detach().cpu().numpy()
            for index, well_id in enumerate(batch["well_id"]):
                mask = target[index] & valid[index]
                squared = float(np.sum((prior[index, mask] - truth[index, mask]) ** 2 * weights[index, mask]))
                rows = float(np.sum(weights[index, mask]))
                total_squared += squared
                total_rows += rows
                reports.append(
                    {
                        "well_id": str(well_id),
                        "rmse_binned_ft": math.sqrt(squared / max(rows, 1.0)),
                        "n_rows": int(rows),
                        "median_control_distance_ft": float(np.median(batch["distance_ft"][index].detach().cpu().numpy()[mask])) if mask.any() else np.nan,
                    }
                )
                if prediction_dir is not None:
                    prediction = _prediction_from_batch(delta_top, prior, batch, index)
                    save_local_prediction(prediction, prediction_dir / f"{well_id}.npz")
    return math.sqrt(total_squared / max(total_rows, 1.0)), pd.DataFrame(reports)


def evaluate_plane_baseline(loader) -> Tuple[float, pd.DataFrame]:
    total_squared = total_rows = 0.0
    rows_out = []
    for batch in loader:
        plane = batch["plane_delta_top"].numpy()
        delta_z = batch["delta_z"].numpy()
        prior = np.median(plane - delta_z[:, None, :], axis=1)
        ps = batch["ps_bin"].numpy()
        prior -= prior[np.arange(len(prior)), ps][:, None]
        truth = batch["true_tvt_relative"].numpy()
        mask = batch["bin_is_target"].numpy().astype(bool) & batch["query_valid"].numpy().astype(bool) & np.isfinite(truth)
        weight = batch["row_count"].numpy()
        for index, well_id in enumerate(batch["well_id"]):
            squared = float(np.sum((prior[index, mask[index]] - truth[index, mask[index]]) ** 2 * weight[index, mask[index]]))
            count = float(np.sum(weight[index, mask[index]]))
            total_squared += squared
            total_rows += count
            rows_out.append({"well_id": str(well_id), "rmse_binned_ft": math.sqrt(squared / max(count, 1.0)), "n_rows": int(count)})
    return math.sqrt(total_squared / max(total_rows, 1.0)), pd.DataFrame(rows_out)


def _loader(paths: Sequence[Path], config: LocalTrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        LocalPatchDataset(paths),
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
    )


def _train_epochs(
    model,
    loader,
    device: str,
    train_config: LocalTrainConfig,
    epochs: int,
    validation_loader=None,
    checkpoint_path: Path | None = None,
    checkpoint_metadata: dict | None = None,
) -> Tuple[int, float]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    best_epoch, best_rmse, stale = 0, float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            surface = model(batch["input"])
            loss, _ = local_structural_loss(surface, batch, train_config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        message = f"epoch={epoch:03d} train_loss={np.mean(losses):.5f}"
        if validation_loader is not None:
            validation_rmse, _ = evaluate_local_model(model, validation_loader, device)
            message += f" structural_tvt_rmse={validation_rmse:.4f} ft"
            if validation_rmse < best_rmse:
                best_epoch, best_rmse, stale = epoch, validation_rmse, 0
                if checkpoint_path is not None:
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "epoch": epoch,
                            "validation_tvt_rmse_binned_ft": validation_rmse,
                            **(checkpoint_metadata or {}),
                        },
                        checkpoint_path,
                    )
            else:
                stale += 1
        print(message, flush=True)
        if validation_loader is not None and stale >= train_config.patience:
            break
    if validation_loader is None:
        best_epoch, best_rmse = epochs, float("nan")
        if checkpoint_path is not None:
            torch.save(
                {"model_state": model.state_dict(), "epoch": epochs, **(checkpoint_metadata or {})},
                checkpoint_path,
            )
    return best_epoch, best_rmse


def train_fold(
    fold: int,
    pairs: Dict[str, Tuple[Path, Path]],
    folds: pd.DataFrame,
    output_dir: Path,
    cache_root: Path,
    patch_config: LocalPatchConfig,
    model_config: LocalModelConfig,
    train_config: LocalTrainConfig,
    device: str,
    inner_folds: int,
    crossfit_epochs: int | None,
    force_cache: bool,
) -> pd.DataFrame:
    _require_torch()
    seed = train_config.seed + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_ids = folds.loc[folds.fold != fold, "well_id"].astype(str).tolist()
    validation_ids = folds.loc[folds.fold == fold, "well_id"].astype(str).tolist()
    all_query_ids = train_ids + validation_ids
    store = StructuralControlStore(pairs, patch_config)
    outer_cache = build_local_patch_cache(
        pairs,
        store,
        all_query_ids,
        train_ids,
        cache_root / f"fold_{fold}" / "outer",
        patch_config,
        force=force_cache,
    )
    train_loader = _loader([outer_cache / f"{well}.npz" for well in train_ids], train_config, True)
    validation_loader = _loader([outer_cache / f"{well}.npz" for well in validation_ids], train_config, False)
    plane_rmse, plane_report = evaluate_plane_baseline(validation_loader)
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    plane_report.to_csv(fold_dir / "plane_validation_report.csv", index=False)
    model = LocalStructuralUNet(model_config).to(device)
    metadata = {
        "patch_config": asdict(patch_config),
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "formations": list(FORMATION_TOPS),
        "input_channels": list(LOCAL_INPUT_CHANNELS),
        "fold": fold,
    }
    best_epoch, best_rmse = _train_epochs(
        model,
        train_loader,
        device,
        train_config,
        train_config.epochs,
        validation_loader,
        fold_dir / "best.pt",
        metadata,
    )
    checkpoint = torch.load(fold_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    prediction_dir = fold_dir / "predictions"
    validation_rmse, validation_report = evaluate_local_model(
        model, validation_loader, device, prediction_dir
    )
    validation_report["fold"] = fold
    validation_report.to_csv(fold_dir / "validation_report.csv", index=False)
    (fold_dir / "structural_baselines.json").write_text(
        json.dumps(
            {
                "local_plane_rmse_binned_ft": plane_rmse,
                "local_convnet_rmse_binned_ft": validation_rmse,
                "best_epoch": best_epoch,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    if inner_folds > 1:
        inner_pairs = {well_id: pairs[well_id] for well_id in train_ids}
        inner_table = make_spatial_folds(inner_pairs, inner_folds, train_config.seed + 1000 + fold)
        fixed_epochs = int(crossfit_epochs or best_epoch)
        for inner_fold in sorted(inner_table.fold.unique()):
            held_ids = inner_table.loc[inner_table.fold == inner_fold, "well_id"].astype(str).tolist()
            inner_train_ids = inner_table.loc[inner_table.fold != inner_fold, "well_id"].astype(str).tolist()
            # Кросс-валидация откладывает метки/веса модели, но не допустимые
            # контрольные точки внешнего обучения. Каждый запрос по-прежнему
            # исключает свою скважину и пространственный коридор в
            # build_local_patch_example. Именно такие признаки будут доступны
            # выравниванию на обучающих строках, тогда как скважин внешней
            # валидации в пуле не остаётся.
            inner_cache = outer_cache
            inner_train_loader = _loader(
                [inner_cache / f"{well}.npz" for well in inner_train_ids], train_config, True
            )
            held_loader = _loader(
                [inner_cache / f"{well}.npz" for well in held_ids], train_config, False
            )
            inner_model = LocalStructuralUNet(model_config).to(device)
            print(
                f"фолд={fold} внутренний={inner_fold} фиксированных_эпох={fixed_epochs} "
                f"обучение={len(inner_train_ids)} отложено={len(held_ids)}",
                flush=True,
            )
            _train_epochs(
                inner_model,
                inner_train_loader,
                device,
                train_config,
                fixed_epochs,
                checkpoint_path=fold_dir / f"inner_{inner_fold}.pt",
                checkpoint_metadata={**metadata, "inner_fold": int(inner_fold)},
            )
            evaluate_local_model(inner_model, held_loader, device, prediction_dir)
    return validation_report


def train(args: argparse.Namespace) -> None:
    pairs = discover_well_pairs(args.data_dir)
    if args.well_limit:
        ids = sorted(pairs)[: args.well_limit]
        pairs = {well_id: pairs[well_id] for well_id in ids}
    patch_config = LocalPatchConfig(
        patch_size=args.patch_size,
        radius_ft=args.radius_ft,
        subsample_stride=args.subsample_stride,
        exclusion_radius_ft=args.exclusion_radius_ft,
    )
    model_config = LocalModelConfig(
        base_channels=args.base_channels, levels=args.levels, dropout=args.dropout
    )
    train_config = LocalTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    device = resolve_device(args.device)
    folds = make_spatial_folds(pairs, args.n_folds, args.seed)
    output_dir, cache_root = Path(args.output_dir), Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output_dir / "spatial_folds.csv", index=False)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "patch_config": asdict(patch_config),
                "model_config": asdict(model_config),
                "train_config": asdict(train_config),
                "device": device,
                "inner_folds": args.inner_folds,
                "crossfit_epochs": args.crossfit_epochs,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    selected = [int(value) for value in args.folds.split(",")] if args.folds else sorted(folds.fold.unique())
    reports = [
        train_fold(
            fold,
            pairs,
            folds,
            output_dir,
            cache_root,
            patch_config,
            model_config,
            train_config,
            device,
            args.inner_folds,
            args.crossfit_epochs,
            args.force_cache,
        )
        for fold in selected
    ]
    combined = pd.concat(reports, ignore_index=True)
    combined.to_csv(output_dir / "oof_report.csv", index=False)
    pooled = math.sqrt(np.average(combined.rmse_binned_ft**2, weights=combined.n_rows))
    print(f"OOF RMSE локального структурного prior по обученным фолдам: {pooled:.4f} фута", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", nargs="?")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--folds", help="Comma-separated outer fold subset, e.g. 0")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=0, help="Cross-fit count for alignment train priors")
    parser.add_argument("--crossfit-epochs", type=int, help="Fixed inner epochs; default outer best epoch")
    parser.add_argument("--well-limit", type=int)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--radius-ft", type=float, default=30000.0)
    parser.add_argument("--subsample-stride", type=int, default=24)
    parser.add_argument("--exclusion-radius-ft", type=float, default=1200.0)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-cache", action="store_true")
    return parser


if __name__ == "__main__":
    train(_parser().parse_args())
