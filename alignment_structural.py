"""Структурные prior без утечки для U-Net двумерного TVT-выравнивания.

На обучающих файлах проверено следующее тождество для кровли формации:

    относительный TVT = дельта(кровли формации) − дельта(Z).

В каждом CV-фолде из структурной модели удаляются все контрольные точки
валидационных скважин. Для обучающих скважин дополнительно исключаются их
собственные точки, поэтому распределение признаков соответствует действительно
новой скважине.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    AlignmentExample,
    _fixed_bin_indices,
    _prediction_start,
    load_alignment_example,
    save_alignment_example,
)
from structural_model import StructuralModel


STRUCTURAL_ALIGNMENT_CHANNELS: Tuple[str, ...] = (
    "structural_prior_relative",
    "candidate_minus_structural_prior",
    "structural_formation_spread",
    "structural_coverage",
    "structural_prior_slope",
    "structural_visible_rmse",
    "structural_nearest_control_distance",
)
ALL_ALIGNMENT_CHANNELS: Tuple[str, ...] = ALIGNMENT_CHANNELS + STRUCTURAL_ALIGNMENT_CHANNELS
STRUCTURAL_CACHE_SCHEMA_VERSION = 2


def _binned_xyz(horizontal: pd.DataFrame, config: AlignmentConfig) -> Tuple[np.ndarray, int]:
    horizontal = horizontal.sort_values("MD").reset_index(drop=True)
    ps_index = _prediction_start(horizontal)
    xyz = np.full((config.horizontal_bins, 3), np.nan, dtype=float)
    for i, indices in enumerate(_fixed_bin_indices(len(horizontal), ps_index, config)):
        valid = indices[indices >= 0]
        if len(valid):
            xyz[i] = horizontal.loc[valid, ["X", "Y", "Z"]].mean().to_numpy(float)
    return xyz, ps_index


def _fill_path(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    known = valid & np.isfinite(result)
    if not known.any():
        return np.zeros_like(result)
    indices = np.arange(len(result))
    result[valid] = np.interp(indices[valid], indices[known], result[known])
    result[~valid] = 0.0
    return result


def augment_with_structural_prior(
    example: AlignmentExample,
    horizontal_df: pd.DataFrame,
    structural_model: StructuralModel,
    config: AlignmentConfig | None = None,
    exclude_well_id: str | None = None,
) -> AlignmentExample:
    """Добавить структурные каналы без использования TVT после PS и колонок маркеров."""

    config = config or AlignmentConfig()
    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True)
    xyz, ps_index = _binned_xyz(horizontal, config)
    ps_xyz = horizontal.loc[ps_index, ["X", "Y", "Z"]].to_numpy(float)
    valid = example.bin_valid & np.isfinite(xyz).all(axis=1)
    query_x = np.concatenate([[ps_xyz[0]], xyz[valid, 0]])
    query_y = np.concatenate([[ps_xyz[1]], xyz[valid, 1]])
    predictions = structural_model.predict_all(
        query_x, query_y, exclude_well_id=exclude_well_id
    )
    control_distances = structural_model.nearest_control_distance(
        query_x, query_y, exclude_well_id=exclude_well_id
    )

    formation_paths = []
    dz = xyz[valid, 2] - ps_xyz[2]
    for depth in predictions.values():
        depth = np.asarray(depth, dtype=float)
        if len(depth) != len(query_x) or not np.isfinite(depth[0]):
            continue
        # Верный знак: дельта(кровли) − дельта(Z), установленный по обучающим маркерам.
        formation_paths.append((depth[1:] - depth[0]) - dz)

    per_formation = np.full((0, len(example.bin_valid)), np.nan, dtype=float)
    if formation_paths:
        per_formation = np.full(
            (len(formation_paths), len(example.bin_valid)), np.nan, dtype=float
        )
        per_formation[:, valid] = np.stack(formation_paths)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            prior = np.nanmedian(per_formation, axis=0)
            median = np.nanmedian(per_formation, axis=0)
            spread = 1.4826 * np.nanmedian(
                np.abs(per_formation - median[None, :]), axis=0
            )
        coverage = np.isfinite(per_formation).mean(axis=0)
    else:
        prior = np.full(len(example.bin_valid), np.nan)
        spread = np.full(len(example.bin_valid), np.nan)
        coverage = np.zeros(len(example.bin_valid))

    prior = _fill_path(prior, example.bin_valid)
    spread = _fill_path(spread, example.bin_valid)

    distance = np.full(len(example.bin_valid), np.nan, dtype=float)
    if control_distances:
        stacked_distance = np.stack([np.asarray(v)[1:] for v in control_distances.values()])
        distance[valid] = np.nanmedian(stacked_distance, axis=0)
    distance = _fill_path(distance, example.bin_valid)

    # Ошибка префикса передаётся как неопределённость. Обученную поправку намеренно
    # не экстраполируем: пространственная OOF-проверка показала, что это может сильно
    # ухудшить дальние прогнозы относительно исходной региональной поверхности.
    visible_relative = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0]
        * config.tvt_radius_ft
    )
    visible_mask = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
    )
    md_delta = example.bin_md.astype(float) - example.ps_md
    calibration = (
        visible_mask
        & example.bin_valid
        & np.isfinite(md_delta)
        & (np.abs(md_delta) >= config.horizontal_bin_samples)
        & (coverage > 0)
    )
    residual = visible_relative[calibration] - prior[calibration]
    visible_rmse = float(np.sqrt(np.mean(residual**2))) if len(residual) else config.tvt_radius_ft

    slope = np.zeros_like(prior)
    slope_valid = example.bin_valid & np.isfinite(example.bin_md)
    if slope_valid.sum() >= 2:
        slope[slope_valid] = np.gradient(
            prior[slope_valid], example.bin_md[slope_valid].astype(float)
        )

    grid = example.relative_tvt_grid.astype(float)
    radius = config.tvt_radius_ft
    structural = np.zeros(
        (len(STRUCTURAL_ALIGNMENT_CHANNELS), len(prior), len(grid)), dtype=np.float32
    )
    structural[0] = prior[:, None] / radius
    structural[1] = (grid[None, :] - prior[:, None]) / radius
    structural[2] = spread[:, None] / radius
    structural[3] = coverage[:, None]
    structural[4] = np.clip(slope[:, None] / 0.05, -2.0, 2.0)
    structural[5] = min(visible_rmse / radius, 2.0)
    structural[6] = np.clip(
        distance[:, None] / structural_model.config.max_query_distance_ft, 0.0, 2.0
    )
    structural[:, ~example.bin_valid, :] = 0.0

    metadata = dict(example.calibration_metadata)
    metadata.update(
        {
            "structural_excluded_own_well": exclude_well_id is not None,
            "structural_visible_rmse_ft": visible_rmse,
            "structural_mean_coverage": float(np.mean(coverage[example.bin_valid])),
            "structural_median_control_distance_ft": float(
                np.median(distance[example.bin_valid])
            ),
        }
    )
    return replace(
        example,
        image=np.concatenate([example.image, structural], axis=0),
        calibration_metadata=metadata,
    )


def build_structural_fold_cache(
    data_dir: str | Path,
    base_cache_dir: str | Path,
    structural_cache_dir: str | Path,
    fold: int,
    fold_table: pd.DataFrame,
    structural_model: StructuralModel,
    config: AlignmentConfig | None = None,
    force: bool = False,
) -> Path:
    """Построить кэш одного фолда с исключением валидации и LOO обучающих скважин."""

    config = config or AlignmentConfig()
    data_dir, base_cache_dir = Path(data_dir), Path(base_cache_dir)
    fold_dir = Path(structural_cache_dir) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    validation_ids = sorted(
        fold_table.loc[fold_table["fold"] == fold, "well_id"].astype(str).tolist()
    )
    all_ids = sorted(fold_table["well_id"].astype(str).tolist())
    manifest = {
        "schema_version": STRUCTURAL_CACHE_SCHEMA_VERSION,
        "fold": int(fold),
        "validation_well_ids": validation_ids,
        "channels": list(ALL_ALIGNMENT_CHANNELS),
        "formula": "delta_top_minus_delta_z",
        "structural_model": {
            "config": asdict(structural_model.config),
            "formations": list(structural_model.formations),
            "point_counts": {
                formation: int(len(structural_model._values[formation]))
                for formation in structural_model.formations
            },
        },
    }
    manifest_path = fold_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                f"structural cache mismatch in {manifest_path}; use --force-structural-cache"
            )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    fold_model = structural_model.excluding_wells(validation_ids)
    for number, well_id in enumerate(all_ids, start=1):
        output = fold_dir / f"{well_id}.npz"
        if force or not output.exists():
            base = load_alignment_example(base_cache_dir / f"{well_id}.npz")
            horizontal = pd.read_csv(data_dir / f"{well_id}__horizontal_well.csv")
            augmented = augment_with_structural_prior(
                base,
                horizontal,
                fold_model,
                config,
                exclude_well_id=None if well_id in validation_ids else well_id,
            )
            save_alignment_example(augmented, output)
        if number == 1 or number % 25 == 0 or number == len(all_ids):
            print(f"структурный фолд={fold}, кэшировано {number}/{len(all_ids)}: {well_id}", flush=True)
    return fold_dir
