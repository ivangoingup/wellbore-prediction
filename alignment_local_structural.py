"""Каналы выравнивания из кросс-валидированных локальных структурных прогнозов."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    AlignmentExample,
    load_alignment_example,
    save_alignment_example,
)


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


LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS: Tuple[str, ...] = (
    "local_structural_prior_relative",
    "candidate_minus_local_structural_prior",
    "local_structural_formation_spread",
    "local_structural_coverage",
    "local_structural_prior_slope",
    "local_structural_visible_rmse",
    "local_structural_control_distance",
)
ALL_LOCAL_ALIGNMENT_CHANNELS: Tuple[str, ...] = (
    ALIGNMENT_CHANNELS + LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS
)
LOCAL_ALIGNMENT_CACHE_SCHEMA_VERSION = 1


def augment_with_local_structural_prediction(
    example: AlignmentExample,
    prediction: LocalPriorPrediction,
    config: AlignmentConfig | None = None,
) -> AlignmentExample:
    """Добавить локальный prior ConvNet, надёжность и каналы расстояния до кандидатов."""

    config = config or AlignmentConfig()
    if prediction.well_id != example.well_id:
        raise ValueError(
            f"prediction well {prediction.well_id} does not match example {example.well_id}"
        )
    expected = len(example.bin_valid)
    arrays = {
        "prior_relative": prediction.prior_relative,
        "formation_spread": prediction.formation_spread,
        "distance_ft": prediction.distance_ft,
        "control_coverage": prediction.control_coverage,
        "bin_md": prediction.bin_md,
    }
    for name, values in arrays.items():
        if len(values) != expected:
            raise ValueError(f"local prediction {name} has {len(values)} bins; expected {expected}")
    prior = np.asarray(prediction.prior_relative, dtype=float).copy()
    valid_prior = np.isfinite(prior) & example.bin_valid
    if not valid_prior[prediction.ps_bin]:
        raise ValueError("local structural prior is invalid at Prediction Start")
    prior -= prior[prediction.ps_bin]
    prior = np.where(valid_prior, prior, 0.0)
    spread = np.nan_to_num(prediction.formation_spread.astype(float), nan=config.tvt_radius_ft)
    coverage = np.clip(prediction.control_coverage.astype(float), 0.0, 1.0)
    distance = np.nan_to_num(
        prediction.distance_ft.astype(float), nan=config.coordinate_scale_ft * 2.0
    )

    slope = np.zeros_like(prior)
    slope_valid = valid_prior & np.isfinite(example.bin_md)
    if slope_valid.sum() >= 2:
        slope[slope_valid] = np.gradient(
            prior[slope_valid], example.bin_md[slope_valid].astype(float)
        )
    visible_relative = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0]
        * config.tvt_radius_ft
    )
    visible_mask = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
    )
    calibration = visible_mask & valid_prior
    residual = visible_relative[calibration] - prior[calibration]
    visible_rmse = (
        float(np.sqrt(np.mean(residual**2))) if len(residual) else config.tvt_radius_ft
    )

    grid = example.relative_tvt_grid.astype(float)
    radius = config.tvt_radius_ft
    structural = np.zeros(
        (len(LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS), expected, len(grid)), dtype=np.float32
    )
    structural[0] = prior[:, None] / radius
    structural[1] = (grid[None, :] - prior[:, None]) / radius
    structural[2] = spread[:, None] / radius
    structural[3] = coverage[:, None]
    structural[4] = np.clip(slope[:, None] / 0.05, -2.0, 2.0)
    structural[5] = min(visible_rmse / radius, 2.0)
    structural[6] = np.clip(
        distance[:, None] / max(config.coordinate_scale_ft, 1.0), 0.0, 2.0
    )
    structural[:, ~example.bin_valid, :] = 0.0
    metadata = dict(example.calibration_metadata)
    metadata.update(
        {
            "local_structural_visible_rmse_ft": visible_rmse,
            "local_structural_mean_coverage": float(np.mean(coverage[example.bin_valid])),
            "local_structural_median_control_distance_ft": float(
                np.median(distance[example.bin_valid])
            ),
            "local_structural_prediction_source": "cross_fitted_or_outer_validation",
        }
    )
    return replace(
        example,
        image=np.concatenate([example.image, structural], axis=0),
        calibration_metadata=metadata,
    )


def build_local_structural_fold_cache(
    base_cache_dir: str | Path,
    prediction_root: str | Path,
    structural_cache_dir: str | Path,
    fold: int,
    fold_table: pd.DataFrame,
    config: AlignmentConfig | None = None,
    force: bool = False,
) -> Path:
    """Материализовать примеры выравнивания из внешних/внутренних кросс-валидированных prior."""

    config = config or AlignmentConfig()
    base_cache_dir = Path(base_cache_dir)
    prediction_dir = Path(prediction_root) / f"fold_{fold}" / "predictions"
    fold_dir = Path(structural_cache_dir) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    all_ids = sorted(fold_table.well_id.astype(str).tolist())
    validation_ids = sorted(
        fold_table.loc[fold_table.fold == fold, "well_id"].astype(str).tolist()
    )
    missing = [well_id for well_id in all_ids if not (prediction_dir / f"{well_id}.npz").exists()]
    if missing:
        raise FileNotFoundError(
            f"local prediction cache is missing {len(missing)} wells; first: {missing[:5]}. "
            "Run local_structural_convnet.py with --inner-folds >= 2."
        )
    signature = hashlib.sha256()
    for well_id in all_ids:
        path = prediction_dir / f"{well_id}.npz"
        stat = path.stat()
        signature.update(
            f"{well_id}:{stat.st_size}:{stat.st_mtime_ns}\n".encode("utf-8")
        )
    manifest = {
        "schema_version": LOCAL_ALIGNMENT_CACHE_SCHEMA_VERSION,
        "fold": int(fold),
        "validation_well_ids": validation_ids,
        "channels": list(ALL_LOCAL_ALIGNMENT_CHANNELS),
        "prediction_root": str(Path(prediction_root).resolve()),
        "prediction_signature": signature.hexdigest(),
        "formula": "delta_top_minus_delta_z",
        "train_prediction_policy": "fixed_epoch_inner_crossfit",
        "validation_prediction_policy": "outer_fold_model",
    }
    manifest_path = fold_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                f"local structural alignment cache mismatch in {manifest_path}; use force"
            )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    reports = []
    for number, well_id in enumerate(all_ids, start=1):
        output = fold_dir / f"{well_id}.npz"
        if force or not output.exists():
            example = load_alignment_example(base_cache_dir / f"{well_id}.npz")
            prediction = load_local_prediction(prediction_dir / f"{well_id}.npz")
            augmented = augment_with_local_structural_prediction(example, prediction, config)
            save_alignment_example(augmented, output)
        else:
            augmented = load_alignment_example(output)
        reports.append({"well_id": well_id, **augmented.calibration_metadata})
        if number == 1 or number % 25 == 0 or number == len(all_ids):
            print(f"Кэш локального структурного выравнивания {number}/{len(all_ids)}: {well_id}", flush=True)
    pd.DataFrame(reports).to_csv(fold_dir / "local_structural_report.csv", index=False)
    return fold_dir
