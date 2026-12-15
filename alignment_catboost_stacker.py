"""Безопасная от утечки CatBoost-калибровка траекторий ConvNeXt и PF+FFBSi.

В описании победителя используются фиксированные веса ансамбля, а не CatBoost.
Этот необязательный стекер реализует предложенный пользователем финальный этап
CatBoost без обучения на оцениваемых скважинах: базовые прогнозы являются OOF
внешних фолдов, а стекер кросс-валидируется географически внутри внешнего
валидационного блока.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentExample,
    interpolate_bins_to_rows,
    load_alignment_example,
)
from alignment_particle_filter import _z_offset
from alignment_unet import _numpy_kmeans


STACK_FEATURES = (
    "neural_path",
    "particle_path",
    "midpoint_path",
    "particle_minus_neural",
    "abs_particle_minus_neural",
    "neural_uncertainty",
    "particle_uncertainty",
    "neural_gradient",
    "particle_gradient",
    "neural_curvature",
    "particle_curvature",
    "neural_surface",
    "particle_surface",
    "z_offset",
    "z_gradient",
    "horizontal_position",
    "position_from_ps",
    "horizontal_gr_mean",
    "horizontal_gr_std",
    "horizontal_gr_nan_rate",
    "horizontal_gr_slope",
    "horizontal_gr_fit_rmse",
    "neural_gr_gap",
    "particle_gr_gap",
    "neural_probability_at_neural",
    "neural_probability_at_particle",
    "neural_entropy",
    "pf_probability_at_neural",
    "pf_probability_at_particle",
    "pf_expected_path",
    "pf_posterior_std",
    "pf_entropy",
    "well_path_disagreement",
    "well_particle_uncertainty",
    "well_neural_gr_gap",
    "well_particle_gr_gap",
    "well_x_million_ft",
    "well_y_million_ft",
)

GATE_FEATURES = (
    "mean_abs_disagreement",
    "p90_abs_disagreement",
    "max_abs_disagreement",
    "path_correlation",
    "mean_neural_uncertainty",
    "p90_neural_uncertainty",
    "mean_particle_uncertainty",
    "p90_particle_uncertainty",
    "mean_neural_gr_gap",
    "mean_particle_gr_gap",
    "gr_gap_ratio",
    "mean_neural_entropy",
    "mean_pf_entropy",
    "mean_pf_probability_at_neural",
    "mean_pf_probability_at_particle",
    "mean_abs_neural_gradient",
    "mean_abs_particle_gradient",
    "mean_z_gradient",
    "std_z_gradient",
    "particle_boundary_fraction",
    "target_bins",
    "target_rows",
    "well_x_million_ft",
    "well_y_million_ft",
)


def _gradient(values: np.ndarray, md: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.zeros_like(values, dtype=float)
    coordinate = np.asarray(md, dtype=float)
    if not np.all(np.isfinite(coordinate)) or np.any(np.diff(coordinate) <= 0):
        coordinate = np.arange(len(values), dtype=float)
    return np.gradient(np.asarray(values, dtype=float), coordinate)


def _sample_map_at_path(
    probability: np.ndarray, path: np.ndarray, grid: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    return np.asarray(
        [
            np.interp(float(path[index]), grid, probability[index].astype(float))
            for index in indices
        ],
        dtype=float,
    )


def stack_feature_matrix(
    example: AlignmentExample,
    prediction: dict[str, np.ndarray],
    neural_probability: np.ndarray,
    well_x: float,
    well_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Построить для одной скважины признаки итоговой траектории без кандидатов."""

    indices = np.flatnonzero(example.bin_valid & example.bin_is_target)
    neural = prediction["neural_path"].astype(float)[indices]
    particle = prediction["particle_path"].astype(float)[indices]
    neural_uncertainty = prediction["neural_uncertainty"].astype(float)[indices]
    particle_uncertainty = prediction["particle_uncertainty"].astype(float)[indices]
    particle_probability = prediction["particle_heatmap"].astype(float)
    grid = example.relative_tvt_grid.astype(float)
    z = _z_offset(example)[indices]
    md = example.bin_md[indices].astype(float)
    neural_gradient = _gradient(neural, md)
    particle_gradient = _gradient(particle, md)
    neural_curvature = _gradient(neural_gradient, md)
    particle_curvature = _gradient(particle_gradient, md)
    z_gradient = _gradient(z, md)

    gap_map = example.image[ALIGNMENT_CHANNELS.index("abs_gr_gap")].astype(float)
    neural_gap = np.asarray(
        [np.interp(neural[n], grid, gap_map[index]) for n, index in enumerate(indices)]
    )
    particle_gap = np.asarray(
        [np.interp(particle[n], grid, gap_map[index]) for n, index in enumerate(indices)]
    )
    pf_at_neural = _sample_map_at_path(particle_probability, prediction["neural_path"], grid, indices)
    pf_at_particle = _sample_map_at_path(
        particle_probability, prediction["particle_path"], grid, indices
    )
    pf_expected = particle_probability[indices] @ grid
    pf_variance = particle_probability[indices] @ (grid**2) - pf_expected**2
    pf_std = np.sqrt(np.maximum(pf_variance, 0.0))
    pf_entropy = -np.sum(
        particle_probability[indices]
        * np.log(np.maximum(particle_probability[indices], 1e-12)),
        axis=1,
    ) / math.log(len(grid))
    neural_at_neural = _sample_map_at_path(
        neural_probability, prediction["neural_path"], grid, indices
    )
    neural_at_particle = _sample_map_at_path(
        neural_probability, prediction["particle_path"], grid, indices
    )
    neural_entropy = -np.sum(
        neural_probability[indices]
        * np.log(np.maximum(neural_probability[indices], 1e-12)),
        axis=1,
    ) / math.log(len(grid))
    disagreement = particle - neural
    well_disagreement = float(np.sqrt(np.mean(disagreement**2)))

    height_denominator = max(example.image.shape[1] - 1, 1)
    feature_columns = (
        neural,
        particle,
        0.5 * (neural + particle),
        disagreement,
        np.abs(disagreement),
        neural_uncertainty,
        particle_uncertainty,
        neural_gradient,
        particle_gradient,
        neural_curvature,
        particle_curvature,
        neural + z,
        particle + z,
        z,
        z_gradient,
        indices / height_denominator,
        (indices - example.ps_bin) / height_denominator,
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), indices, 0],
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_std"), indices, 0],
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate"), indices, 0],
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_slope"), indices, 0],
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_fit_rmse"), indices, 0],
        neural_gap,
        particle_gap,
        neural_at_neural,
        neural_at_particle,
        neural_entropy,
        pf_at_neural,
        pf_at_particle,
        pf_expected,
        pf_std,
        pf_entropy,
        np.full(len(indices), well_disagreement),
        np.full(len(indices), float(np.nanmean(particle_uncertainty))),
        np.full(len(indices), float(np.mean(neural_gap))),
        np.full(len(indices), float(np.mean(particle_gap))),
        np.full(len(indices), float(well_x) / 1_000_000.0),
        np.full(len(indices), float(well_y) / 1_000_000.0),
    )
    matrix = np.column_stack(feature_columns).astype(np.float32)
    if matrix.shape[1] != len(STACK_FEATURES):
        raise AssertionError("stack feature schema is inconsistent")
    return matrix, indices


def gate_feature_vector(
    matrix: np.ndarray,
    example: AlignmentExample,
) -> np.ndarray:
    column = {name: matrix[:, index].astype(float) for index, name in enumerate(STACK_FEATURES)}
    disagreement = column["particle_minus_neural"]
    correlation = (
        float(np.corrcoef(column["neural_path"], column["particle_path"])[0, 1])
        if len(matrix) > 2
        and np.std(column["neural_path"]) > 1e-6
        and np.std(column["particle_path"]) > 1e-6
        else 0.0
    )
    grid = example.relative_tvt_grid.astype(float)
    particle = column["particle_path"]
    boundary_margin = 5.0
    boundary_fraction = float(
        np.mean((particle < grid[0] + boundary_margin) | (particle > grid[-1] - boundary_margin))
    )
    neural_gap = float(np.mean(column["neural_gr_gap"]))
    particle_gap = float(np.mean(column["particle_gr_gap"]))
    values = np.asarray(
        [
            np.mean(np.abs(disagreement)),
            np.quantile(np.abs(disagreement), 0.90),
            np.max(np.abs(disagreement)),
            correlation,
            np.mean(column["neural_uncertainty"]),
            np.quantile(column["neural_uncertainty"], 0.90),
            np.mean(column["particle_uncertainty"]),
            np.quantile(column["particle_uncertainty"], 0.90),
            neural_gap,
            particle_gap,
            particle_gap / max(neural_gap, 1e-6),
            np.mean(column["neural_entropy"]),
            np.mean(column["pf_entropy"]),
            np.mean(column["pf_probability_at_neural"]),
            np.mean(column["pf_probability_at_particle"]),
            np.mean(np.abs(column["neural_gradient"])),
            np.mean(np.abs(column["particle_gradient"])),
            np.mean(column["z_gradient"]),
            np.std(column["z_gradient"]),
            boundary_fraction,
            len(matrix),
            np.sum(example.row_count[example.bin_valid & example.bin_is_target]),
            column["well_x_million_ft"][0],
            column["well_y_million_ft"][0],
        ],
        dtype=np.float32,
    )
    if len(values) != len(GATE_FEATURES):
        raise AssertionError("gate feature schema is inconsistent")
    return values


def _optimal_neural_weight(
    neural: np.ndarray,
    particle: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray,
) -> float:
    direction = neural - particle
    denominator = float(np.sum(weights * direction**2))
    if denominator <= 1e-9:
        return 0.5
    numerator = float(np.sum(weights * (truth - particle) * direction))
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def _load_prediction(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "neural_path",
            "neural_uncertainty",
            "particle_path",
            "particle_uncertainty",
            "particle_heatmap",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing prediction arrays: {sorted(missing)}")
        return {key: data[key] for key in required}


def _load_neural_probability(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        probability = data["probability"].astype(np.float32)
    if probability.shape != expected_shape:
        raise ValueError(f"neural probability shape mismatch: {path}")
    return probability


def _row_metrics(
    path: np.ndarray,
    example: AlignmentExample,
    horizontal_path: Path,
) -> tuple[float, int]:
    horizontal = pd.read_csv(horizontal_path).sort_values("MD").reset_index(drop=True)
    uncertainty = np.zeros_like(path, dtype=np.float32)
    rows = interpolate_bins_to_rows(horizontal, example, path, uncertainty)
    truth = horizontal.loc[rows.row_index, "TVT"].to_numpy(float)
    valid = np.isfinite(truth)
    error = rows.TVT_pred.to_numpy(float)[valid] - truth[valid]
    return float(np.sum(error**2)), int(valid.sum())


def train_command(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir)
    prediction_dir = Path(args.prediction_dir)
    neural_map_dir = Path(args.neural_map_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(args.fold_table)
    selected = folds.loc[folds.fold == args.fold].copy().reset_index(drop=True)
    if args.max_wells:
        selected = selected.iloc[: args.max_wells].copy()
    missing = [
        well_id
        for well_id in selected.well_id.astype(str)
        if not (prediction_dir / f"{well_id}.npz").exists()
        or not (neural_map_dir / f"{well_id}.npz").exists()
    ]
    if missing:
        raise FileNotFoundError(f"missing base OOF predictions for {missing[:5]}")

    geo_fold = _numpy_kmeans(
        selected[["X", "Y"]].to_numpy(float),
        min(args.meta_folds, len(selected)),
        args.seed,
    )
    selected["meta_fold"] = geo_fold
    selected[["well_id", "X", "Y", "meta_fold"]].to_csv(
        output_dir / "meta_spatial_folds.csv", index=False
    )

    matrices: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    indices_by_well: dict[str, np.ndarray] = {}
    examples: dict[str, AlignmentExample] = {}
    gate_features: dict[str, np.ndarray] = {}
    gate_targets: dict[str, float] = {}
    gate_weights: dict[str, float] = {}
    for row in selected.itertuples(index=False):
        well_id = str(row.well_id)
        example = load_alignment_example(cache_dir / f"{well_id}.npz")
        prediction = _load_prediction(prediction_dir / f"{well_id}.npz")
        probability = _load_neural_probability(
            neural_map_dir / f"{well_id}.npz", example.target_distribution.shape
        )
        matrix, indices = stack_feature_matrix(
            example, prediction, probability, float(row.X), float(row.Y)
        )
        truth = example.true_tvt_relative[indices].astype(float)
        valid = np.isfinite(truth)
        matrices[well_id] = matrix[valid]
        # Предсказываем поправку к устойчивой ветви со смешиванием 50/50.
        midpoint = 0.5 * (
            prediction["neural_path"][indices].astype(float)
            + prediction["particle_path"][indices].astype(float)
        )
        targets[well_id] = (truth - midpoint)[valid].astype(np.float32)
        weights[well_id] = example.row_count[indices][valid].astype(np.float32)
        indices_by_well[well_id] = indices[valid]
        examples[well_id] = example
        gate_features[well_id] = gate_feature_vector(matrix[valid], example)
        gate_targets[well_id] = _optimal_neural_weight(
            prediction["neural_path"][indices][valid].astype(float),
            prediction["particle_path"][indices][valid].astype(float),
            truth[valid],
            weights[well_id].astype(float),
        )
        gate_weights[well_id] = float(np.sum(weights[well_id]))

    oof_paths: dict[str, np.ndarray] = {}
    gate_oof_paths: dict[str, np.ndarray] = {}
    gate_oof_weights: dict[str, float] = {}
    model_paths = []
    for meta_fold in sorted(selected.meta_fold.unique()):
        train_ids = selected.loc[selected.meta_fold != meta_fold, "well_id"].astype(str)
        validation_ids = selected.loc[selected.meta_fold == meta_fold, "well_id"].astype(str)
        x_train = np.concatenate([matrices[well_id] for well_id in train_ids])
        y_train = np.concatenate([targets[well_id] for well_id in train_ids])
        w_train = np.concatenate([weights[well_id] for well_id in train_ids])
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=args.learning_rate,
            l2_leaf_reg=args.l2_leaf_reg,
            random_seed=args.seed + int(meta_fold),
            verbose=False,
            allow_writing_files=False,
            thread_count=args.thread_count,
        )
        model.fit(x_train, y_train, sample_weight=w_train)
        model_path = output_dir / f"meta_fold_{meta_fold}.cbm"
        model.save_model(model_path)
        model_paths.append(str(model_path))
        for well_id in validation_ids:
            prediction = _load_prediction(prediction_dir / f"{well_id}.npz")
            indices = indices_by_well[well_id]
            midpoint = 0.5 * (
                prediction["neural_path"].astype(float)
                + prediction["particle_path"].astype(float)
            )
            correction = np.clip(
                model.predict(matrices[well_id]),
                -args.max_correction_ft,
                args.max_correction_ft,
            )
            path = np.full_like(midpoint, np.nan, dtype=np.float32)
            path[examples[well_id].ps_bin] = 0.0
            path[indices] = (midpoint[indices] + correction).astype(np.float32)
            oof_paths[well_id] = path

    gate_model_paths = []
    for meta_fold in sorted(selected.meta_fold.unique()):
        train_ids = selected.loc[selected.meta_fold != meta_fold, "well_id"].astype(str)
        validation_ids = selected.loc[selected.meta_fold == meta_fold, "well_id"].astype(str)
        x_train = np.stack([gate_features[well_id] for well_id in train_ids])
        y_train = np.asarray([gate_targets[well_id] for well_id in train_ids], dtype=float)
        w_train = np.asarray([gate_weights[well_id] for well_id in train_ids], dtype=float)
        gate_model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=args.gate_iterations,
            depth=args.gate_depth,
            learning_rate=args.gate_learning_rate,
            l2_leaf_reg=args.gate_l2_leaf_reg,
            random_seed=args.seed + 10_000 + int(meta_fold),
            verbose=False,
            allow_writing_files=False,
            thread_count=args.thread_count,
        )
        gate_model.fit(x_train, y_train, sample_weight=w_train)
        gate_path = output_dir / f"gate_meta_fold_{meta_fold}.cbm"
        gate_model.save_model(gate_path)
        gate_model_paths.append(str(gate_path))
        for well_id in validation_ids:
            neural_weight = float(
                np.clip(gate_model.predict(gate_features[well_id][None])[0], 0.0, 1.0)
            )
            prediction = _load_prediction(prediction_dir / f"{well_id}.npz")
            path = (
                neural_weight * prediction["neural_path"].astype(float)
                + (1.0 - neural_weight) * prediction["particle_path"].astype(float)
            ).astype(np.float32)
            path[examples[well_id].ps_bin] = 0.0
            gate_oof_paths[well_id] = path
            gate_oof_weights[well_id] = neural_weight

    reports = []
    binned_sse = binned_count = row_sse = row_count = 0.0
    gate_binned_sse = gate_binned_count = gate_row_sse = gate_row_count = 0.0
    prediction_output = output_dir / "oof_predictions"
    prediction_output.mkdir(parents=True, exist_ok=True)
    for row in selected.itertuples(index=False):
        well_id = str(row.well_id)
        example = examples[well_id]
        path = oof_paths[well_id]
        indices = indices_by_well[well_id]
        error = path[indices] - example.true_tvt_relative[indices]
        bin_weight = example.row_count[indices].astype(float)
        well_binned_sse = float(np.sum(error**2 * bin_weight))
        well_binned_count = float(np.sum(bin_weight))
        well_row_sse, well_row_count = _row_metrics(
            path, example, data_dir / f"{well_id}__horizontal_well.csv"
        )
        gate_path = gate_oof_paths[well_id]
        gate_error = gate_path[indices] - example.true_tvt_relative[indices]
        gate_well_binned_sse = float(np.sum(gate_error**2 * bin_weight))
        gate_well_row_sse, gate_well_row_count = _row_metrics(
            gate_path, example, data_dir / f"{well_id}__horizontal_well.csv"
        )
        reports.append(
            {
                "well_id": well_id,
                "meta_fold": int(row.meta_fold),
                "rmse_binned_ft": math.sqrt(
                    well_binned_sse / max(well_binned_count, 1.0)
                ),
                "rmse_row_ft": math.sqrt(well_row_sse / max(well_row_count, 1)),
                "gate_neural_weight": gate_oof_weights[well_id],
                "gate_rmse_binned_ft": math.sqrt(
                    gate_well_binned_sse / max(well_binned_count, 1.0)
                ),
                "gate_rmse_row_ft": math.sqrt(
                    gate_well_row_sse / max(gate_well_row_count, 1)
                ),
                "n_rows": well_row_count,
            }
        )
        binned_sse += well_binned_sse
        binned_count += well_binned_count
        row_sse += well_row_sse
        row_count += well_row_count
        gate_binned_sse += gate_well_binned_sse
        gate_binned_count += well_binned_count
        gate_row_sse += gate_well_row_sse
        gate_row_count += gate_well_row_count
        np.savez_compressed(
            prediction_output / f"{well_id}.npz",
            stacked_path=path,
            gate_path=gate_path,
            gate_neural_weight=np.array(gate_oof_weights[well_id], dtype=np.float32),
        )

    pd.DataFrame(reports).to_csv(output_dir / "oof_report.csv", index=False)
    summary = {
        "outer_fold": args.fold,
        "meta_folds": int(selected.meta_fold.nunique()),
        "wells": len(selected),
        "rmse_binned_ft": math.sqrt(binned_sse / max(binned_count, 1.0)),
        "rmse_row_ft": math.sqrt(row_sse / max(row_count, 1.0)),
        "gate_rmse_binned_ft": math.sqrt(
            gate_binned_sse / max(gate_binned_count, 1.0)
        ),
        "gate_rmse_row_ft": math.sqrt(gate_row_sse / max(gate_row_count, 1.0)),
        "n_rows": int(row_count),
        "feature_names": list(STACK_FEATURES),
        "target": "residual_to_equal_neural_particle_blend",
        "models": model_paths,
        "gate_feature_names": list(GATE_FEATURES),
        "gate_target": "per_well_oracle_neural_blend_weight",
        "gate_models": gate_model_paths,
        "max_correction_ft": args.max_correction_ft,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def train_full_gate_command(args: argparse.Namespace) -> None:
    """Кросс-валидировать шлюз скважин по внешним фолдам и обучить рабочую модель."""

    cache_dir = Path(args.cache_dir)
    data_dir = Path(args.data_dir)
    prediction_root = Path(args.prediction_root)
    neural_map_root = Path(args.neural_map_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(args.fold_table).copy()
    folds["well_id"] = folds.well_id.astype(str)
    folds["fold"] = folds.fold.astype(int)

    features: dict[str, np.ndarray] = {}
    targets: dict[str, float] = {}
    weights: dict[str, float] = {}
    for number, row in enumerate(folds.itertuples(index=False), start=1):
        well_id = str(row.well_id)
        fold = int(row.fold)
        example = load_alignment_example(cache_dir / f"{well_id}.npz")
        prediction = _load_prediction(
            prediction_root / f"fold_{fold}" / "predictions" / f"{well_id}.npz"
        )
        probability = _load_neural_probability(
            neural_map_root
            / f"fold_{fold}"
            / "neural_probability_maps"
            / f"{well_id}.npz",
            example.target_distribution.shape,
        )
        matrix, indices = stack_feature_matrix(
            example, prediction, probability, float(row.X), float(row.Y)
        )
        truth = example.true_tvt_relative[indices].astype(float)
        valid = np.isfinite(truth)
        row_weight = example.row_count[indices][valid].astype(float)
        features[well_id] = gate_feature_vector(matrix[valid], example)
        targets[well_id] = _optimal_neural_weight(
            prediction["neural_path"][indices][valid].astype(float),
            prediction["particle_path"][indices][valid].astype(float),
            truth[valid],
            row_weight,
        )
        weights[well_id] = float(np.sum(row_weight))
        if number == 1 or number % 100 == 0 or number == len(folds):
            print(f"Полные признаки шлюза {number}/{len(folds)}", flush=True)

    def new_model(seed: int) -> CatBoostRegressor:
        return CatBoostRegressor(
            loss_function="RMSE",
            iterations=args.gate_iterations,
            depth=args.gate_depth,
            learning_rate=args.gate_learning_rate,
            l2_leaf_reg=args.gate_l2_leaf_reg,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=args.thread_count,
        )

    oof_weights: dict[str, float] = {}
    crossfit_models = []
    for fold in sorted(folds.fold.unique()):
        train_ids = folds.loc[folds.fold != fold, "well_id"].tolist()
        validation_ids = folds.loc[folds.fold == fold, "well_id"].tolist()
        model = new_model(args.seed + int(fold))
        model.fit(
            np.stack([features[well_id] for well_id in train_ids]),
            np.asarray([targets[well_id] for well_id in train_ids]),
            sample_weight=np.asarray([weights[well_id] for well_id in train_ids]),
        )
        model_path = output_dir / f"gate_outer_fold_{fold}.cbm"
        model.save_model(model_path)
        crossfit_models.append(str(model_path))
        validation_features = np.stack(
            [features[well_id] for well_id in validation_ids]
        )
        predicted = np.clip(model.predict(validation_features), 0.0, 1.0)
        oof_weights.update(
            {
                well_id: float(weight)
                for well_id, weight in zip(validation_ids, predicted)
            }
        )

    final_model = new_model(args.seed + 100_000)
    all_ids = folds.well_id.tolist()
    final_model.fit(
        np.stack([features[well_id] for well_id in all_ids]),
        np.asarray([targets[well_id] for well_id in all_ids]),
        sample_weight=np.asarray([weights[well_id] for well_id in all_ids]),
    )
    final_model_path = output_dir / "final_gate.cbm"
    final_model.save_model(final_model_path)

    reports = []
    totals = {
        "fixed": [0.0, 0.0, 0.0, 0.0],
        "gate": [0.0, 0.0, 0.0, 0.0],
    }
    per_fold = {}
    prediction_output = output_dir / "oof_predictions"
    prediction_output.mkdir(parents=True, exist_ok=True)
    for row in folds.itertuples(index=False):
        well_id = str(row.well_id)
        fold = int(row.fold)
        example = load_alignment_example(cache_dir / f"{well_id}.npz")
        prediction = _load_prediction(
            prediction_root / f"fold_{fold}" / "predictions" / f"{well_id}.npz"
        )
        fixed_path = (
            args.neural_weight * prediction["neural_path"].astype(float)
            + (1.0 - args.neural_weight)
            * prediction["particle_path"].astype(float)
        ).astype(np.float32)
        gate_weight = oof_weights[well_id]
        gate_path = (
            gate_weight * prediction["neural_path"].astype(float)
            + (1.0 - gate_weight) * prediction["particle_path"].astype(float)
        ).astype(np.float32)
        fixed_path[example.ps_bin] = gate_path[example.ps_bin] = 0.0
        row_report = {
            "well_id": well_id,
            "fold": fold,
            "gate_neural_weight": gate_weight,
            "oracle_neural_weight": targets[well_id],
        }
        fold_totals = per_fold.setdefault(
            fold,
            {"fixed": [0.0, 0.0, 0.0, 0.0], "gate": [0.0, 0.0, 0.0, 0.0]},
        )
        for name, path in (("fixed", fixed_path), ("gate", gate_path)):
            indices = np.flatnonzero(
                example.bin_valid
                & example.bin_is_target
                & np.isfinite(example.true_tvt_relative)
                & np.isfinite(path)
            )
            bin_weight = example.row_count[indices].astype(float)
            error = path[indices] - example.true_tvt_relative[indices]
            binned_sse = float(np.sum(error**2 * bin_weight))
            binned_count = float(np.sum(bin_weight))
            row_sse, row_count = _row_metrics(
                path,
                example,
                data_dir / f"{well_id}__horizontal_well.csv",
            )
            row_report[f"{name}_rmse_binned_ft"] = math.sqrt(
                binned_sse / max(binned_count, 1.0)
            )
            row_report[f"{name}_rmse_row_ft"] = math.sqrt(
                row_sse / max(row_count, 1)
            )
            for destination in (totals[name], fold_totals[name]):
                destination[0] += binned_sse
                destination[1] += binned_count
                destination[2] += row_sse
                destination[3] += row_count
        reports.append(row_report)
        np.savez_compressed(
            prediction_output / f"{well_id}.npz",
            fixed_path=fixed_path,
            gate_path=gate_path,
            gate_neural_weight=np.array(gate_weight, dtype=np.float32),
        )

    def metrics(values: list[float]) -> dict[str, float | int]:
        return {
            "rmse_binned_ft": math.sqrt(values[0] / max(values[1], 1.0)),
            "rmse_row_ft": math.sqrt(values[2] / max(values[3], 1.0)),
            "n_rows": int(values[3]),
        }

    pd.DataFrame(reports).to_csv(output_dir / "oof_report.csv", index=False)
    summary = {
        "wells": len(folds),
        "outer_folds": int(folds.fold.nunique()),
        "fixed_neural_weight": args.neural_weight,
        "fixed": metrics(totals["fixed"]),
        "crossfit_gate": metrics(totals["gate"]),
        "per_fold": {
            str(fold): {
                "fixed": metrics(values["fixed"]),
                "crossfit_gate": metrics(values["gate"]),
            }
            for fold, values in sorted(per_fold.items())
        },
        "gate_feature_names": list(GATE_FEATURES),
        "gate_target": "per_well_oracle_neural_blend_weight",
        "crossfit_models": crossfit_models,
        "final_model": str(final_model_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _load_catboost_models(pattern: str) -> list[CatBoostRegressor]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no CatBoost models match {pattern}")
    models = []
    for path in paths:
        model = CatBoostRegressor()
        model.load_model(path)
        models.append(model)
    return models


def _load_first_available_model_set(patterns: list[str]) -> list[CatBoostRegressor]:
    for pattern in patterns:
        if glob.glob(pattern):
            return _load_catboost_models(pattern)
    raise FileNotFoundError(f"no CatBoost models match any of: {patterns}")


def predict_command(args: argparse.Namespace) -> None:
    """Применить кросс-валидированные модели CatBoost, усреднив тестовые прогнозы."""

    if not 0.0 <= args.neural_weight <= 1.0:
        raise ValueError("--neural-weight must be in [0, 1]")
    example = load_alignment_example(args.cache)
    prediction = _load_prediction(Path(args.base_prediction))
    neural_probability = _load_neural_probability(
        Path(args.neural_map), example.target_distribution.shape
    )
    horizontal = pd.read_csv(args.horizontal).sort_values("MD").reset_index(drop=True)
    well_x = float(horizontal["X"].median())
    well_y = float(horizontal["Y"].median())
    matrix, indices = stack_feature_matrix(
        example,
        prediction,
        neural_probability,
        well_x,
        well_y,
    )
    midpoint = 0.5 * (
        prediction["neural_path"].astype(float)
        + prediction["particle_path"].astype(float)
    )

    models_dir = Path(args.models_dir)
    stack_paths = sorted(glob.glob(str(models_dir / "meta_fold_*.cbm")))
    if stack_paths:
        stack_models = _load_catboost_models(str(models_dir / "meta_fold_*.cbm"))
        corrections = np.mean(
            [model.predict(matrix) for model in stack_models], axis=0
        )
        corrections = np.clip(
            corrections, -args.max_correction_ft, args.max_correction_ft
        )
        stacked_path = midpoint.astype(np.float32)
        stacked_path[indices] = (midpoint[indices] + corrections).astype(np.float32)
        stacked_path[example.ps_bin] = 0.0
    else:
        if args.method == "stacked":
            raise FileNotFoundError(
                f"{models_dir} has no pointwise meta_fold_*.cbm models"
            )
        stacked_path = midpoint.astype(np.float32)
        stacked_path[example.ps_bin] = 0.0

    gate_models = _load_first_available_model_set(
        [
            str(models_dir / "final_gate.cbm"),
            str(models_dir / "gate_meta_fold_*.cbm"),
            str(models_dir / "gate_outer_fold_*.cbm"),
        ]
    )
    gate_features = gate_feature_vector(matrix, example)
    gate_neural_weight = float(
        np.clip(
            np.mean([model.predict(gate_features[None])[0] for model in gate_models]),
            0.0,
            1.0,
        )
    )
    gate_path = (
        gate_neural_weight * prediction["neural_path"].astype(float)
        + (1.0 - gate_neural_weight) * prediction["particle_path"].astype(float)
    ).astype(np.float32)
    gate_path[example.ps_bin] = 0.0
    fixed_path = (
        args.neural_weight * prediction["neural_path"].astype(float)
        + (1.0 - args.neural_weight) * prediction["particle_path"].astype(float)
    ).astype(np.float32)
    fixed_path[example.ps_bin] = 0.0

    uncertainty_weight = {
        "fixed": float(args.neural_weight),
        "stacked": 0.5,
        "gate": gate_neural_weight,
    }[args.method]
    uncertainty = np.sqrt(
        (uncertainty_weight * prediction["neural_uncertainty"].astype(float)) ** 2
        + (
            (1.0 - uncertainty_weight)
            * prediction["particle_uncertainty"].astype(float)
        )
        ** 2
    ).astype(np.float32)
    paths = {
        "fixed": fixed_path,
        "stacked": stacked_path,
        "gate": gate_path,
    }
    chosen = paths[args.method]
    output = interpolate_bins_to_rows(horizontal, example, chosen, uncertainty)
    for name, path in paths.items():
        rows = interpolate_bins_to_rows(horizontal, example, path, uncertainty)
        output[f"TVT_{name}"] = rows.TVT_pred
    output["catboost_gate_neural_weight"] = gate_neural_weight
    if "TVT" in horizontal and horizontal["TVT"].notna().any():
        truth = horizontal.loc[output.row_index, "TVT"].to_numpy(float)
        valid = np.isfinite(truth)
        if valid.any():
            output["TVT_true"] = truth
            output["error"] = output.TVT_pred - truth
            print(
                f"Построчный RMSE: {np.sqrt(np.mean(output.loc[valid, 'error'] ** 2)):.4f} фута",
                flush=True,
            )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    if args.component_output:
        component_path = Path(args.component_output)
        component_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            component_path,
            fixed_path=fixed_path,
            stacked_path=stacked_path,
            gate_path=gate_path,
            gate_neural_weight=np.array(gate_neural_weight, dtype=np.float32),
        )
    print(destination, flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Cross-fit the final CatBoost path calibrator")
    train.add_argument("--cache-dir", required=True)
    train.add_argument("--data-dir", required=True)
    train.add_argument("--fold-table", required=True)
    train.add_argument("--fold", type=int, required=True)
    train.add_argument("--prediction-dir", required=True)
    train.add_argument("--neural-map-dir", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--meta-folds", type=int, default=5)
    train.add_argument("--iterations", type=int, default=500)
    train.add_argument("--depth", type=int, default=6)
    train.add_argument("--learning-rate", type=float, default=0.04)
    train.add_argument("--l2-leaf-reg", type=float, default=8.0)
    train.add_argument("--max-correction-ft", type=float, default=30.0)
    train.add_argument("--gate-iterations", type=int, default=200)
    train.add_argument("--gate-depth", type=int, default=3)
    train.add_argument("--gate-learning-rate", type=float, default=0.03)
    train.add_argument("--gate-l2-leaf-reg", type=float, default=12.0)
    train.add_argument("--thread-count", type=int, default=-1)
    train.add_argument("--max-wells", type=int)
    train.add_argument("--seed", type=int, default=42)

    full_gate = commands.add_parser(
        "train-full-gate",
        help="Cross-fit the gate across all outer folds and fit its final model",
    )
    full_gate.add_argument("--cache-dir", required=True)
    full_gate.add_argument("--data-dir", required=True)
    full_gate.add_argument("--fold-table", required=True)
    full_gate.add_argument("--prediction-root", required=True)
    full_gate.add_argument("--neural-map-root", required=True)
    full_gate.add_argument("--output-dir", required=True)
    full_gate.add_argument("--neural-weight", type=float, default=0.55)
    full_gate.add_argument("--gate-iterations", type=int, default=200)
    full_gate.add_argument("--gate-depth", type=int, default=3)
    full_gate.add_argument("--gate-learning-rate", type=float, default=0.03)
    full_gate.add_argument("--gate-l2-leaf-reg", type=float, default=12.0)
    full_gate.add_argument("--thread-count", type=int, default=-1)
    full_gate.add_argument("--seed", type=int, default=42)

    prediction = commands.add_parser(
        "predict", help="Apply the optional cross-fitted CatBoost final stage"
    )
    prediction.add_argument("--cache", required=True)
    prediction.add_argument("--horizontal", required=True)
    prediction.add_argument("--base-prediction", required=True)
    prediction.add_argument("--neural-map", required=True)
    prediction.add_argument("--models-dir", required=True)
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--component-output")
    prediction.add_argument(
        "--method", choices=["fixed", "stacked", "gate"], default="fixed"
    )
    prediction.add_argument("--neural-weight", type=float, default=0.50)
    prediction.add_argument("--max-correction-ft", type=float, default=30.0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "train":
        train_command(args)
    elif args.command == "train-full-gate":
        train_full_gate_command(args)
    elif args.command == "predict":
        predict_command(args)


if __name__ == "__main__":
    main()
