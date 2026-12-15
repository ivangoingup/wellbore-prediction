"""Учитывающая геологию CatBoost-оценка двумерного выравнивания (абляция v2).

В V2 намеренно удалён дублирующий признак индекса кандидата, доминировавший в
v1. Добавлены абсолютное положение, направление траектории и необязательные
локальные структурные прогнозы без утечки. Сохранённая модель v1 остаётся
полностью читаемой в ``catboost_alignment.py``, поскольку здесь используются
отдельная схема признаков и отдельный CLI.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentExample,
    decode_probability_map,
    interpolate_bins_to_rows,
    load_alignment_example,
)
from alignment_local_structural import LocalPriorPrediction, load_local_prediction
from catboost_alignment import (
    DecoderConfig,
    ModelConfig,
    MOTIF_FEATURES,
    SamplingConfig,
    VISIBLE_TREND_FEATURES,
    _binned_metrics,
    _motif_feature_matrix,
    _visible_trend_feature_matrix,
    decode_viterbi_path,
    scores_to_probability,
)


SCHEMA_VERSION = 2
POSITION_FEATURES: tuple[str, ...] = (
    "horizontal_position",
    "position_from_ps",
)
SPATIAL_FEATURES: tuple[str, ...] = (
    "ps_x_million_ft",
    "ps_y_million_ft",
    "well_azimuth_sin",
    "well_azimuth_cos",
    "tangent_dx_dmd",
    "tangent_dy_dmd",
    "tangent_dz_dmd",
    "tangent_azimuth_sin",
    "tangent_azimuth_cos",
    "trajectory_curvature",
)
LOCAL_PRIOR_FEATURES: tuple[str, ...] = (
    "local_prior_relative",
    "candidate_minus_local_prior",
    "abs_candidate_minus_local_prior",
    "local_prior_slope",
    "local_formation_spread",
    "local_control_coverage",
    "local_control_distance",
    "local_visible_rmse",
)


@dataclass(frozen=True)
class V2Config:
    use_local_structural: bool = False
    hard_motif_candidates: int = 6
    use_candidate_relative: bool = True


@dataclass
class WellContext:
    ps_x_million: float
    ps_y_million: float
    well_azimuth_sin: float
    well_azimuth_cos: float
    tangent_dx_dmd: np.ndarray
    tangent_dy_dmd: np.ndarray
    tangent_dz_dmd: np.ndarray
    tangent_azimuth_sin: np.ndarray
    tangent_azimuth_cos: np.ndarray
    curvature: np.ndarray
    local_prior: LocalPriorPrediction | None = None
    local_prior_slope: np.ndarray | None = None
    local_visible_rmse: float = 0.0


def v2_feature_names(config: V2Config) -> list[str]:
    pixel_channels = [
        channel
        for channel in ALIGNMENT_CHANNELS
        if config.use_candidate_relative or channel != "candidate_relative_tvt"
    ]
    names = (
        pixel_channels
        + list(POSITION_FEATURES)
        + list(SPATIAL_FEATURES)
        + list(MOTIF_FEATURES)
        + list(VISIBLE_TREND_FEATURES)
    )
    if config.use_local_structural:
        names += list(LOCAL_PRIOR_FEATURES)
    return names


def _safe_gradient(values: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values) & np.isfinite(coordinates)
    output = np.zeros(len(values), dtype=np.float32)
    if valid.sum() >= 2:
        output[valid] = np.gradient(values[valid], coordinates[valid]).astype(np.float32)
    return output


def build_well_context(
    example: AlignmentExample,
    horizontal_df: pd.DataFrame,
    local_prediction: LocalPriorPrediction | None = None,
) -> WellContext:
    """Построить пространственный и направленный контекст одной скважины без цели."""

    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True)
    md = horizontal["MD"].to_numpy(dtype=float)
    query_md = example.bin_md.astype(float).copy()
    interpolation_md = np.where(np.isfinite(query_md), query_md, example.ps_md)
    coordinates = {
        name: np.interp(interpolation_md, md, horizontal[name].to_numpy(dtype=float))
        for name in ("X", "Y", "Z")
    }
    for values in coordinates.values():
        values[~example.bin_valid] = np.nan
    ps_row = horizontal.iloc[example.ps_index]
    dx = _safe_gradient(coordinates["X"], query_md)
    dy = _safe_gradient(coordinates["Y"], query_md)
    dz = _safe_gradient(coordinates["Z"], query_md)
    tangent_norm = np.maximum(np.hypot(dx, dy), 1e-8)
    tangent_sin = dy / tangent_norm
    tangent_cos = dx / tangent_norm
    angle = np.unwrap(np.arctan2(tangent_sin, tangent_cos))
    curvature = np.abs(_safe_gradient(angle, query_md))
    target_indices = np.flatnonzero(example.bin_valid & example.bin_is_target)
    end_index = int(target_indices[-1]) if len(target_indices) else example.ps_bin
    global_dx = coordinates["X"][end_index] - float(ps_row["X"])
    global_dy = coordinates["Y"][end_index] - float(ps_row["Y"])
    global_norm = max(float(np.hypot(global_dx, global_dy)), 1e-8)

    local_slope = None
    visible_rmse = 0.0
    if local_prediction is not None:
        if local_prediction.well_id != example.well_id:
            raise ValueError("local structural prediction belongs to a different well")
        prior = local_prediction.prior_relative.astype(float).copy()
        if np.isfinite(prior[example.ps_bin]):
            prior -= prior[example.ps_bin]
        local_slope = _safe_gradient(prior, query_md)
        visible_relative = (
            example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0]
            * max(abs(float(example.relative_tvt_grid[0])), float(example.relative_tvt_grid[-1]))
        )
        visible_mask = (
            example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
        ) & np.isfinite(prior)
        if visible_mask.any():
            visible_rmse = float(
                np.sqrt(np.mean((visible_relative[visible_mask] - prior[visible_mask]) ** 2))
            )

    return WellContext(
        ps_x_million=float(ps_row["X"]) / 1_000_000.0,
        ps_y_million=float(ps_row["Y"]) / 1_000_000.0,
        well_azimuth_sin=float(global_dy / global_norm),
        well_azimuth_cos=float(global_dx / global_norm),
        tangent_dx_dmd=dx,
        tangent_dy_dmd=dy,
        tangent_dz_dmd=dz,
        tangent_azimuth_sin=tangent_sin.astype(np.float32),
        tangent_azimuth_cos=tangent_cos.astype(np.float32),
        curvature=curvature,
        local_prior=local_prediction,
        local_prior_slope=local_slope,
        local_visible_rmse=visible_rmse,
    )


def _local_prior_matrix(
    example: AlignmentExample,
    context: WellContext,
    bin_index: int,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    prediction = context.local_prior
    if prediction is None or context.local_prior_slope is None:
        raise ValueError("v2 schema expects a local structural prediction")
    radius = max(abs(float(example.relative_tvt_grid[0])), float(example.relative_tvt_grid[-1]))
    prior = prediction.prior_relative.astype(float)
    prior = prior - prior[example.ps_bin] if np.isfinite(prior[example.ps_bin]) else prior
    prior_value = float(np.nan_to_num(prior[bin_index], nan=0.0))
    candidates = example.relative_tvt_grid[candidate_indices].astype(float)
    gap = (candidates - prior_value) / radius
    output = np.empty((len(candidate_indices), len(LOCAL_PRIOR_FEATURES)), dtype=np.float32)
    output[:, 0] = prior_value / radius
    output[:, 1] = gap
    output[:, 2] = np.abs(gap)
    output[:, 3] = float(context.local_prior_slope[bin_index])
    output[:, 4] = float(np.nan_to_num(prediction.formation_spread[bin_index], nan=radius)) / radius
    output[:, 5] = float(np.clip(prediction.control_coverage[bin_index], 0.0, 1.0))
    output[:, 6] = float(np.nan_to_num(prediction.distance_ft[bin_index], nan=50_000.0)) / 50_000.0
    output[:, 7] = context.local_visible_rmse / radius
    return output


def candidate_feature_matrix(
    example: AlignmentExample,
    context: WellContext,
    bin_index: int,
    candidate_indices: np.ndarray,
    config: V2Config,
) -> np.ndarray:
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    pixel_indices = [
        index
        for index, channel in enumerate(ALIGNMENT_CHANNELS)
        if config.use_candidate_relative or channel != "candidate_relative_tvt"
    ]
    pixels = example.image[pixel_indices, bin_index][:, candidate_indices].T.astype(np.float32)
    h_den = max(example.image.shape[1] - 1, 1)
    position = np.empty((len(candidate_indices), len(POSITION_FEATURES)), dtype=np.float32)
    position[:, 0] = bin_index / h_den
    position[:, 1] = (bin_index - example.ps_bin) / h_den
    spatial_values = np.array(
        [
            context.ps_x_million,
            context.ps_y_million,
            context.well_azimuth_sin,
            context.well_azimuth_cos,
            context.tangent_dx_dmd[bin_index],
            context.tangent_dy_dmd[bin_index],
            context.tangent_dz_dmd[bin_index],
            context.tangent_azimuth_sin[bin_index],
            context.tangent_azimuth_cos[bin_index],
            context.curvature[bin_index],
        ],
        dtype=np.float32,
    )
    spatial = np.repeat(spatial_values[None], len(candidate_indices), axis=0)
    blocks = [
        pixels,
        position,
        spatial,
        _motif_feature_matrix(example, bin_index, candidate_indices),
        _visible_trend_feature_matrix(example, bin_index, candidate_indices),
    ]
    if config.use_local_structural:
        blocks.append(_local_prior_matrix(example, context, bin_index, candidate_indices))
    return np.concatenate(blocks, axis=1)


def _sample_indices_v2(
    example: AlignmentExample,
    bin_index: int,
    truth_index: int,
    sampling: SamplingConfig,
    config: V2Config,
    rng: np.random.Generator,
) -> np.ndarray:
    width = example.image.shape[2]
    selected: set[int] = set()
    for offset in range(-sampling.near_radius_bins, sampling.near_radius_bins + 1):
        selected.add(int(np.clip(truth_index + offset, 0, width - 1)))
    gr_gap = example.image[ALIGNMENT_CHANNELS.index("abs_gr_gap"), bin_index]
    selected.update(np.argsort(gr_gap)[: sampling.hard_gr_candidates].astype(int).tolist())
    if config.hard_motif_candidates:
        candidates = np.arange(width, dtype=np.int64)
        motif = _motif_feature_matrix(example, bin_index, candidates)
        motif_mae = motif[:, 1::4].min(axis=1)
        selected.update(
            np.argsort(motif_mae)[: config.hard_motif_candidates].astype(int).tolist()
        )
    desired = max(sampling.candidates_per_bin, len(selected))
    # Стратифицированные глобальные отрицательные примеры дают каждому запросу
    # детерминированное покрытие всей сетки инференса и уменьшают случайный сдвиг sampled-softmax.
    remaining = desired - len(selected)
    if remaining > 0:
        edges = np.linspace(0, width, remaining + 1, dtype=int)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                selected.add(int(rng.integers(lo, hi)))
    if len(selected) < desired:
        available = np.setdiff1d(np.arange(width), np.fromiter(selected, dtype=int))
        selected.update(rng.choice(available, min(desired - len(selected), len(available)), replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def sampled_rows_v2(
    example: AlignmentExample,
    context: WellContext,
    sampling: SamplingConfig,
    config: V2Config,
    group_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(sampling.seed + sum(map(ord, example.well_id)))
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    grid = example.relative_tvt_grid.astype(float)
    active = example.bin_valid & np.isfinite(example.true_tvt_relative)
    if not sampling.include_visible:
        active &= example.bin_is_target
    group = int(group_offset)
    for bin_index in np.flatnonzero(active):
        truth = float(example.true_tvt_relative[bin_index])
        if not grid[0] <= truth <= grid[-1]:
            continue
        truth_index = int(np.argmin(np.abs(grid - truth)))
        indices = _sample_indices_v2(example, int(bin_index), truth_index, sampling, config, rng)
        relevance = np.exp(-np.abs(grid[indices] - truth) / max(sampling.target_temperature_ft, 1e-6)).astype(np.float32)
        x_parts.append(candidate_feature_matrix(example, context, int(bin_index), indices, config))
        y_parts.append(relevance)
        group_parts.append(np.full(len(indices), group, dtype=np.int64))
        weight = max(float(example.row_count[bin_index]), 1.0)
        if not example.bin_is_target[bin_index]:
            weight *= 0.2
        weight_parts.append(np.full(len(indices), weight, dtype=np.float32))
        group += 1
    if not x_parts:
        return (
            np.empty((0, len(v2_feature_names(config))), np.float32),
            np.empty(0, np.float32),
            np.empty(0, np.int64),
            np.empty(0, np.float32),
        )
    return tuple(map(np.concatenate, (x_parts, y_parts, group_parts, weight_parts)))  # type: ignore[return-value]


def _local_path(root: str | Path | None, fold: int, well_id: str) -> Path | None:
    if root is None:
        return None
    return Path(root) / f"fold_{fold}" / "predictions" / f"{well_id}.npz"


def load_context(
    example: AlignmentExample,
    data_dir: str | Path,
    local_root: str | Path | None,
    fold: int,
) -> WellContext:
    horizontal = pd.read_csv(Path(data_dir) / f"{example.well_id}__horizontal_well.csv")
    path = _local_path(local_root, fold, example.well_id)
    local = load_local_prediction(path) if path is not None else None
    return build_well_context(example, horizontal, local)


def build_pool(
    cache_dir: str | Path,
    data_dir: str | Path,
    well_ids: Iterable[str],
    sampling: SamplingConfig,
    config: V2Config,
    fold: int,
    local_root: str | Path | None,
) -> Pool:
    matrices, labels, groups, weights = [], [], [], []
    group_offset = 0
    ids = list(well_ids)
    for number, well_id in enumerate(ids, 1):
        example = load_alignment_example(Path(cache_dir) / f"{well_id}.npz")
        context = load_context(example, data_dir, local_root, fold)
        x, y, group, weight = sampled_rows_v2(example, context, sampling, config, group_offset)
        if len(y):
            matrices.append(x); labels.append(y); groups.append(group); weights.append(weight)
            group_offset = int(group[-1]) + 1
        if number == 1 or number % 50 == 0 or number == len(ids):
            print(f"v2: данные ранжирования, скважин {number}/{len(ids)}", flush=True)
    if not matrices:
        raise RuntimeError("no v2 ranking rows")
    return Pool(
        np.concatenate(matrices), label=np.concatenate(labels),
        group_id=np.concatenate(groups), group_weight=np.concatenate(weights),
        feature_names=v2_feature_names(config),
    )


def predict_map(
    model: CatBoostRanker,
    example: AlignmentExample,
    context: WellContext,
    config: V2Config,
    temperature: float,
) -> np.ndarray:
    height, width = example.image.shape[1:]
    scores = np.zeros((height, width), dtype=np.float32)
    candidates = np.arange(width, dtype=np.int64)
    for bin_index in np.flatnonzero(example.bin_valid):
        scores[bin_index] = model.predict(
            candidate_feature_matrix(example, context, int(bin_index), candidates, config)
        )
    probability = scores_to_probability(scores, temperature)
    probability[~example.bin_valid] = 1.0 / width
    return probability


def evaluate(
    model: CatBoostRanker,
    cache_dir: str | Path,
    data_dir: str | Path,
    ids: Iterable[str],
    config: V2Config,
    decoder: DecoderConfig,
    fold: int,
    local_root: str | Path | None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    report, binned_sse, row_sse, binned_count, row_count = [], 0.0, 0.0, 0.0, 0
    ids = list(ids)
    for number, well_id in enumerate(ids, 1):
        example = load_alignment_example(Path(cache_dir) / f"{well_id}.npz")
        context = load_context(example, data_dir, local_root, fold)
        probability = predict_map(model, example, context, config, decoder.probability_temperature)
        relative, uncertainty = decode_probability_map(probability, example)
        bs, bn = _binned_metrics(relative, example)
        horizontal = pd.read_csv(Path(data_dir) / f"{well_id}__horizontal_well.csv")
        rows = interpolate_bins_to_rows(horizontal, example, relative, uncertainty)
        ordered = horizontal.sort_values("MD").reset_index(drop=True)
        truth = ordered.loc[rows.row_index, "TVT"].to_numpy(float)
        valid = np.isfinite(truth)
        error = rows.TVT_pred.to_numpy(float)[valid] - truth[valid]
        rs = float(np.sum(error**2)); rn = int(valid.sum())
        report.append({"well_id": well_id, "rmse_binned_ft": math.sqrt(bs/max(bn,1)), "rmse_row_ft": math.sqrt(rs/max(rn,1)), "n_rows": rn})
        binned_sse += bs; binned_count += bn; row_sse += rs; row_count += rn
        if number == 1 or number % 20 == 0 or number == len(ids):
            print(f"v2: оценено скважин {number}/{len(ids)}", flush=True)
    summary = {"rmse_binned_ft": math.sqrt(binned_sse/max(binned_count,1)), "rmse_row_ft": math.sqrt(row_sse/max(row_count,1)), "n_rows": row_count}
    return pd.DataFrame(report), summary


def train_command(args: argparse.Namespace) -> None:
    folds = pd.read_csv(args.fold_table)
    train_ids = folds.loc[folds.fold != args.fold, "well_id"].astype(str).tolist()
    val_ids = folds.loc[folds.fold == args.fold, "well_id"].astype(str).tolist()
    if args.max_train_wells: train_ids = train_ids[:args.max_train_wells]
    if args.max_val_wells: val_ids = val_ids[:args.max_val_wells]
    all_ids = train_ids + val_ids
    missing_cache = [
        well_id
        for well_id in all_ids
        if not (Path(args.cache_dir) / f"{well_id}.npz").exists()
    ]
    if missing_cache:
        raise FileNotFoundError(
            f"alignment cache is missing {len(missing_cache)} wells; first: "
            f"{missing_cache[:5]}. Rebuild it with `alignment_unet.py cache`."
        )
    if args.local_structural_predictions:
        missing_local = [
            well_id
            for well_id in all_ids
            if not _local_path(
                args.local_structural_predictions, args.fold, well_id
            ).exists()
        ]
        if missing_local:
            raise FileNotFoundError(
                f"cross-fitted local structural predictions are missing for "
                f"{len(missing_local)} wells; first: {missing_local[:5]}. "
                "Restore the structural run or rerun local_structural_convnet.py."
            )
    config = V2Config(
        use_local_structural=bool(args.local_structural_predictions),
        hard_motif_candidates=args.hard_motif_candidates,
        use_candidate_relative=not args.drop_candidate_relative,
    )
    sampling = SamplingConfig(candidates_per_bin=args.candidates_per_bin, near_radius_bins=args.near_radius_bins, hard_gr_candidates=args.hard_gr_candidates, target_temperature_ft=args.target_temperature_ft, include_visible=not args.target_only, seed=args.seed)
    decoder = DecoderConfig(probability_temperature=args.probability_temperature)
    output = Path(args.output_dir) / f"fold_{args.fold}"; output.mkdir(parents=True, exist_ok=True)
    train_pool = build_pool(args.cache_dir, args.data_dir, train_ids, sampling, config, args.fold, args.local_structural_predictions)
    eval_sampling = SamplingConfig(**{**asdict(sampling), "seed": sampling.seed + 10_000})
    eval_pool = build_pool(args.cache_dir, args.data_dir, val_ids, eval_sampling, config, args.fold, args.local_structural_predictions)
    model = CatBoostRanker(loss_function="QuerySoftMax", eval_metric="QuerySoftMax", iterations=args.iterations, learning_rate=args.learning_rate, depth=args.depth, l2_leaf_reg=args.l2_leaf_reg, random_seed=args.seed, thread_count=args.thread_count, random_strength=0.5, od_type="Iter", od_wait=args.early_stopping_rounds, verbose=args.verbose, allow_writing_files=False)
    model.fit(train_pool, eval_set=eval_pool, use_best_model=True)
    model.save_model(output / "model.cbm")
    report, summary = evaluate(model, args.cache_dir, args.data_dir, val_ids, config, decoder, args.fold, args.local_structural_predictions)
    report["fold"] = args.fold; report.to_csv(output / "validation_report.csv", index=False)
    metadata = {"schema_version": SCHEMA_VERSION, "feature_names": v2_feature_names(config), "v2_config": asdict(config), "sampling_config": asdict(sampling), "decoder_config": asdict(decoder), "fold": args.fold, "local_structural_predictions": args.local_structural_predictions, "best_iteration": model.get_best_iteration(), "train_wells": len(train_ids), "validation_wells": len(val_ids), "validation": summary}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps(summary, indent=2)); print(output / "model.cbm")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    train = command.add_parser("train")
    train.add_argument("--data-dir", default="train"); train.add_argument("--cache-dir", default="alignment_cache")
    train.add_argument("--fold-table", required=True); train.add_argument("--output-dir", default="alignment_runs/catboost_2d_v2")
    train.add_argument("--fold", type=int, default=0); train.add_argument("--local-structural-predictions")
    train.add_argument("--max-train-wells", type=int); train.add_argument("--max-val-wells", type=int)
    train.add_argument("--candidates-per-bin", type=int, default=24); train.add_argument("--near-radius-bins", type=int, default=6)
    train.add_argument("--hard-gr-candidates", type=int, default=6); train.add_argument("--hard-motif-candidates", type=int, default=6)
    train.add_argument("--drop-candidate-relative", action="store_true")
    train.add_argument("--target-temperature-ft", type=float, default=1.5); train.add_argument("--target-only", action="store_true")
    train.add_argument("--iterations", type=int, default=700); train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--depth", type=int, default=8); train.add_argument("--l2-leaf-reg", type=float, default=8.0)
    train.add_argument("--seed", type=int, default=42); train.add_argument("--thread-count", type=int, default=-1)
    train.add_argument("--early-stopping-rounds", type=int, default=75); train.add_argument("--verbose", type=int, default=50)
    train.add_argument("--probability-temperature", type=float, default=1.0)
    train.set_defaults(func=train_command)
    return parser


def main() -> None:
    args = build_parser().parse_args(); args.func(args)


if __name__ == "__main__":
    main()
