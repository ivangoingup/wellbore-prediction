"""Оценка CatBoost для двумерного выравнивания «горизонтальная позиция × кандидат TVT».

В отличие от прежней поточечной модели dTVT этот модуль не интегрирует локальные
приращения. CatBoost ранжирует кандидаты TVT для каждого горизонтального бина,
оценки нормализуются в карту вероятностей выравнивания, а декодер Витерби
извлекает непрерывную, но не обязательно монотонную траекторию.

Модуль использует защищённый от утечки ``alignment_cache``, созданный командой
``alignment_unet.py cache``, поэтому его геометрия, канонизация GR, фолды и
интерполяция по строкам полностью совпадают с нейросетевой моделью.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentExample,
    decode_probability_map,
    discover_well_pairs,
    interpolate_bins_to_rows,
    load_alignment_example,
)
from alignment_unet import make_spatial_folds


EXTRA_FEATURES: tuple[str, ...] = (
    "horizontal_position",
    "position_from_ps",
    "candidate_index_position",
)

# CatBoost видит по одному пикселю выравнивания и не может самостоятельно выучить
# двумерные свёрточные мотивы. Признаки гипотез наклона раскрывают локальный шаблон
# сопоставления GR с опорной скважиной, который CNN получила бы из рецептивного
# поля. Представлены оба знака и нулевой наклон; развороты допустимы, поскольку
# гипотеза выбирается независимо для каждого бина.
MOTIF_SLOPES_FT_PER_BIN: tuple[float, ...] = (
    -4.0,
    -2.0,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    2.0,
    4.0,
)
MOTIF_OFFSETS: tuple[int, ...] = (-4, -2, -1, 0, 1, 2, 4)
MOTIF_FEATURES: tuple[str, ...] = tuple(
    f"motif_{metric}_slope_{str(slope).replace('-', 'm').replace('.', 'p')}"
    for slope in MOTIF_SLOPES_FT_PER_BIN
    for metric in ("rmse", "mae", "corr", "coverage")
)
VISIBLE_TREND_WINDOWS: tuple[int, ...] = (4, 8, 16, 32)
VISIBLE_TREND_FEATURES: tuple[str, ...] = tuple(
    f"visible_trend_{metric}_w{window}"
    for window in VISIBLE_TREND_WINDOWS
    for metric in ("signed_gap", "abs_gap", "slope")
)


@dataclass(frozen=True)
class SamplingConfig:
    candidates_per_bin: int = 24
    near_radius_bins: int = 6
    hard_gr_candidates: int = 6
    target_temperature_ft: float = 1.5
    include_visible: bool = True
    seed: int = 42


@dataclass(frozen=True)
class DecoderConfig:
    probability_temperature: float = 1.0
    transition_scale_ft: float = 2.0
    transition_weight: float = 0.35
    max_step_ft: float = 8.0
    anchor_weight: float = 2.0
    emission_floor: float = 1e-9


@dataclass(frozen=True)
class ModelConfig:
    iterations: int = 1200
    learning_rate: float = 0.05
    depth: int = 8
    l2_leaf_reg: float = 8.0
    random_seed: int = 42
    thread_count: int = -1


def feature_names(channels: Sequence[str] = ALIGNMENT_CHANNELS) -> list[str]:
    return (
        list(channels)
        + list(EXTRA_FEATURES)
        + list(MOTIF_FEATURES)
        + list(VISIBLE_TREND_FEATURES)
    )


def _visible_trend_feature_matrix(
    example: AlignmentExample,
    bin_index: int,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    """Расстояние кандидата до нескольких экстраполяций локального тренда по префиксу."""

    relative = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0]
        * max(abs(float(example.relative_tvt_grid[0])), float(example.relative_tvt_grid[-1]))
    ).astype(float)
    visible_mask = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
    ) & np.isfinite(example.bin_md)
    visible_indices = np.flatnonzero(visible_mask & (np.arange(len(visible_mask)) <= example.ps_bin))
    grid = example.relative_tvt_grid[candidate_indices].astype(float)
    radius = max(abs(float(example.relative_tvt_grid[0])), float(example.relative_tvt_grid[-1]))
    output = np.zeros((len(candidate_indices), len(VISIBLE_TREND_FEATURES)), dtype=np.float32)
    query_md = float(example.bin_md[bin_index]) if np.isfinite(example.bin_md[bin_index]) else example.ps_md

    for number, window in enumerate(VISIBLE_TREND_WINDOWS):
        chosen = visible_indices[-window:]
        slope = 0.0
        intercept_at_ps = 0.0
        if len(chosen) >= 2:
            md = example.bin_md[chosen].astype(float) - example.ps_md
            values = relative[chosen]
            slope, intercept_at_ps = np.polyfit(md, values, 1)
            # Концы префикса могут быть шумными; физически невозможные экстраполяции
            # тренда должны оставаться слабым признаком, а не уходить в бесконечность.
            slope = float(np.clip(slope, -0.05, 0.05))
            intercept_at_ps = float(np.clip(intercept_at_ps, -10.0, 10.0))
        prior = float(np.clip(intercept_at_ps + slope * (query_md - example.ps_md), -2 * radius, 2 * radius))
        gap = (grid - prior) / radius
        base = number * 3
        output[:, base] = gap.astype(np.float32)
        output[:, base + 1] = np.abs(gap).astype(np.float32)
        output[:, base + 2] = slope
    return output


def _motif_feature_matrix(
    example: AlignmentExample,
    bin_index: int,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    """Совместимость мотивов GR при нескольких локальных гипотезах dTVT/бин."""

    h_gr = example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), :, 0].astype(float)
    h_nan = example.image[
        ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate"), :, 0
    ].astype(float)
    tw_gr = example.image[ALIGNMENT_CHANNELS.index("typewell_gr_norm"), 0].astype(float)
    tw_missing = example.image[
        ALIGNMENT_CHANNELS.index("typewell_missing_or_outside"), 0
    ].astype(bool)
    grid_step = float(np.median(np.diff(example.relative_tvt_grid)))
    count = len(candidate_indices)
    output = np.zeros((count, len(MOTIF_FEATURES)), dtype=np.float32)

    for slope_number, slope in enumerate(MOTIF_SLOPES_FT_PER_BIN):
        sum_w = np.zeros(count, dtype=float)
        sum_abs = np.zeros(count, dtype=float)
        sum_sq = np.zeros(count, dtype=float)
        sum_h = np.zeros(count, dtype=float)
        sum_t = np.zeros(count, dtype=float)
        sum_h2 = np.zeros(count, dtype=float)
        sum_t2 = np.zeros(count, dtype=float)
        sum_ht = np.zeros(count, dtype=float)
        for offset in MOTIF_OFFSETS:
            h_index = bin_index + offset
            if h_index < 0 or h_index >= len(h_gr) or not example.bin_valid[h_index]:
                continue
            shifted = candidate_indices + int(round(slope * offset / grid_step))
            valid = (shifted >= 0) & (shifted < len(tw_gr))
            clipped = np.clip(shifted, 0, len(tw_gr) - 1)
            valid &= ~tw_missing[clipped]
            weight = valid.astype(float) * max(1.0 - h_nan[h_index], 0.0)
            horizontal_value = h_gr[h_index]
            typewell_value = tw_gr[clipped]
            delta = horizontal_value - typewell_value
            sum_w += weight
            sum_abs += weight * np.abs(delta)
            sum_sq += weight * delta**2
            sum_h += weight * horizontal_value
            sum_t += weight * typewell_value
            sum_h2 += weight * horizontal_value**2
            sum_t2 += weight * typewell_value**2
            sum_ht += weight * horizontal_value * typewell_value

        denominator = np.maximum(sum_w, 1e-6)
        mean_h = sum_h / denominator
        mean_t = sum_t / denominator
        covariance = sum_ht / denominator - mean_h * mean_t
        variance_h = np.maximum(sum_h2 / denominator - mean_h**2, 0.0)
        variance_t = np.maximum(sum_t2 / denominator - mean_t**2, 0.0)
        corr = covariance / np.sqrt(np.maximum(variance_h * variance_t, 1e-8))
        corr[sum_w < 3.0] = 0.0
        base = slope_number * 4
        output[:, base] = np.sqrt(sum_sq / denominator).astype(np.float32)
        output[:, base + 1] = (sum_abs / denominator).astype(np.float32)
        output[:, base + 2] = np.clip(corr, -1.0, 1.0).astype(np.float32)
        output[:, base + 3] = (sum_w / len(MOTIF_OFFSETS)).astype(np.float32)
    return output


def _candidate_feature_matrix(
    example: AlignmentExample,
    bin_index: int,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    """Извлечь признаки пикселя и явные нормализованные координаты сетки."""

    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    pixels = example.image[:, bin_index, candidate_indices].T.astype(np.float32)
    h_den = max(example.image.shape[1] - 1, 1)
    w_den = max(example.image.shape[2] - 1, 1)
    extra = np.empty((len(candidate_indices), len(EXTRA_FEATURES)), dtype=np.float32)
    extra[:, 0] = bin_index / h_den
    extra[:, 1] = (bin_index - example.ps_bin) / h_den
    extra[:, 2] = candidate_indices / w_den
    motif = _motif_feature_matrix(example, bin_index, candidate_indices)
    visible_trend = _visible_trend_feature_matrix(example, bin_index, candidate_indices)
    return np.concatenate([pixels, extra, motif, visible_trend], axis=1)


def _sample_candidate_indices(
    example: AlignmentExample,
    bin_index: int,
    truth_index: int,
    config: SamplingConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    width = example.image.shape[2]
    selected: set[int] = {truth_index}
    for offset in range(-config.near_radius_bins, config.near_radius_bins + 1):
        selected.add(int(np.clip(truth_index + offset, 0, width - 1)))

    if "abs_gr_gap" in ALIGNMENT_CHANNELS and config.hard_gr_candidates > 0:
        gr_index = ALIGNMENT_CHANNELS.index("abs_gr_gap")
        gap = example.image[gr_index, bin_index].astype(float)
        selected.update(
            np.argsort(gap, kind="stable")[: config.hard_gr_candidates].astype(int).tolist()
        )

    desired = max(config.candidates_per_bin, len(selected))
    if len(selected) < desired:
        available = np.setdiff1d(
            np.arange(width, dtype=np.int64), np.fromiter(selected, dtype=np.int64)
        )
        take = min(desired - len(selected), len(available))
        if take:
            selected.update(rng.choice(available, size=take, replace=False).astype(int).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def sampled_training_rows(
    example: AlignmentExample,
    config: SamplingConfig,
    group_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Построить выборочные запросы ранжирования для одной кэшированной скважины.

    Каждый активный горизонтальный бин — отдельный запрос CatBoost. Его кандидаты
    включают истинную окрестность, сложные отрицательные примеры по GR и случайные
    глобальные отрицательные примеры.
    """

    rng = np.random.default_rng(config.seed + sum(map(ord, example.well_id)))
    rows: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    next_group = int(group_offset)
    grid = example.relative_tvt_grid.astype(float)

    active = example.bin_valid & np.isfinite(example.true_tvt_relative)
    if not config.include_visible:
        active &= example.bin_is_target
    for bin_index in np.flatnonzero(active):
        truth = float(example.true_tvt_relative[bin_index])
        if truth < grid[0] or truth > grid[-1]:
            continue
        truth_index = int(np.argmin(np.abs(grid - truth)))
        indices = _sample_candidate_indices(example, bin_index, truth_index, config, rng)
        relevance = np.exp(
            -np.abs(grid[indices] - truth) / max(config.target_temperature_ft, 1e-6)
        ).astype(np.float32)
        rows.append(_candidate_feature_matrix(example, int(bin_index), indices))
        targets.append(relevance)
        groups.append(np.full(len(indices), next_group, dtype=np.int64))
        group_weight = max(float(example.row_count[bin_index]), 1.0)
        if not example.bin_is_target[bin_index]:
            group_weight *= 0.2
        weights.append(np.full(len(indices), group_weight, dtype=np.float32))
        next_group += 1

    if not rows:
        width = len(feature_names())
        return (
            np.empty((0, width), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )
    return (
        np.concatenate(rows),
        np.concatenate(targets),
        np.concatenate(groups),
        np.concatenate(weights),
    )


def build_training_pool(
    cache_dir: str | Path,
    well_ids: Iterable[str],
    config: SamplingConfig,
) -> Pool:
    cache_dir = Path(cache_dir)
    matrices: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    group_weights: list[np.ndarray] = []
    group_offset = 0
    selected_ids = list(well_ids)
    for number, well_id in enumerate(selected_ids, start=1):
        example = load_alignment_example(cache_dir / f"{well_id}.npz")
        x, y, group, weight = sampled_training_rows(example, config, group_offset)
        if len(y):
            matrices.append(x)
            labels.append(y)
            groups.append(group)
            group_weights.append(weight)
            group_offset = int(group[-1]) + 1
        if number == 1 or number % 50 == 0 or number == len(selected_ids):
            print(f"Данные ранжирования: скважин {number}/{len(selected_ids)}", flush=True)
    if not matrices:
        raise RuntimeError("no ranking rows were constructed")
    return Pool(
        np.concatenate(matrices),
        label=np.concatenate(labels),
        group_id=np.concatenate(groups),
        group_weight=np.concatenate(group_weights),
        feature_names=feature_names(),
    )


def scores_to_probability(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    scores = scores / max(float(temperature), 1e-6)
    scores -= np.nanmax(scores, axis=1, keepdims=True)
    probability = np.exp(np.clip(scores, -80.0, 0.0))
    probability /= np.maximum(probability.sum(axis=1, keepdims=True), 1e-12)
    return probability.astype(np.float32)


def predict_probability_map(
    model: CatBoostRanker,
    example: AlignmentExample,
    temperature: float = 1.0,
) -> np.ndarray:
    height, width = example.image.shape[1:]
    scores = np.zeros((height, width), dtype=np.float32)
    candidates = np.arange(width, dtype=np.int64)
    for bin_index in np.flatnonzero(example.bin_valid):
        matrix = _candidate_feature_matrix(example, int(bin_index), candidates)
        scores[bin_index] = np.asarray(model.predict(matrix), dtype=np.float32)
    probability = scores_to_probability(scores, temperature)
    probability[~example.bin_valid] = 1.0 / width
    return probability


def decode_viterbi_path(
    probability: np.ndarray,
    example: AlignmentExample,
    config: DecoderConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Декодировать гладкую немонотонную целевую траекторию максимальной вероятности."""

    config = config or DecoderConfig()
    probability = np.asarray(probability, dtype=float)
    expected_shape = (example.image.shape[1], example.image.shape[2])
    if probability.shape != expected_shape:
        raise ValueError(f"probability shape {probability.shape} != {expected_shape}")
    probability = probability / np.maximum(probability.sum(axis=1, keepdims=True), 1e-12)
    grid = example.relative_tvt_grid.astype(float)
    uncertainty = np.sqrt(
        np.maximum(probability @ (grid**2) - (probability @ grid) ** 2, 0.0)
    ).astype(np.float32)

    target_bins = np.flatnonzero(example.bin_valid & example.bin_is_target)
    result = np.full(example.image.shape[1], np.nan, dtype=np.float32)
    if not len(target_bins):
        result[example.ps_bin] = 0.0
        return result, uncertainty

    step_bins = max(1, int(round(config.max_step_ft / float(np.median(np.diff(grid))))))
    anchor_index = int(np.argmin(np.abs(grid)))
    emission = -np.log(np.maximum(probability[target_bins], config.emission_floor))
    previous = (
        config.anchor_weight * ((grid - grid[anchor_index]) / config.transition_scale_ft) ** 2
    )
    backpointers = np.empty((len(target_bins), len(grid)), dtype=np.int32)

    for time_index in range(len(target_bins)):
        current = np.full(len(grid), np.inf, dtype=float)
        back = np.zeros(len(grid), dtype=np.int32)
        for state in range(len(grid)):
            lo = max(0, state - step_bins)
            hi = min(len(grid), state + step_bins + 1)
            predecessor = np.arange(lo, hi)
            delta = grid[state] - grid[predecessor]
            transition = config.transition_weight * (delta / config.transition_scale_ft) ** 2
            costs = previous[lo:hi] + transition
            best_local = int(np.argmin(costs))
            back[state] = int(predecessor[best_local])
            current[state] = float(costs[best_local] + emission[time_index, state])
        previous = current
        backpointers[time_index] = back

    state = int(np.argmin(previous))
    decoded = np.empty(len(target_bins), dtype=np.int32)
    for time_index in range(len(target_bins) - 1, -1, -1):
        decoded[time_index] = state
        state = int(backpointers[time_index, state])
    result[example.ps_bin] = 0.0
    result[target_bins] = grid[decoded].astype(np.float32)
    return result, uncertainty


def _binned_metrics(
    predicted_relative: np.ndarray,
    example: AlignmentExample,
) -> tuple[float, float]:
    mask = (
        example.bin_valid
        & example.bin_is_target
        & np.isfinite(example.true_tvt_relative)
        & np.isfinite(predicted_relative)
    )
    weight = example.row_count[mask].astype(float)
    error = predicted_relative[mask] - example.true_tvt_relative[mask]
    return float(np.sum(error**2 * weight)), float(np.sum(weight))


def evaluate_wells(
    model: CatBoostRanker,
    cache_dir: str | Path,
    data_dir: str | Path,
    well_ids: Iterable[str],
    decoder_config: DecoderConfig,
    decoder_method: str = "viterbi",
) -> tuple[pd.DataFrame, dict[str, float]]:
    cache_dir, data_dir = Path(cache_dir), Path(data_dir)
    reports: list[dict[str, float | int | str]] = []
    binned_sse = row_sse = 0.0
    binned_count = row_count = 0
    selected_ids = list(well_ids)
    for number, well_id in enumerate(selected_ids, start=1):
        example = load_alignment_example(cache_dir / f"{well_id}.npz")
        probability = predict_probability_map(
            model, example, decoder_config.probability_temperature
        )
        if decoder_method == "viterbi":
            relative, uncertainty = decode_viterbi_path(probability, example, decoder_config)
        elif decoder_method == "expected":
            relative, uncertainty = decode_probability_map(probability, example)
        else:
            raise ValueError(f"unknown decoder method: {decoder_method}")
        well_binned_sse, well_binned_count = _binned_metrics(relative, example)
        horizontal = pd.read_csv(data_dir / f"{well_id}__horizontal_well.csv")
        rows = interpolate_bins_to_rows(horizontal, example, relative, uncertainty)
        ordered = horizontal.sort_values("MD").reset_index(drop=True)
        truth = ordered.loc[rows["row_index"], "TVT"].to_numpy(dtype=float)
        valid = np.isfinite(truth)
        error = rows["TVT_pred"].to_numpy(dtype=float)[valid] - truth[valid]
        well_row_sse = float(np.sum(error**2))
        reports.append(
            {
                "well_id": well_id,
                "rmse_binned_ft": math.sqrt(well_binned_sse / max(well_binned_count, 1.0)),
                "rmse_row_ft": math.sqrt(well_row_sse / max(int(valid.sum()), 1)),
                "n_rows": int(valid.sum()),
            }
        )
        binned_sse += well_binned_sse
        binned_count += int(well_binned_count)
        row_sse += well_row_sse
        row_count += int(valid.sum())
        if number == 1 or number % 20 == 0 or number == len(selected_ids):
            print(f"Оценено скважин {number}/{len(selected_ids)}", flush=True)
    summary = {
        "decoder_method": decoder_method,
        "rmse_binned_ft": math.sqrt(binned_sse / max(binned_count, 1)),
        "rmse_row_ft": math.sqrt(row_sse / max(row_count, 1)),
        "n_rows": row_count,
    }
    return pd.DataFrame(reports), summary


def _load_folds(args: argparse.Namespace) -> pd.DataFrame:
    if args.fold_table:
        return pd.read_csv(args.fold_table)
    pairs = discover_well_pairs(args.data_dir)
    folds = make_spatial_folds(pairs, args.n_folds, args.seed)
    return folds


def _model_config_from_args(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_seed=args.seed,
        thread_count=args.thread_count,
    )


def train_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    fold_dir = output_dir / f"fold_{args.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    folds = _load_folds(args)
    if args.max_train_wells:
        train_ids = folds.loc[folds.fold != args.fold, "well_id"].astype(str).tolist()[
            : args.max_train_wells
        ]
    else:
        train_ids = folds.loc[folds.fold != args.fold, "well_id"].astype(str).tolist()
    val_ids = folds.loc[folds.fold == args.fold, "well_id"].astype(str).tolist()
    if args.max_val_wells:
        val_ids = val_ids[: args.max_val_wells]
    sampling = SamplingConfig(
        candidates_per_bin=args.candidates_per_bin,
        near_radius_bins=args.near_radius_bins,
        hard_gr_candidates=args.hard_gr_candidates,
        target_temperature_ft=args.target_temperature_ft,
        include_visible=not args.target_only,
        seed=args.seed,
    )
    decoder = DecoderConfig(
        probability_temperature=args.probability_temperature,
        transition_scale_ft=args.transition_scale_ft,
        transition_weight=args.transition_weight,
        max_step_ft=args.max_step_ft,
        anchor_weight=args.anchor_weight,
    )
    model_config = _model_config_from_args(args)
    train_pool = build_training_pool(args.cache_dir, train_ids, sampling)
    # Небольшой выборочный валидационный Pool управляет ранней остановкой. Итоговый
    # выбор модели ниже оценивается настоящим декодером траектории по полной карте.
    eval_pool = build_training_pool(
        args.cache_dir,
        val_ids,
        SamplingConfig(**{**asdict(sampling), "seed": sampling.seed + 10_000}),
    )
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        eval_metric="QuerySoftMax",
        iterations=model_config.iterations,
        learning_rate=model_config.learning_rate,
        depth=model_config.depth,
        l2_leaf_reg=model_config.l2_leaf_reg,
        random_seed=model_config.random_seed,
        thread_count=model_config.thread_count,
        random_strength=0.5,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose,
        allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=eval_pool, use_best_model=True)
    model_path = fold_dir / "model.cbm"
    model.save_model(model_path)
    report, summary = evaluate_wells(
        model, args.cache_dir, args.data_dir, val_ids, decoder
    )
    report["fold"] = args.fold
    report.to_csv(fold_dir / "validation_report.csv", index=False)
    folds.to_csv(output_dir / "spatial_folds.csv", index=False)
    metadata = {
        "feature_names": feature_names(),
        "sampling_config": asdict(sampling),
        "decoder_config": asdict(decoder),
        "model_config": asdict(model_config),
        "fold": args.fold,
        "train_wells": len(train_ids),
        "validation_wells": len(val_ids),
        "best_iteration": model.get_best_iteration(),
        "validation": summary,
    }
    (fold_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(model_path)


def _load_model_bundle(model_path: str | Path) -> tuple[CatBoostRanker, dict]:
    model_path = Path(model_path)
    model = CatBoostRanker()
    model.load_model(model_path)
    metadata_path = model_path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["feature_names"] != feature_names():
        raise ValueError("model feature schema does not match this code")
    return model, metadata


def predict_command(args: argparse.Namespace) -> None:
    model, metadata = _load_model_bundle(args.model)
    example = load_alignment_example(args.cache_example)
    decoder = DecoderConfig(**metadata["decoder_config"])
    probability = predict_probability_map(
        model, example, decoder.probability_temperature
    )
    relative, uncertainty = decode_viterbi_path(probability, example, decoder)
    horizontal = pd.read_csv(args.horizontal)
    output = interpolate_bins_to_rows(horizontal, example, relative, uncertainty)
    ordered = horizontal.sort_values("MD").reset_index(drop=True)
    if "TVT" in ordered and ordered["TVT"].notna().any():
        truth = ordered.loc[output["row_index"], "TVT"].to_numpy(dtype=float)
        output["TVT_true"] = truth
        output["error"] = output["TVT_pred"] - truth
        print(f"Построчный RMSE: {np.sqrt(np.nanmean(output['error'] ** 2)):.4f} фута")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    if args.probability_output:
        np.savez_compressed(
            args.probability_output,
            probability=probability.astype(np.float16),
            decoded_relative=relative,
            relative_tvt_grid=example.relative_tvt_grid,
            bin_md=example.bin_md,
        )
    print(output_path)


def evaluate_command(args: argparse.Namespace) -> None:
    """Оценить сохранённую модель пространственного фолда по полной карте и строкам."""

    model, metadata = _load_model_bundle(args.model)
    decoder = DecoderConfig(**metadata["decoder_config"])
    folds = pd.read_csv(args.fold_table)
    well_ids = folds.loc[folds.fold == args.fold, "well_id"].astype(str).tolist()
    if args.max_wells:
        well_ids = well_ids[: args.max_wells]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = ("viterbi", "expected") if args.decoder == "both" else (args.decoder,)
    summaries: dict[str, dict[str, float | str]] = {}
    for method in methods:
        report, summary = evaluate_wells(
            model,
            args.cache_dir,
            args.data_dir,
            well_ids,
            decoder,
            decoder_method=method,
        )
        report["fold"] = args.fold
        report["decoder_method"] = method
        report.to_csv(output_dir / f"validation_report_{method}.csv", index=False)
        summaries[method] = summary
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train and evaluate one spatial fold")
    train.add_argument("--data-dir", default="train")
    train.add_argument("--cache-dir", default="alignment_cache")
    train.add_argument("--output-dir", default="alignment_runs/catboost_2d_v1")
    train.add_argument("--fold-table")
    train.add_argument("--fold", type=int, default=0)
    train.add_argument("--n-folds", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-train-wells", type=int)
    train.add_argument("--max-val-wells", type=int)
    train.add_argument("--candidates-per-bin", type=int, default=24)
    train.add_argument("--near-radius-bins", type=int, default=6)
    train.add_argument("--hard-gr-candidates", type=int, default=6)
    train.add_argument("--target-temperature-ft", type=float, default=1.5)
    train.add_argument("--target-only", action="store_true")
    train.add_argument("--iterations", type=int, default=1200)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--depth", type=int, default=8)
    train.add_argument("--l2-leaf-reg", type=float, default=8.0)
    train.add_argument("--thread-count", type=int, default=-1)
    train.add_argument("--early-stopping-rounds", type=int, default=100)
    train.add_argument("--verbose", type=int, default=50)
    train.add_argument("--probability-temperature", type=float, default=1.0)
    train.add_argument("--transition-scale-ft", type=float, default=2.0)
    train.add_argument("--transition-weight", type=float, default=0.35)
    train.add_argument("--max-step-ft", type=float, default=8.0)
    train.add_argument("--anchor-weight", type=float, default=2.0)
    train.set_defaults(func=train_command)

    predict = commands.add_parser("predict", help="predict one cached well")
    predict.add_argument("--model", required=True)
    predict.add_argument("--cache-example", required=True)
    predict.add_argument("--horizontal", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--probability-output")
    predict.set_defaults(func=predict_command)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate a saved model on a complete spatial fold"
    )
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--data-dir", default="train")
    evaluate.add_argument("--cache-dir", default="alignment_cache")
    evaluate.add_argument("--fold-table", required=True)
    evaluate.add_argument("--fold", type=int, default=0)
    evaluate.add_argument("--decoder", choices=("viterbi", "expected", "both"), default="both")
    evaluate.add_argument("--max-wells", type=int)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.set_defaults(func=evaluate_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
