"""Декодирование карт вероятности выравнивания с помощью фильтра частиц и FFBSi.

В ветви фильтра частиц победителя относительный TVT отслеживался блоками по 64
отсчёта, сохранялась малая вероятность крупных скачков, наблюдения калибровались
по GR опорной скважины, а отфильтрованные частицы сглаживались методом FFBSi.
Этот модуль адаптирует данные идеи к защищённому от утечки кэшу
:class:`alignment_data.AlignmentExample`.

Фильтр частиц используется в двух режимах:

* автономно, с калиброванными GR горизонтальной и опорной скважин как наблюдением;
* с нейросетевым управлением, когда правдоподобие GR умножается на карту ConvNeXt.

Остатки переходов и частота скачков оцениваются только по обучающим скважинам
заданного пространственного фолда. Валидационные цели не используются ни
фильтром, ни его профилями, ни сглаживателем FFBSi.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    AlignmentExample,
    build_alignment_example_from_paths,
    decode_probability_map,
    interpolate_bins_to_rows,
    load_alignment_example,
)
from gr_canonicalization import CanonicalGRConfig


@dataclass(frozen=True)
class TransitionPrior:
    """Локальная для фолда эмпирическая динамика TVT в разрешении обновлений PF."""

    block_bins: int
    rho: float
    regular_residuals: np.ndarray
    jump_residuals: np.ndarray
    regular_mean: float
    regular_sigma: float
    jump_mean: float
    jump_sigma: float
    jump_probability: float

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            block_bins=np.array(self.block_bins, dtype=np.int64),
            rho=np.array(self.rho, dtype=np.float64),
            regular_residuals=self.regular_residuals.astype(np.float32),
            jump_residuals=self.jump_residuals.astype(np.float32),
            regular_mean=np.array(self.regular_mean, dtype=np.float64),
            regular_sigma=np.array(self.regular_sigma, dtype=np.float64),
            jump_mean=np.array(self.jump_mean, dtype=np.float64),
            jump_sigma=np.array(self.jump_sigma, dtype=np.float64),
            jump_probability=np.array(self.jump_probability, dtype=np.float64),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TransitionPrior":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                block_bins=int(data["block_bins"].item()),
                rho=float(data["rho"].item()),
                regular_residuals=data["regular_residuals"].astype(np.float64),
                jump_residuals=data["jump_residuals"].astype(np.float64),
                regular_mean=float(data["regular_mean"].item()),
                regular_sigma=float(data["regular_sigma"].item()),
                jump_mean=float(data["jump_mean"].item()),
                jump_sigma=float(data["jump_sigma"].item()),
                jump_probability=float(data["jump_probability"].item()),
            )


@dataclass(frozen=True)
class ParticleFilterConfig:
    name: str = "balanced"
    particles: int = 384
    trajectories: int = 48
    block_bins: int = 2  # 2 × 32 входные строки = обновления по 64 отсчёта у победителя.
    observation_temperature: float = 0.28
    velocity_noise_scale: float = 1.0
    jump_probability_scale: float = 1.0
    jump_scale_ft: float = 18.0
    position_noise_ft: float = 0.30
    rejuvenation_probability: float = 0.0
    rejuvenation_temperature: float = 0.24
    resample_ess_ratio: float = 0.50
    boundary_scale_ft: float = 2.0
    neural_weight: float = 0.0
    neural_temperature: float = 1.0
    heatmap_sigma_ft: float = 1.0
    max_velocity_ft: float = 45.0
    likelihood_floor: float = 1e-12


@dataclass
class ParticleFilterResult:
    relative_path: np.ndarray
    uncertainty: np.ndarray
    heatmap: np.ndarray
    update_bins: np.ndarray
    effective_sample_size: np.ndarray
    profile: str


PF_PROFILES: dict[str, ParticleFilterConfig] = {
    "stable": ParticleFilterConfig(
        name="stable",
        observation_temperature=0.34,
        velocity_noise_scale=0.75,
        jump_probability_scale=0.65,
        jump_scale_ft=12.0,
        position_noise_ft=0.20,
    ),
    "balanced": ParticleFilterConfig(name="balanced"),
    "recovery": ParticleFilterConfig(
        name="recovery",
        observation_temperature=0.28,
        velocity_noise_scale=1.0,
        jump_probability_scale=1.5,
        jump_scale_ft=24.0,
        position_noise_ft=0.35,
        rejuvenation_probability=0.04,
        rejuvenation_temperature=0.22,
        max_velocity_ft=90.0,
    ),
    "agile": ParticleFilterConfig(
        name="agile",
        observation_temperature=0.22,
        velocity_noise_scale=1.30,
        jump_probability_scale=1.80,
        jump_scale_ft=24.0,
        position_noise_ft=0.55,
        heatmap_sigma_ft=1.5,
    ),
}


def _robust_sigma(values: np.ndarray, floor: float) -> float:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float(floor)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return max(1.4826 * mad, float(np.std(values)) * 0.35, floor)


def _block_endpoint_values(example: AlignmentExample, block_bins: int) -> np.ndarray:
    target = np.flatnonzero(
        example.bin_valid
        & example.bin_is_target
        & np.isfinite(example.true_tvt_relative)
    )
    if not len(target):
        return np.empty(0, dtype=float)
    endpoints = []
    for start in range(0, len(target), block_bins):
        chosen = target[start : start + block_bins]
        if len(chosen):
            bin_index = int(chosen[-1])
            endpoints.append(
                float(example.true_tvt_relative[bin_index] + _z_offset(example)[bin_index])
            )
    return np.asarray([0.0, *endpoints], dtype=float)


def _z_offset(example: AlignmentExample) -> np.ndarray:
    """Восстановить Z(бин) − Z(PS) из кэшированного канала плоской поверхности."""

    grid = example.relative_tvt_grid.astype(float)
    radius = max(abs(float(grid[0])), abs(float(grid[-1])))
    zero_index = int(np.argmin(np.abs(grid)))
    channel = example.image[
        ALIGNMENT_CHANNELS.index("z_diff_flat_surface"), :, zero_index
    ].astype(float)
    return channel * radius - float(grid[zero_index])


def fit_transition_prior(
    examples: Iterable[AlignmentExample],
    block_bins: int = 2,
    jump_threshold_ft: float = 6.0,
) -> TransitionPrior:
    """Оценить prior приращений AR(1) с эмпирическим компонентом тяжёлого хвоста."""

    velocity_sequences: list[np.ndarray] = []
    previous_parts: list[np.ndarray] = []
    next_parts: list[np.ndarray] = []
    for example in examples:
        endpoints = _block_endpoint_values(example, block_bins)
        if len(endpoints) < 3:
            continue
        velocity = np.diff(endpoints)
        velocity = velocity[np.isfinite(velocity)]
        if len(velocity) < 2:
            continue
        velocity_sequences.append(velocity)
        previous_parts.append(velocity[:-1])
        next_parts.append(velocity[1:])
    if not previous_parts:
        raise ValueError("no target paths are available to fit the transition prior")

    previous = np.concatenate(previous_parts)
    following = np.concatenate(next_parts)
    denominator = float(np.dot(previous, previous)) + 1e-6
    rho = float(np.clip(np.dot(previous, following) / denominator, -0.25, 0.98))
    residual = following - rho * previous
    jump = np.abs(residual - np.median(residual)) > float(jump_threshold_ft)
    regular = residual[~jump]
    jumps = residual[jump]
    if not len(regular):
        regular = residual
    if not len(jumps):
        # Широкое симметричное резервное распределение сохраняет маловероятные разрывы.
        scale = max(float(np.quantile(np.abs(residual), 0.95)), jump_threshold_ft)
        jumps = np.array([-2.0 * scale, 2.0 * scale], dtype=float)
    jump_probability = float(np.clip(jump.mean(), 0.005, 0.15))
    return TransitionPrior(
        block_bins=int(block_bins),
        rho=rho,
        regular_residuals=regular.astype(np.float64),
        jump_residuals=jumps.astype(np.float64),
        regular_mean=float(np.mean(regular)),
        regular_sigma=_robust_sigma(regular, 0.35),
        jump_mean=float(np.mean(jumps)),
        jump_sigma=_robust_sigma(jumps, jump_threshold_ft),
        jump_probability=jump_probability,
    )


def fit_transition_prior_from_cache(
    cache_dir: str | Path,
    well_ids: Iterable[str],
    block_bins: int = 2,
) -> TransitionPrior:
    cache_dir = Path(cache_dir)
    return fit_transition_prior(
        (load_alignment_example(cache_dir / f"{well_id}.npz") for well_id in well_ids),
        block_bins=block_bins,
    )


def _visible_velocity(example: AlignmentExample, block_bins: int) -> float:
    radius = max(
        abs(float(example.relative_tvt_grid[0])),
        abs(float(example.relative_tvt_grid[-1])),
    )
    relative_tvt = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_relative"), :, 0] * radius
    ).astype(float)
    relative = relative_tvt + _z_offset(example)
    mask = (
        example.image[ALIGNMENT_CHANNELS.index("visible_tvt_mask"), :, 0] > 0.5
    ) & example.bin_valid
    indices = np.flatnonzero(mask & (np.arange(len(mask)) <= example.ps_bin))[-8:]
    if len(indices) < 2:
        return 0.0
    deltas = np.diff(relative[indices])
    deltas = deltas[np.isfinite(deltas)]
    return float(np.clip(np.median(deltas) * block_bins, -20.0, 20.0)) if len(deltas) else 0.0


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    count = len(weights)
    positions = (rng.random() + np.arange(count)) / count
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="right")


def _sample_residuals(
    prior: TransitionPrior,
    config: ParticleFilterConfig,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    jump_probability = float(
        np.clip(prior.jump_probability * config.jump_probability_scale, 0.001, 0.35)
    )
    is_jump = rng.random(count) < jump_probability
    residual = np.empty(count, dtype=float)
    regular_count = int((~is_jump).sum())
    jump_count = int(is_jump.sum())
    if regular_count:
        chosen = rng.choice(prior.regular_residuals, size=regular_count, replace=True)
        residual[~is_jump] = chosen + rng.normal(
            0.0, 0.08 * prior.regular_sigma, size=regular_count
        )
    if jump_count:
        chosen = rng.choice(prior.jump_residuals, size=jump_count, replace=True)
        # Эмпирические скачки редки. Смешиваем их с широким предложением, чтобы
        # истощённый фильтр мог позже повторно обнаружить удалённую моду GR.
        broad = rng.random(jump_count) < 0.5
        chosen[broad] = rng.normal(0.0, config.jump_scale_ft, size=int(broad.sum()))
        residual[is_jump] = chosen + rng.normal(0.0, 0.08 * prior.jump_sigma, size=jump_count)
    return residual * config.velocity_noise_scale


def _observation_log_likelihood(
    example: AlignmentExample,
    start_bin: int,
    end_bin: int,
    previous_position: np.ndarray,
    current_position: np.ndarray,
    config: ParticleFilterConfig,
    neural_probability: np.ndarray | None,
) -> np.ndarray:
    grid = example.relative_tvt_grid.astype(float)
    horizontal_gr = example.image[
        ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), :, 0
    ].astype(float)
    missing_rate = example.image[
        ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate"), :, 0
    ].astype(float)
    typewell_gr = example.image[
        ALIGNMENT_CHANNELS.index("typewell_gr_norm"), 0
    ].astype(float)
    typewell_missing = example.image[
        ALIGNMENT_CHANNELS.index("typewell_missing_or_outside"), 0
    ].astype(float)
    z_offset = _z_offset(example)

    bins = np.arange(start_bin, end_bin + 1, dtype=int)
    log_likelihood = np.zeros(len(current_position), dtype=float)
    for number, bin_index in enumerate(bins, start=1):
        fraction = number / len(bins)
        surface_position = previous_position + fraction * (
            current_position - previous_position
        )
        candidate_tvt = surface_position - z_offset[bin_index]
        candidate_gr = np.interp(candidate_tvt, grid, typewell_gr)
        supported = np.interp(candidate_tvt, grid, typewell_missing) < 0.5
        supported &= (candidate_tvt >= grid[0]) & (candidate_tvt <= grid[-1])
        coverage = max(1.0 - float(missing_rate[bin_index]), 0.0)
        if coverage > 0:
            gap = np.abs(horizontal_gr[bin_index] - candidate_gr)
            log_likelihood -= (
                coverage * supported.astype(float) * gap
                / max(config.observation_temperature, 1e-6)
            )
        log_likelihood += (~supported) * math.log(config.likelihood_floor)
        if neural_probability is not None and config.neural_weight > 0:
            neural = np.interp(
                candidate_tvt,
                grid,
                neural_probability[bin_index].astype(float),
            )
            log_likelihood += (
                config.neural_weight
                * np.log(np.maximum(neural, config.likelihood_floor))
                / max(config.neural_temperature, 1e-6)
            )
    return log_likelihood


def _sample_rejuvenation_positions(
    example: AlignmentExample,
    bin_index: int,
    count: int,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Предложить глобальные совместимые с GR моды после истощения локальных частиц."""

    if count <= 0:
        return np.empty(0, dtype=float)
    grid = example.relative_tvt_grid.astype(float)
    horizontal_gr = float(
        example.image[ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), bin_index, 0]
    )
    coverage = 1.0 - float(
        example.image[
            ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate"), bin_index, 0
        ]
    )
    typewell_gr = example.image[
        ALIGNMENT_CHANNELS.index("typewell_gr_norm"), 0
    ].astype(float)
    missing = example.image[
        ALIGNMENT_CHANNELS.index("typewell_missing_or_outside"), 0
    ] > 0.5
    if coverage <= 0.0 or np.all(missing):
        candidate_tvt = rng.uniform(grid[0], grid[-1], size=count)
    else:
        log_probability = -(
            coverage
            * np.abs(typewell_gr - horizontal_gr)
            / max(float(temperature), 1e-6)
        )
        log_probability[missing] = -80.0
        log_probability -= np.max(log_probability)
        probability = np.exp(np.clip(log_probability, -80.0, 0.0))
        probability /= max(float(probability.sum()), 1e-12)
        candidate_tvt = grid[rng.choice(len(grid), size=count, p=probability)]
        candidate_tvt = candidate_tvt + rng.normal(0.0, 0.35, size=count)
    return candidate_tvt + _z_offset(example)[bin_index]


def _normal_log_density(value: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-4)
    return -0.5 * ((value - mean) / sigma) ** 2 - math.log(sigma)


def _ffbsi(
    positions: Sequence[np.ndarray],
    velocities: Sequence[np.ndarray],
    weights: Sequence[np.ndarray],
    prior: TransitionPrior,
    config: ParticleFilterConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Сглаживатель с прямой фильтрацией и обратным моделированием."""

    time_count = len(positions)
    trajectories = int(config.trajectories)
    paths = np.empty((trajectories, time_count), dtype=np.float32)
    final_indices = rng.choice(
        len(weights[-1]), size=trajectories, replace=True, p=weights[-1]
    )
    next_position = positions[-1][final_indices]
    next_velocity = velocities[-1][final_indices]
    paths[:, -1] = next_position

    jump_probability = float(
        np.clip(prior.jump_probability * config.jump_probability_scale, 0.001, 0.35)
    )
    log_jump = math.log(jump_probability)
    log_regular = math.log(1.0 - jump_probability)
    for time_index in range(time_count - 2, -1, -1):
        candidate_position = positions[time_index]
        candidate_velocity = velocities[time_index]
        residual = (
            next_velocity[:, None] - prior.rho * candidate_velocity[None, :]
        ) / max(config.velocity_noise_scale, 1e-6)
        regular_density = log_regular + _normal_log_density(
            residual, prior.regular_mean, prior.regular_sigma
        )
        jump_density = log_jump + _normal_log_density(
            residual, prior.jump_mean, prior.jump_sigma
        )
        transition = np.logaddexp(regular_density, jump_density)
        position_error = (
            next_position[:, None]
            - candidate_position[None, :]
            - next_velocity[:, None]
        )
        transition += _normal_log_density(
            position_error, 0.0, config.position_noise_ft
        )
        log_probability = transition + np.log(
            np.maximum(weights[time_index][None, :], config.likelihood_floor)
        )
        log_probability -= np.max(log_probability, axis=1, keepdims=True)
        probability = np.exp(np.clip(log_probability, -80.0, 0.0))
        probability /= np.maximum(
            probability.sum(axis=1, keepdims=True), config.likelihood_floor
        )
        cumulative = np.cumsum(probability, axis=1)
        cumulative[:, -1] = 1.0
        uniforms = rng.random(trajectories)
        indices = (cumulative < uniforms[:, None]).sum(axis=1)
        next_position = candidate_position[indices]
        next_velocity = candidate_velocity[indices]
        paths[:, time_index] = next_position
    return paths


def _paths_to_heatmap(
    paths: np.ndarray,
    update_bins: np.ndarray,
    example: AlignmentExample,
    sigma_ft: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = example.target_distribution.shape
    grid = example.relative_tvt_grid.astype(float)
    grid_step = float(np.median(np.diff(grid)))
    z_offset = _z_offset(example)
    tvt_paths = paths - z_offset[update_bins][None, :]
    update_maps = np.empty((paths.shape[1], width), dtype=np.float64)
    for time_index in range(paths.shape[1]):
        indices = np.rint((tvt_paths[:, time_index] - grid[0]) / grid_step).astype(int)
        indices = np.clip(indices, 0, width - 1)
        counts = np.bincount(indices, minlength=width).astype(float)
        counts = gaussian_filter1d(
            counts,
            sigma=max(float(sigma_ft) / grid_step, 0.0),
            mode="nearest",
        )
        update_maps[time_index] = counts / max(counts.sum(), 1e-12)

    heatmap = np.full((height, width), 1.0 / width, dtype=np.float32)
    valid_bins = np.flatnonzero(example.bin_valid & (np.arange(height) >= example.ps_bin))
    for bin_index in valid_bins:
        right = int(np.searchsorted(update_bins, bin_index, side="left"))
        if right <= 0:
            value = update_maps[0]
        elif right >= len(update_bins):
            value = update_maps[-1]
        else:
            left = right - 1
            denominator = max(int(update_bins[right] - update_bins[left]), 1)
            fraction = (bin_index - update_bins[left]) / denominator
            value = (1.0 - fraction) * update_maps[left] + fraction * update_maps[right]
        heatmap[bin_index] = value / max(value.sum(), 1e-12)

    median_path = np.median(tvt_paths, axis=0)
    std_path = np.std(tvt_paths, axis=0)
    bin_axis = np.arange(height)
    relative = np.full(height, np.nan, dtype=np.float32)
    uncertainty = np.full(height, np.nan, dtype=np.float32)
    relative[valid_bins] = np.interp(valid_bins, update_bins, median_path).astype(np.float32)
    uncertainty[valid_bins] = np.interp(valid_bins, update_bins, std_path).astype(np.float32)
    relative[example.ps_bin] = 0.0
    return relative, uncertainty, heatmap


def particle_filter_ffbsi(
    example: AlignmentExample,
    prior: TransitionPrior,
    config: ParticleFilterConfig | None = None,
    neural_probability: np.ndarray | None = None,
    seed: int = 42,
) -> ParticleFilterResult:
    """Выполнить бутстрэп-фильтрацию и затем сгладить траектории методом FFBSi."""

    config = config or ParticleFilterConfig(block_bins=prior.block_bins)
    if config.block_bins != prior.block_bins:
        raise ValueError("filter and transition prior use different block sizes")
    if config.particles < 16 or config.trajectories < 4:
        raise ValueError("PF requires at least 16 particles and 4 trajectories")
    if neural_probability is not None and neural_probability.shape != example.target_distribution.shape:
        raise ValueError("neural probability map shape does not match the alignment example")

    rng = np.random.default_rng(seed + sum(map(ord, example.well_id)))
    target_bins = np.flatnonzero(example.bin_valid & example.bin_is_target)
    if not len(target_bins):
        height, width = example.target_distribution.shape
        relative = np.full(height, np.nan, dtype=np.float32)
        relative[example.ps_bin] = 0.0
        return ParticleFilterResult(
            relative,
            np.zeros(height, dtype=np.float32),
            np.full((height, width), 1.0 / width, dtype=np.float32),
            np.array([example.ps_bin]),
            np.array([config.particles], dtype=np.float32),
            config.name,
        )

    blocks: list[tuple[int, int]] = []
    for start_index in range(0, len(target_bins), config.block_bins):
        chosen = target_bins[start_index : start_index + config.block_bins]
        blocks.append((int(chosen[0]), int(chosen[-1])))
    update_bins = np.asarray([example.ps_bin, *[end for _, end in blocks]], dtype=int)

    count = int(config.particles)
    initial_velocity = _visible_velocity(example, config.block_bins)
    current_position = np.zeros(count, dtype=float)
    current_velocity = initial_velocity + rng.normal(
        0.0, prior.regular_sigma, size=count
    )
    current_weight = np.full(count, 1.0 / count, dtype=float)
    positions: list[np.ndarray] = [current_position.copy()]
    velocities: list[np.ndarray] = [current_velocity.copy()]
    weights: list[np.ndarray] = [current_weight.copy()]
    effective_sample_size = [float(count)]
    grid_min = float(example.relative_tvt_grid[0])
    grid_max = float(example.relative_tvt_grid[-1])
    z_offset = _z_offset(example)

    for start_bin, end_bin in blocks:
        previous_ess = 1.0 / float(np.sum(current_weight**2))
        if previous_ess < config.resample_ess_ratio * count:
            ancestor = _systematic_resample(current_weight, rng)
            inherited_log_weight = np.zeros(count, dtype=float)
        else:
            ancestor = np.arange(count)
            inherited_log_weight = np.log(
                np.maximum(current_weight, config.likelihood_floor)
            )
        previous_position = current_position[ancestor]
        previous_velocity = current_velocity[ancestor]
        residual = _sample_residuals(prior, config, count, rng)
        current_velocity = np.clip(
            prior.rho * previous_velocity + residual,
            -config.max_velocity_ft,
            config.max_velocity_ft,
        )
        proposed = (
            previous_position
            + current_velocity
            + rng.normal(0.0, config.position_noise_ft, size=count)
        )
        rejuvenated = rng.random(count) < config.rejuvenation_probability
        if rejuvenated.any():
            proposed[rejuvenated] = _sample_rejuvenation_positions(
                example,
                end_bin,
                int(rejuvenated.sum()),
                config.rejuvenation_temperature,
                rng,
            )
            current_velocity[rejuvenated] = np.clip(
                proposed[rejuvenated] - previous_position[rejuvenated],
                -config.max_velocity_ft,
                config.max_velocity_ft,
            )
        current_min = grid_min + z_offset[end_bin]
        current_max = grid_max + z_offset[end_bin]
        outside = np.maximum(current_min - proposed, 0.0) + np.maximum(
            proposed - current_max, 0.0
        )
        current_position = np.clip(proposed, current_min, current_max)
        log_weight = inherited_log_weight + _observation_log_likelihood(
            example,
            start_bin,
            end_bin,
            previous_position,
            current_position,
            config,
            neural_probability,
        )
        log_weight -= (outside / max(config.boundary_scale_ft, 1e-6)) ** 2
        log_weight -= np.max(log_weight)
        current_weight = np.exp(np.clip(log_weight, -80.0, 0.0))
        total = float(current_weight.sum())
        if not np.isfinite(total) or total <= 0:
            current_weight.fill(1.0 / count)
        else:
            current_weight /= total
        positions.append(current_position.copy())
        velocities.append(current_velocity.copy())
        weights.append(current_weight.copy())
        effective_sample_size.append(float(1.0 / np.sum(current_weight**2)))

    paths = _ffbsi(positions, velocities, weights, prior, config, rng)
    relative, uncertainty, heatmap = _paths_to_heatmap(
        paths, update_bins, example, config.heatmap_sigma_ft
    )
    return ParticleFilterResult(
        relative_path=relative,
        uncertainty=uncertainty,
        heatmap=heatmap,
        update_bins=update_bins,
        effective_sample_size=np.asarray(effective_sample_size, dtype=np.float32),
        profile=config.name,
    )


def particle_profile_ensemble(
    example: AlignmentExample,
    prior: TransitionPrior,
    profiles: Sequence[ParticleFilterConfig],
    neural_probability: np.ndarray | None = None,
    seed: int = 42,
) -> ParticleFilterResult:
    if not profiles:
        raise ValueError("at least one particle-filter profile is required")
    results = [
        particle_filter_ffbsi(
            example,
            prior,
            config=profile,
            neural_probability=neural_probability,
            seed=seed + 1009 * number,
        )
        for number, profile in enumerate(profiles)
    ]
    path_stack = np.stack([result.relative_path for result in results])
    heatmap = np.mean([result.heatmap for result in results], axis=0).astype(np.float32)
    relative = np.full(path_stack.shape[1], np.nan, dtype=np.float32)
    uncertainty = np.full(path_stack.shape[1], np.nan, dtype=np.float32)
    valid = np.any(np.isfinite(path_stack), axis=0)
    relative[valid] = np.nanmedian(path_stack[:, valid], axis=0).astype(np.float32)
    uncertainty_stack = np.stack([result.uncertainty**2 for result in results])
    within = np.nanmean(uncertainty_stack[:, valid], axis=0)
    between = np.nanvar(path_stack[:, valid], axis=0)
    uncertainty[valid] = np.sqrt(np.maximum(within + between, 0.0)).astype(np.float32)
    relative[example.ps_bin] = 0.0
    return ParticleFilterResult(
        relative_path=relative,
        uncertainty=uncertainty,
        heatmap=heatmap,
        update_bins=results[0].update_bins,
        effective_sample_size=np.mean(
            [result.effective_sample_size for result in results], axis=0
        ).astype(np.float32),
        profile="+".join(profile.name for profile in profiles),
    )


def blend_paths(
    neural_relative: np.ndarray,
    particle_relative: np.ndarray,
    neural_weight: float,
    ps_bin: int,
) -> np.ndarray:
    weight = float(np.clip(neural_weight, 0.0, 1.0))
    output = weight * np.asarray(neural_relative, dtype=float) + (
        1.0 - weight
    ) * np.asarray(particle_relative, dtype=float)
    output[ps_bin] = 0.0
    return output.astype(np.float32)


def _path_disagreement(
    first: np.ndarray, second: np.ndarray, example: AlignmentExample
) -> float:
    mask = (
        example.bin_valid
        & example.bin_is_target
        & np.isfinite(first)
        & np.isfinite(second)
    )
    if not mask.any():
        return float("inf")
    return float(np.sqrt(np.mean((np.asarray(first)[mask] - np.asarray(second)[mask]) ** 2)))


def _mean_gr_gap(path: np.ndarray, example: AlignmentExample) -> float:
    mask = example.bin_valid & example.bin_is_target & np.isfinite(path)
    grid = example.relative_tvt_grid.astype(float)
    gap = example.image[ALIGNMENT_CHANNELS.index("abs_gr_gap")].astype(float)
    values = [np.interp(float(path[index]), grid, gap[index]) for index in np.flatnonzero(mask)]
    return float(np.mean(values)) if values else float("nan")


def _binned_sse(path: np.ndarray, example: AlignmentExample) -> tuple[float, float]:
    mask = (
        example.bin_valid
        & example.bin_is_target
        & np.isfinite(example.true_tvt_relative)
        & np.isfinite(path)
    )
    weights = example.row_count[mask].astype(float)
    error = np.asarray(path)[mask] - example.true_tvt_relative[mask]
    return float(np.sum(error**2 * weights)), float(np.sum(weights))


def _row_sse(
    path: np.ndarray,
    uncertainty: np.ndarray,
    example: AlignmentExample,
    horizontal_path: str | Path,
) -> tuple[float, int]:
    horizontal = pd.read_csv(horizontal_path).sort_values("MD").reset_index(drop=True)
    rows = interpolate_bins_to_rows(horizontal, example, path, uncertainty)
    truth = horizontal.loc[rows.row_index, "TVT"].to_numpy(float)
    valid = np.isfinite(truth)
    error = rows.TVT_pred.to_numpy(float)[valid] - truth[valid]
    return float(np.sum(error**2)), int(valid.sum())


def _load_neural_model(checkpoint: str | Path, device: str):
    import torch

    from alignment_unet import _load_checkpoint, resolve_device

    resolved = resolve_device(device)
    model, metadata = _load_checkpoint(checkpoint, resolved)
    return model, metadata, resolved, torch


def _neural_probability(
    example: AlignmentExample,
    model,
    device: str,
    torch_module,
) -> np.ndarray:
    from alignment_unet import _autocast_context

    image = torch_module.from_numpy(example.image[None]).to(device)
    with torch_module.no_grad(), _autocast_context(device):
        logits = model(image)
    return torch_module.softmax(logits.float(), dim=-1).cpu().numpy()[0]


def _load_or_predict_neural_map(
    example: AlignmentExample,
    map_dir: Path,
    model,
    device: str,
    torch_module,
) -> np.ndarray:
    path = map_dir / f"{example.well_id}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            probability = data["probability"].astype(np.float32)
        if probability.shape != example.target_distribution.shape:
            raise ValueError(f"cached neural map shape mismatch: {path}")
        return probability
    probability = _neural_probability(example, model, device, torch_module)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probability=probability.astype(np.float16))
    return probability


def _profiles_from_args(args: argparse.Namespace) -> list[ParticleFilterConfig]:
    profile_names = [value.strip() for value in args.profiles.split(",") if value.strip()]
    unknown = sorted(set(profile_names) - set(PF_PROFILES))
    if unknown:
        raise ValueError(f"unknown PF profiles: {unknown}")
    return [
        replace(
            PF_PROFILES[name],
            particles=args.particles,
            trajectories=args.trajectories,
            block_bins=args.block_bins,
            neural_weight=args.neural_guidance,
        )
        for name in profile_names
    ]


def fit_prior_command(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir)
    if args.fold_table:
        folds = pd.read_csv(args.fold_table)
        selected = folds
        if args.exclude_fold is not None:
            selected = folds.loc[folds.fold != args.exclude_fold]
        well_ids = selected.well_id.astype(str).tolist()
    else:
        well_ids = sorted(path.stem for path in cache_dir.glob("*.npz"))
    if args.max_wells:
        well_ids = well_ids[: args.max_wells]
    if not well_ids:
        raise ValueError("no cached wells are available to fit the transition prior")
    prior = fit_transition_prior_from_cache(
        cache_dir,
        well_ids,
        block_bins=args.block_bins,
    )
    prior.save(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "training_wells": len(well_ids),
                "block_bins": prior.block_bins,
                "rho": prior.rho,
                "regular_sigma": prior.regular_sigma,
                "jump_sigma": prior.jump_sigma,
                "jump_probability": prior.jump_probability,
            },
            indent=2,
        ),
        flush=True,
    )


def predict_command(args: argparse.Namespace) -> None:
    """Применить рабочий ансамбль ConvNeXt + PF/FFBSi к одной скважине."""

    checkpoint_paths: list[str] = []
    for pattern in args.checkpoints:
        matches = glob.glob(pattern)
        checkpoint_paths.extend(matches or [pattern])
    if not checkpoint_paths:
        raise ValueError("no ConvNeXt checkpoints supplied")

    first_model, first_metadata, device, torch_module = _load_neural_model(
        checkpoint_paths[0], args.device
    )
    alignment_config = AlignmentConfig(**first_metadata["alignment_config"])
    canonical_config = CanonicalGRConfig(**first_metadata["canonical_config"])
    if first_metadata.get("channels", list(ALIGNMENT_CHANNELS)) != list(ALIGNMENT_CHANNELS):
        raise ValueError("PF production prediction currently expects the 18 base channels")
    example = build_alignment_example_from_paths(
        args.horizontal,
        args.typewell,
        alignment_config,
        canonical_config,
    )

    from alignment_unet import _autocast_context, _load_checkpoint

    models = [(first_model, first_metadata)]
    for checkpoint_path in checkpoint_paths[1:]:
        model, metadata = _load_checkpoint(checkpoint_path, device)
        if metadata["alignment_config"] != first_metadata["alignment_config"]:
            raise ValueError("all checkpoints must use the same alignment geometry")
        if metadata.get("channels") != first_metadata.get("channels"):
            raise ValueError("all checkpoints must use the same channel schema")
        models.append((model, metadata))
    image = torch_module.from_numpy(example.image[None]).to(device)
    neural_maps = []
    with torch_module.no_grad():
        for model, _ in models:
            with _autocast_context(device):
                logits = model(image)
            neural_maps.append(
                torch_module.softmax(logits.float(), dim=-1).cpu().numpy()[0]
            )
    neural_probability = np.mean(neural_maps, axis=0).astype(np.float32)
    neural_path, neural_uncertainty = decode_probability_map(
        neural_probability, example
    )

    prior = TransitionPrior.load(args.transition_prior)
    if prior.block_bins != args.block_bins:
        raise ValueError("transition prior and --block-bins differ")
    particle = particle_profile_ensemble(
        example,
        prior,
        _profiles_from_args(args),
        neural_probability=neural_probability,
        seed=args.seed,
    )
    ensemble_path = blend_paths(
        neural_path,
        particle.relative_path,
        args.neural_weight,
        example.ps_bin,
    )
    ensemble_uncertainty = np.sqrt(
        (args.neural_weight * neural_uncertainty) ** 2
        + ((1.0 - args.neural_weight) * particle.uncertainty) ** 2
    ).astype(np.float32)

    horizontal = pd.read_csv(args.horizontal)
    output = interpolate_bins_to_rows(
        horizontal, example, ensemble_path, ensemble_uncertainty
    )
    neural_rows = interpolate_bins_to_rows(
        horizontal, example, neural_path, neural_uncertainty
    )
    particle_rows = interpolate_bins_to_rows(
        horizontal, example, particle.relative_path, particle.uncertainty
    )
    output["TVT_neural"] = neural_rows.TVT_pred
    output["TVT_particle"] = particle_rows.TVT_pred
    output["TVT_neural_uncertainty"] = neural_rows.TVT_uncertainty
    output["TVT_particle_uncertainty"] = particle_rows.TVT_uncertainty
    output["neural_weight"] = float(args.neural_weight)
    sorted_horizontal = horizontal.sort_values("MD").reset_index(drop=True)
    if "TVT" in sorted_horizontal and sorted_horizontal["TVT"].notna().any():
        truth = sorted_horizontal.loc[output.row_index, "TVT"].to_numpy(float)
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
            neural_path=neural_path.astype(np.float32),
            neural_uncertainty=neural_uncertainty.astype(np.float32),
            particle_path=particle.relative_path.astype(np.float32),
            particle_uncertainty=particle.uncertainty.astype(np.float32),
            particle_heatmap=particle.heatmap.astype(np.float16),
            ensemble_path=ensemble_path.astype(np.float32),
            ensemble_uncertainty=ensemble_uncertainty.astype(np.float32),
        )
    if args.probability_output:
        probability_path = Path(args.probability_output)
        probability_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            probability_path,
            probability=neural_probability.astype(np.float16),
            relative_tvt_grid=example.relative_tvt_grid,
            bin_md=example.bin_md,
            bin_valid=example.bin_valid,
        )
    print(destination, flush=True)


def evaluate_command(args: argparse.Namespace) -> None:
    folds = pd.read_csv(args.fold_table)
    train_ids = folds.loc[folds.fold != args.fold, "well_id"].astype(str).tolist()
    validation_ids = folds.loc[folds.fold == args.fold, "well_id"].astype(str).tolist()
    if args.max_wells:
        validation_ids = validation_ids[: args.max_wells]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prior_path = output_dir / f"fold_{args.fold}_transition_prior.npz"
    if prior_path.exists() and not args.force_prior:
        prior = TransitionPrior.load(prior_path)
    else:
        prior = fit_transition_prior_from_cache(
            args.cache_dir, train_ids, block_bins=args.block_bins
        )
        prior.save(prior_path)

    profiles = _profiles_from_args(args)

    model = metadata = torch_module = None
    device = "cpu"
    map_dir = output_dir / "neural_probability_maps"
    if args.neural_checkpoint:
        model, metadata, device, torch_module = _load_neural_model(
            args.neural_checkpoint, args.device
        )

    blend_weights = [float(value) for value in args.blend_weights.split(",")]
    fallback_thresholds = [
        float(value) for value in args.fallback_thresholds.split(",") if value.strip()
    ]
    branch_sse: dict[str, list[float]] = {}
    reports: list[dict] = []
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for number, well_id in enumerate(validation_ids, start=1):
        example = load_alignment_example(Path(args.cache_dir) / f"{well_id}.npz")
        neural_probability = None
        neural_relative = None
        neural_uncertainty = None
        if model is not None:
            neural_probability = _load_or_predict_neural_map(
                example, map_dir, model, device, torch_module
            )
            neural_relative, neural_uncertainty = decode_probability_map(
                neural_probability, example
            )

        particle = particle_profile_ensemble(
            example,
            prior,
            profiles,
            neural_probability=neural_probability,
            seed=args.seed,
        )
        paths: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "particle": (particle.relative_path, particle.uncertainty)
        }
        if neural_relative is not None:
            paths["neural"] = (neural_relative, neural_uncertainty)
            for weight in blend_weights:
                name = f"blend_neural_{weight:.2f}"
                paths[name] = (
                    blend_paths(
                        neural_relative,
                        particle.relative_path,
                        weight,
                        example.ps_bin,
                    ),
                    np.sqrt(
                        (weight * neural_uncertainty) ** 2
                        + ((1.0 - weight) * particle.uncertainty) ** 2
                    ).astype(np.float32),
                )
            disagreement = _path_disagreement(
                neural_relative, particle.relative_path, example
            )
            for threshold in fallback_thresholds:
                name = f"gated_disagreement_{threshold:.1f}"
                if disagreement > threshold:
                    paths[name] = (neural_relative.copy(), neural_uncertainty.copy())
                else:
                    paths[name] = (
                        particle.relative_path.copy(), particle.uncertainty.copy()
                    )

        row: dict[str, str | float | int] = {"well_id": well_id}
        saved: dict[str, np.ndarray] = {
            "particle_path": particle.relative_path,
            "particle_uncertainty": particle.uncertainty,
            "particle_heatmap": particle.heatmap.astype(np.float16),
        }
        if neural_relative is not None:
            row["path_disagreement_rmse_ft"] = _path_disagreement(
                neural_relative, particle.relative_path, example
            )
            row["particle_mean_uncertainty_ft"] = float(
                np.nanmean(particle.uncertainty[example.bin_is_target])
            )
            row["particle_mean_gr_gap"] = _mean_gr_gap(
                particle.relative_path, example
            )
            row["neural_mean_gr_gap"] = _mean_gr_gap(neural_relative, example)
        for branch, (path, uncertainty) in paths.items():
            binned_sse, binned_count = _binned_sse(path, example)
            row_sse, row_count = _row_sse(
                path,
                uncertainty,
                example,
                Path(args.data_dir) / f"{well_id}__horizontal_well.csv",
            )
            row[f"{branch}_rmse_binned_ft"] = math.sqrt(
                binned_sse / max(binned_count, 1.0)
            )
            row[f"{branch}_rmse_row_ft"] = math.sqrt(row_sse / max(row_count, 1))
            branch_sse.setdefault(branch, [0.0, 0.0, 0.0, 0.0])
            branch_sse[branch][0] += binned_sse
            branch_sse[branch][1] += binned_count
            branch_sse[branch][2] += row_sse
            branch_sse[branch][3] += row_count
            saved[f"{branch}_path"] = path.astype(np.float32)
            saved[f"{branch}_uncertainty"] = uncertainty.astype(np.float32)
        row["mean_particle_ess"] = float(np.mean(particle.effective_sample_size))
        reports.append(row)
        np.savez_compressed(prediction_dir / f"{well_id}.npz", **saved)
        if number == 1 or number % 10 == 0 or number == len(validation_ids):
            print(f"PF+FFBSi: оценено скважин {number}/{len(validation_ids)}", flush=True)

    report = pd.DataFrame(reports)
    report.to_csv(output_dir / "validation_report.csv", index=False)
    summary = {
        "fold": args.fold,
        "train_wells_for_transition_prior": len(train_ids),
        "validation_wells": len(validation_ids),
        "transition_prior": {
            "block_bins": prior.block_bins,
            "rho": prior.rho,
            "regular_sigma": prior.regular_sigma,
            "jump_sigma": prior.jump_sigma,
            "jump_probability": prior.jump_probability,
        },
        "profiles": [asdict(profile) for profile in profiles],
        "branches": {
            branch: {
                "rmse_binned_ft": math.sqrt(values[0] / max(values[1], 1.0)),
                "rmse_row_ft": math.sqrt(values[2] / max(values[3], 1.0)),
                "n_rows": int(values[3]),
            }
            for branch, values in branch_sse.items()
        },
        "neural_checkpoint": args.neural_checkpoint,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_prior = commands.add_parser(
        "fit-prior", help="Fit and save transition dynamics from training caches"
    )
    fit_prior.add_argument("--cache-dir", required=True)
    fit_prior.add_argument("--output", required=True)
    fit_prior.add_argument("--fold-table")
    fit_prior.add_argument("--exclude-fold", type=int)
    fit_prior.add_argument("--block-bins", type=int, default=2)
    fit_prior.add_argument("--max-wells", type=int)

    prediction = commands.add_parser(
        "predict", help="Predict one well with ConvNeXt + PF/FFBSi"
    )
    prediction.add_argument("--horizontal", required=True)
    prediction.add_argument("--typewell", required=True)
    prediction.add_argument("--checkpoints", nargs="+", required=True)
    prediction.add_argument("--transition-prior", required=True)
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--component-output")
    prediction.add_argument("--probability-output")
    prediction.add_argument("--device", default="auto")
    prediction.add_argument("--profiles", default="stable,stable,recovery,recovery")
    prediction.add_argument("--particles", type=int, default=384)
    prediction.add_argument("--trajectories", type=int, default=64)
    prediction.add_argument("--block-bins", type=int, default=2)
    prediction.add_argument("--neural-guidance", type=float, default=0.0)
    prediction.add_argument("--neural-weight", type=float, default=0.50)
    prediction.add_argument("--seed", type=int, default=42)

    evaluate = commands.add_parser(
        "evaluate", help="Fit a fold-local transition prior and evaluate PF+FFBSi"
    )
    evaluate.add_argument("--cache-dir", required=True)
    evaluate.add_argument("--data-dir", required=True)
    evaluate.add_argument("--fold-table", required=True)
    evaluate.add_argument("--fold", type=int, required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--neural-checkpoint")
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--profiles", default="stable,balanced,agile")
    evaluate.add_argument("--particles", type=int, default=384)
    evaluate.add_argument("--trajectories", type=int, default=48)
    evaluate.add_argument("--block-bins", type=int, default=2)
    evaluate.add_argument("--neural-guidance", type=float, default=0.0)
    evaluate.add_argument(
        "--blend-weights", default="0.25,0.50,0.75,0.90",
        help="Comma-separated ConvNeXt path weights",
    )
    evaluate.add_argument(
        "--fallback-thresholds",
        default="20,30,40,50",
        help="Use ConvNeXt for wells whose PF/ConvNeXt path disagreement exceeds a threshold",
    )
    evaluate.add_argument("--max-wells", type=int)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--force-prior", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "fit-prior":
        fit_prior_command(args)
    elif args.command == "predict":
        predict_command(args)
    elif args.command == "evaluate":
        evaluate_command(args)


if __name__ == "__main__":
    main()
