"""Вычислительно эффективные аугментации выравнивания из решения победителя.

В исходном решении наиболее важными оказались имитация сдвига по Z и аффинные
преобразования GR опорной скважины. Реализация ниже работает с кэшированными
двумерными примерами, поэтому применяет эти две аугментации без повторной
сборки признаков из CSV на каждой эпохе. Также доступны недорогие маски хвоста,
каналов и последовательных участков опорной скважины, применявшиеся победителем.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from alignment_data import ALIGNMENT_CHANNELS, AlignmentExample


@dataclass(frozen=True)
class AlignmentAugmentationConfig:
    enabled: bool = False
    z_shift_probability: float = 0.30
    gr_affine_probability: float = 0.70
    gr_scale_min: float = 0.75
    gr_scale_max: float = 1.25
    gr_offset_std: float = 0.20
    gr_path_noise_std_ft: float = 0.75
    channel_mask_probability: float = 0.20
    typewell_mask_probability: float = 0.20
    tail_crop_probability: float = 0.20
    min_tail_fraction: float = 0.65
    bootstrap_block_min: int = 4
    bootstrap_block_max: int = 20


def _soft_target(center: float, grid: np.ndarray, temperature: float) -> np.ndarray:
    probability = np.exp(-np.abs(grid - center) / max(float(temperature), 1e-6))
    probability /= max(float(probability.sum()), 1e-12)
    return probability.astype(np.float32)


def _z_offset(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    radius = max(abs(float(grid[0])), abs(float(grid[-1])))
    zero_index = int(np.argmin(np.abs(grid)))
    return (
        image[ALIGNMENT_CHANNELS.index("z_diff_flat_surface"), :, zero_index]
        * radius
        - float(grid[zero_index])
    ).astype(float)


def _bootstrap_path(
    original: np.ndarray,
    rng: np.random.Generator,
    config: AlignmentAugmentationConfig,
    grid: np.ndarray,
) -> np.ndarray | None:
    increments = np.diff(np.concatenate([[0.0], original.astype(float)]))
    if len(increments) < config.bootstrap_block_min:
        return None
    for _ in range(12):
        sampled: list[float] = []
        while len(sampled) < len(increments):
            block = int(
                rng.integers(
                    config.bootstrap_block_min,
                    config.bootstrap_block_max + 1,
                )
            )
            start = int(rng.integers(0, max(len(increments) - block + 1, 1)))
            sampled.extend(increments[start : start + block].tolist())
        path = np.cumsum(np.asarray(sampled[: len(increments)], dtype=float))
        # Оставляем запас, чтобы сглаженная цель не скапливалась на границе.
        if path.min() >= grid[2] and path.max() <= grid[-3]:
            return path
    return None


def _apply_z_shift(
    image: np.ndarray,
    target: np.ndarray,
    true_relative: np.ndarray,
    example: AlignmentExample,
    rng: np.random.Generator,
    config: AlignmentAugmentationConfig,
) -> None:
    active = np.flatnonzero(
        example.bin_valid
        & example.bin_is_target
        & np.isfinite(example.true_tvt_relative)
    )
    if len(active) < config.bootstrap_block_min:
        return
    grid = example.relative_tvt_grid.astype(float)
    original = example.true_tvt_relative[active].astype(float)
    sampled = _bootstrap_path(original, rng, config, grid)
    if sampled is None:
        return

    old_z = _z_offset(image, grid)
    new_z = old_z.copy()
    # При имитации сдвига по Z из решения победителя величина S = TVT + Z не меняется.
    new_z[active] += original - sampled
    radius = max(abs(float(grid[0])), abs(float(grid[-1])))
    image[ALIGNMENT_CHANNELS.index("z_diff_flat_surface")] = (
        grid[None, :] + new_z[:, None]
    ) / radius

    typewell_gr = image[ALIGNMENT_CHANNELS.index("typewell_gr_norm"), 0].astype(float)
    typewell_missing = image[
        ALIGNMENT_CHANNELS.index("typewell_missing_or_outside"), 0
    ].astype(bool)
    original_horizontal = image[
        ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), :, 0
    ].astype(float)
    original_match = np.interp(original, grid, typewell_gr)
    residual = original_horizontal[active] - original_match
    if len(residual) > 1:
        residual = np.roll(residual, int(rng.integers(0, len(residual))))
    noise = gaussian_filter1d(
        rng.normal(0.0, config.gr_path_noise_std_ft, size=len(active)),
        sigma=3.0,
        mode="nearest",
    )
    matched = np.interp(sampled + noise, grid, typewell_gr)
    regenerated = matched + 0.5 * residual
    image[ALIGNMENT_CHANNELS.index("horizontal_gr_mean"), active] = regenerated[:, None]

    nan_rate = image[ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate"), :, 0]
    gap = np.abs(regenerated[:, None] - typewell_gr[None, :])
    gap *= (1.0 - nan_rate[active, None])
    gap[:, typewell_missing] = 0.0
    image[ALIGNMENT_CHANNELS.index("abs_gr_gap"), active] = gap

    temperature = float(example.calibration_metadata.get("target_temperature_ft", 1.5))
    # Метаданные кэша появились раньше этого поля; 1,5 фута — зафиксированное значение.
    for bin_index, center in zip(active, sampled):
        target[bin_index] = _soft_target(center, grid, temperature)
        true_relative[bin_index] = np.float32(center)

    # Кэшированные априорные признаки семейств победителя рассчитаны для исходной
    # скважины. Сохраняем их геометрическую согласованность с имитируемой траекторией
    # TVT/Z, чтобы аугментация не превращала их в коррелирующий с целью шум.
    channel_names = example.calibration_metadata.get("alignment_channels")
    if isinstance(channel_names, list) and len(channel_names) == image.shape[0]:
        channel_index = {str(name): index for index, name in enumerate(channel_names)}
        tvt_shift = sampled - original

        pf_probability_name = "pf_posterior_log_density"
        pf_gap_name = "abs_candidate_minus_pf_tvt"
        if pf_probability_name in channel_index and pf_gap_name in channel_index:
            probability_index = channel_index[pf_probability_name]
            gap_index = channel_index[pf_gap_name]
            width = len(grid)
            probability = np.expm1(
                np.maximum(image[probability_index].astype(float), 0.0)
            ) / max(width, 1)
            for bin_index, delta in zip(active, tvt_shift):
                shifted = np.interp(
                    grid - float(delta),
                    grid,
                    probability[bin_index],
                    left=0.0,
                    right=0.0,
                )
                total = float(shifted.sum())
                if total > 0:
                    probability[bin_index] = shifted / total
            image[probability_index] = np.log1p(probability * width).astype(np.float32)
            pf_path = probability @ grid
            image[gap_index] = (
                np.abs(grid[None, :] - pf_path[:, None]) / radius
            ).astype(np.float32)
            pf_invalid = ~example.bin_valid | ~example.bin_is_target
            image[probability_index, pf_invalid] = 0.0
            image[gap_index, pf_invalid] = 0.0

        xy_path_name = "xy_predicted_tvt_relative"
        xy_delta_name = "xy_predicted_tvt_delta"
        xy_gap_name = "abs_candidate_minus_xy_tvt"
        if all(name in channel_index for name in (xy_path_name, xy_delta_name, xy_gap_name)):
            path_index = channel_index[xy_path_name]
            delta_index = channel_index[xy_delta_name]
            gap_index = channel_index[xy_gap_name]
            xy_path = image[path_index, :, 0].astype(float) * radius
            xy_path[active] += tvt_shift
            xy_delta = np.zeros_like(xy_path)
            xy_delta[1:] = np.diff(xy_path)
            delta_scale = float(example.calibration_metadata.get("xy_delta_scale_ft", 5.0))
            image[path_index] = (xy_path[:, None] / radius).astype(np.float32)
            image[delta_index] = np.clip(
                xy_delta[:, None] / max(delta_scale, 1e-6), -4.0, 4.0
            ).astype(np.float32)
            image[gap_index] = (
                np.abs(grid[None, :] - xy_path[:, None]) / radius
            ).astype(np.float32)
            image[path_index, ~example.bin_valid] = 0.0
            image[delta_index, ~example.bin_valid] = 0.0
            image[gap_index, ~example.bin_valid] = 0.0


def _apply_gr_affine(
    image: np.ndarray,
    rng: np.random.Generator,
    config: AlignmentAugmentationConfig,
) -> None:
    scale = float(rng.uniform(config.gr_scale_min, config.gr_scale_max))
    offset = float(rng.normal(0.0, config.gr_offset_std))
    typewell_index = ALIGNMENT_CHANNELS.index("typewell_gr_norm")
    missing_index = ALIGNMENT_CHANNELS.index("typewell_missing_or_outside")
    horizontal_index = ALIGNMENT_CHANNELS.index("horizontal_gr_mean")
    nan_index = ALIGNMENT_CHANNELS.index("horizontal_gr_nan_rate")
    gap_index = ALIGNMENT_CHANNELS.index("abs_gr_gap")
    transformed = scale * image[typewell_index, 0].astype(float) + offset
    missing = image[missing_index, 0] > 0.5
    transformed[missing] = 0.0
    image[typewell_index] = transformed[None, :]
    horizontal = image[horizontal_index, :, 0].astype(float)
    coverage = 1.0 - image[nan_index, :, 0].astype(float)
    gap = np.abs(horizontal[:, None] - transformed[None, :]) * coverage[:, None]
    gap[:, missing] = 0.0
    image[gap_index] = gap


def augment_alignment_example(
    example: AlignmentExample,
    config: AlignmentAugmentationConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Вернуть аугментированные копии массивов, используемых циклом обучения."""

    image = example.image.copy()
    target = example.target_distribution.copy()
    loss_weight = example.loss_weight.copy()
    row_count = example.row_count.copy()
    true_relative = example.true_tvt_relative.copy()
    bin_is_target = example.bin_is_target.copy()

    if not config.enabled:
        return {
            "image": image,
            "target": target,
            "loss_weight": loss_weight,
            "row_count": row_count,
            "true_tvt_relative": true_relative,
            "bin_is_target": bin_is_target,
        }

    if rng.random() < config.z_shift_probability:
        _apply_z_shift(image, target, true_relative, example, rng, config)
    if rng.random() < config.gr_affine_probability:
        _apply_gr_affine(image, rng, config)

    if rng.random() < config.typewell_mask_probability:
        width = image.shape[2]
        mask_width = int(rng.integers(4, max(5, min(40, width // 8))))
        start = int(rng.integers(0, max(width - mask_width + 1, 1)))
        chosen = slice(start, start + mask_width)
        image[ALIGNMENT_CHANNELS.index("typewell_gr_norm"), :, chosen] = 0.0
        image[ALIGNMENT_CHANNELS.index("typewell_missing_or_outside"), :, chosen] = 1.0
        image[ALIGNMENT_CHANNELS.index("abs_gr_gap"), :, chosen] = 0.0

    if rng.random() < config.channel_mask_probability:
        # Маскируем обучаемые сигнальные каналы, но не явную координату кандидата.
        candidates = np.array([0, 1, 3, 4, 5, 6, 7, 10, 13, 16, 17], dtype=int)
        candidates = candidates[candidates < image.shape[0]]
        count = min(int(rng.integers(1, 4)), len(candidates))
        if count:
            image[rng.choice(candidates, size=count, replace=False)] = 0.0

    if rng.random() < config.tail_crop_probability:
        active = np.flatnonzero(example.bin_valid & example.bin_is_target)
        if len(active) > 4:
            keep = int(
                rng.integers(
                    max(4, int(np.ceil(config.min_tail_fraction * len(active)))),
                    len(active) + 1,
                )
            )
            cropped = active[keep:]
            image[:, cropped] = 0.0
            target[cropped] = 0.0
            loss_weight[cropped] = 0.0
            row_count[cropped] = 0.0
            true_relative[cropped] = np.nan
            bin_is_target[cropped] = False

    return {
        "image": image.astype(np.float32),
        "target": target.astype(np.float32),
        "loss_weight": loss_weight.astype(np.float32),
        "row_count": row_count.astype(np.float32),
        "true_tvt_relative": true_relative.astype(np.float32),
        "bin_is_target": bin_is_target.astype(bool),
    }
