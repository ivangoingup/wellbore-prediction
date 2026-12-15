"""Построение фиксированных двумерных примеров «позиция по горизонтали × TVT опорной скважины».

Модуль использует только NumPy/Pandas, поэтому геометрию данных и контроль
утечек можно тестировать без установки PyTorch. Нейросетевая модель и CLI
обучения находятся в ``alignment_unet.py``.

Целевая координата — TVT_REF относительно последнего видимого ``TVT_input``.
Соответствие может возрастать, убывать или оставаться постоянным; глобальное
ограничение монотонности не накладывается.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from gr_canonicalization import CanonicalGRConfig, canonicalize_gr_pair


@dataclass(frozen=True)
class AlignmentConfig:
    visible_samples: int = 1024
    # Победитель использовал 10 000 / ±100. Локальный аудит 773 скважин выявил
    # два горизонта длиной до 10 052 строк и одну траекторию до −103,78 фута,
    # поэтому значения ниже покрывают все обучающие цели без скрытого обрезания.
    target_samples: int = 10100
    horizontal_bin_samples: int = 32
    tvt_radius_ft: float = 105.0
    tvt_step_ft: float = 0.5
    target_temperature_ft: float = 1.5
    visible_loss_weight: float = 0.20
    target_loss_weight: float = 1.0
    coordinate_scale_ft: float = 10000.0

    @property
    def visible_bins(self) -> int:
        return int(np.ceil(self.visible_samples / self.horizontal_bin_samples))

    @property
    def target_bins(self) -> int:
        return int(np.ceil(self.target_samples / self.horizontal_bin_samples))

    @property
    def horizontal_bins(self) -> int:
        return self.visible_bins + self.target_bins

    @property
    def tvt_bins(self) -> int:
        return int(round(2.0 * self.tvt_radius_ft / self.tvt_step_ft))

    @property
    def relative_tvt_grid(self) -> np.ndarray:
        return -self.tvt_radius_ft + np.arange(self.tvt_bins, dtype=np.float32) * self.tvt_step_ft


ALIGNMENT_CHANNELS: Tuple[str, ...] = (
    "horizontal_gr_mean",
    "horizontal_gr_std",
    "horizontal_gr_nan_rate",
    "horizontal_gr_slope",
    "horizontal_gr_last_minus_first",
    "horizontal_gr_quadratic",
    "horizontal_gr_linear",
    "horizontal_gr_fit_rmse",
    "visible_tvt_relative",
    "visible_tvt_mask",
    "typewell_gr_norm",
    "typewell_missing_or_outside",
    "candidate_relative_tvt",
    "abs_gr_gap",
    "abs_visible_tvt_gap",
    "z_diff_flat_surface",
    "x_offset",
    "y_offset",
)

CACHE_SCHEMA_VERSION = 2


@dataclass
class AlignmentExample:
    well_id: str
    image: np.ndarray
    target_distribution: np.ndarray
    loss_weight: np.ndarray
    row_count: np.ndarray
    true_tvt_relative: np.ndarray
    bin_md: np.ndarray
    bin_is_target: np.ndarray
    bin_valid: np.ndarray
    relative_tvt_grid: np.ndarray
    anchor_tvt: float
    ps_index: int
    ps_md: float
    ps_bin: int
    calibration_metadata: Dict[str, float | int | bool | str]


def discover_well_pairs(data_dir: str | Path) -> Dict[str, Tuple[Path, Path]]:
    data_dir = Path(data_dir)
    pairs: Dict[str, Tuple[Path, Path]] = {}
    for horizontal in sorted(data_dir.glob("*__horizontal_well.csv")):
        well_id = horizontal.name.replace("__horizontal_well.csv", "")
        typewells = sorted(data_dir.glob(f"{well_id}__typewell*.csv"))
        if typewells:
            pairs[well_id] = (horizontal, typewells[0])
    if not pairs:
        raise FileNotFoundError(f"no horizontal/typewell pairs found under {data_dir}")
    return pairs


def _prediction_start(horizontal: pd.DataFrame) -> int:
    visible = np.flatnonzero(horizontal["TVT_input"].notna().to_numpy())
    if not len(visible):
        raise ValueError("TVT_input contains no visible value")
    return int(visible[-1])


def _fixed_bin_indices(n_rows: int, ps_index: int, config: AlignmentConfig) -> List[np.ndarray]:
    """Создать видимые бины с дополнением слева и целевые бины с дополнением справа.

    Видимые и целевые строки группируются отдельно, поэтому бин с точкой
    Prediction Start никогда не смешивает размеченные строки префикса с целевыми.
    """

    step = config.horizontal_bin_samples
    visible_start = ps_index - config.visible_samples + 1
    visible_slots = np.arange(visible_start, ps_index + 1, dtype=int)
    visible_slots[(visible_slots < 0) | (visible_slots >= n_rows)] = -1
    target_slots = np.arange(ps_index + 1, ps_index + 1 + config.target_samples, dtype=int)
    target_slots[(target_slots < 0) | (target_slots >= n_rows)] = -1
    all_slots = np.concatenate([visible_slots, target_slots])
    expected = config.horizontal_bins * step
    if len(all_slots) < expected:
        all_slots = np.pad(all_slots, (0, expected - len(all_slots)), constant_values=-1)
    return [all_slots[i * step : (i + 1) * step] for i in range(config.horizontal_bins)]


def _linear_slope(values: np.ndarray) -> float:
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return 0.0
    x = np.linspace(-1.0, 1.0, len(values))[valid]
    return float(np.polyfit(x, values[valid], 1)[0])


def _bin_statistics(values: np.ndarray) -> Tuple[float, ...]:
    valid = np.isfinite(values)
    nan_rate = 1.0 - float(valid.mean()) if len(values) else 1.0
    if not valid.any():
        return (0.0, 0.0, nan_rate, 0.0, 0.0, 0.0, 0.0, 0.0)
    y = values[valid]
    mean = float(np.mean(y))
    std = float(np.std(y))
    slope = _linear_slope(values)
    delta = float(y[-1] - y[0]) if len(y) >= 2 else 0.0
    quad = linear = rmse = 0.0
    if len(y) >= 3:
        x = np.linspace(-1.0, 1.0, len(values))[valid]
        coeff = np.polyfit(x, y, 2)
        fitted = np.polyval(coeff, x)
        quad, linear = float(coeff[0]), float(coeff[1])
        rmse = float(np.sqrt(np.mean((y - fitted) ** 2)))
    return mean, std, nan_rate, slope, delta, quad, linear, rmse


def _soft_target(center: float, grid: np.ndarray, temperature: float) -> np.ndarray:
    distance = np.abs(grid.astype(float) - center)
    probability = np.exp(-distance / max(temperature, 1e-6))
    probability /= probability.sum()
    return probability.astype(np.float32)


def build_alignment_example(
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    well_id: str = "unknown",
    config: AlignmentConfig | None = None,
    canonical_config: CanonicalGRConfig | None = None,
) -> AlignmentExample:
    config = config or AlignmentConfig()
    canonical_config = canonical_config or CanonicalGRConfig()
    required = {"MD", "X", "Y", "Z", "GR", "TVT_input"}
    if missing := required - set(horizontal_df.columns):
        raise ValueError(f"horizontal dataframe missing columns: {sorted(missing)}")
    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True).copy()
    typewell = typewell_df.sort_values("TVT").reset_index(drop=True).copy()
    ps_index = _prediction_start(horizontal)
    anchor_tvt = float(horizontal.loc[ps_index, "TVT_input"])
    ps_md = float(horizontal.loc[ps_index, "MD"])
    canonical = canonicalize_gr_pair(horizontal, typewell, canonical_config)

    bins = _fixed_bin_indices(len(horizontal), ps_index, config)
    h_count = config.horizontal_bins
    grid = config.relative_tvt_grid
    w_count = len(grid)
    ps_bin = config.visible_bins - 1

    horizontal_features = np.zeros((h_count, 10), dtype=np.float32)
    z_offset = np.zeros(h_count, dtype=np.float32)
    x_offset = np.zeros(h_count, dtype=np.float32)
    y_offset = np.zeros(h_count, dtype=np.float32)
    bin_md = np.full(h_count, np.nan, dtype=np.float32)
    bin_valid = np.zeros(h_count, dtype=bool)
    bin_target = np.arange(h_count) >= config.visible_bins
    row_count = np.zeros(h_count, dtype=np.float32)
    true_rel = np.full(h_count, np.nan, dtype=np.float32)

    ps_xyz = horizontal.loc[ps_index, ["X", "Y", "Z"]].to_numpy(dtype=float)
    has_truth = "TVT" in horizontal.columns and horizontal["TVT"].notna().any()
    for bin_index, indices in enumerate(bins):
        valid_indices = indices[indices >= 0]
        if not len(valid_indices):
            continue
        bin_valid[bin_index] = True
        row_count[bin_index] = len(valid_indices)
        values = canonical.horizontal_norm[valid_indices]
        horizontal_features[bin_index, :8] = _bin_statistics(values)
        visible_tvt = horizontal.loc[valid_indices, "TVT_input"].to_numpy(dtype=float)
        visible_tvt = visible_tvt[np.isfinite(visible_tvt)]
        if len(visible_tvt):
            horizontal_features[bin_index, 8] = float(np.median(visible_tvt) - anchor_tvt)
            horizontal_features[bin_index, 9] = 1.0
        bin_md[bin_index] = float(horizontal.loc[valid_indices, "MD"].mean())
        xyz = horizontal.loc[valid_indices, ["X", "Y", "Z"]].mean().to_numpy(dtype=float)
        x_offset[bin_index] = float((xyz[0] - ps_xyz[0]) / config.coordinate_scale_ft)
        y_offset[bin_index] = float((xyz[1] - ps_xyz[1]) / config.coordinate_scale_ft)
        z_offset[bin_index] = float(xyz[2] - ps_xyz[2])
        if has_truth:
            truth = horizontal.loc[valid_indices, "TVT"].to_numpy(dtype=float)
            truth = truth[np.isfinite(truth)]
            if len(truth):
                true_rel[bin_index] = float(np.median(truth) - anchor_tvt)

    tw_tvt = typewell["TVT"].to_numpy(dtype=float)
    tw_norm = canonical.typewell_norm
    candidate_abs = anchor_tvt + grid
    supported = (candidate_abs >= np.nanmin(tw_tvt)) & (candidate_abs <= np.nanmax(tw_tvt))
    tw_grid_gr = np.full(w_count, np.nan, dtype=np.float32)
    if np.isfinite(tw_norm).sum() >= 2:
        tw_grid_gr[supported] = np.interp(candidate_abs[supported], tw_tvt, tw_norm).astype(np.float32)
    tw_missing = ~np.isfinite(tw_grid_gr)
    tw_grid_gr = np.nan_to_num(tw_grid_gr, nan=0.0)

    image = np.zeros((len(ALIGNMENT_CHANNELS), h_count, w_count), dtype=np.float32)
    for feature_index in range(8):
        image[feature_index] = horizontal_features[:, feature_index, None]
    image[8] = horizontal_features[:, 8, None] / config.tvt_radius_ft
    image[9] = horizontal_features[:, 9, None]
    image[10] = tw_grid_gr[None, :]
    image[11] = tw_missing.astype(np.float32)[None, :]
    image[12] = grid[None, :] / config.tvt_radius_ft
    image[13] = np.abs(horizontal_features[:, 0, None] - tw_grid_gr[None, :])
    image[13] *= (1.0 - horizontal_features[:, 2, None])
    image[13][:, tw_missing] = 0.0
    image[14] = (
        np.abs(horizontal_features[:, 8, None] - grid[None, :]) / config.tvt_radius_ft
    ) * horizontal_features[:, 9, None]
    # Если бы локальная структурная поверхность была плоской, TVT + Z было бы постоянным.
    # Этот канал измеряет отклонение каждого кандидата от такого априорного предположения.
    image[15] = (grid[None, :] + z_offset[:, None]) / config.tvt_radius_ft
    image[16] = x_offset[:, None]
    image[17] = y_offset[:, None]
    image[:, ~bin_valid, :] = 0.0

    target = np.zeros((h_count, w_count), dtype=np.float32)
    loss_weight = np.zeros(h_count, dtype=np.float32)
    for i, center in enumerate(true_rel):
        if not bin_valid[i] or not np.isfinite(center):
            continue
        if center < grid[0] or center > grid[-1]:
            continue
        target[i] = _soft_target(float(center), grid, config.target_temperature_ft)
        loss_weight[i] = config.target_loss_weight if bin_target[i] else config.visible_loss_weight

    return AlignmentExample(
        well_id=well_id,
        image=image,
        target_distribution=target,
        loss_weight=loss_weight,
        row_count=row_count,
        true_tvt_relative=true_rel,
        bin_md=bin_md,
        bin_is_target=bin_target,
        bin_valid=bin_valid,
        relative_tvt_grid=grid,
        anchor_tvt=anchor_tvt,
        ps_index=ps_index,
        ps_md=ps_md,
        ps_bin=ps_bin,
        calibration_metadata=canonical.metadata,
    )


def build_alignment_example_from_paths(
    horizontal_path: str | Path,
    typewell_path: str | Path,
    config: AlignmentConfig | None = None,
    canonical_config: CanonicalGRConfig | None = None,
) -> AlignmentExample:
    horizontal_path = Path(horizontal_path)
    well_id = horizontal_path.name.replace("__horizontal_well.csv", "")
    return build_alignment_example(
        pd.read_csv(horizontal_path),
        pd.read_csv(typewell_path),
        well_id=well_id,
        config=config,
        canonical_config=canonical_config,
    )


def save_alignment_example(example: AlignmentExample, path: str | Path) -> Path:
    """Сохранить компактный кэш float16 для набора данных PyTorch."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        well_id=np.array(example.well_id),
        image=example.image.astype(np.float16),
        target_distribution=example.target_distribution.astype(np.float16),
        loss_weight=example.loss_weight.astype(np.float32),
        row_count=example.row_count.astype(np.float32),
        true_tvt_relative=example.true_tvt_relative.astype(np.float32),
        bin_md=example.bin_md.astype(np.float32),
        bin_is_target=example.bin_is_target.astype(np.uint8),
        bin_valid=example.bin_valid.astype(np.uint8),
        relative_tvt_grid=example.relative_tvt_grid.astype(np.float32),
        anchor_tvt=np.array(example.anchor_tvt, dtype=np.float64),
        ps_index=np.array(example.ps_index, dtype=np.int64),
        ps_md=np.array(example.ps_md, dtype=np.float64),
        ps_bin=np.array(example.ps_bin, dtype=np.int64),
        calibration_metadata=np.array(json.dumps(example.calibration_metadata)),
    )
    return path


def load_alignment_example(path: str | Path) -> AlignmentExample:
    with np.load(path, allow_pickle=False) as data:
        return AlignmentExample(
            well_id=str(data["well_id"].item()),
            image=data["image"].astype(np.float32),
            target_distribution=data["target_distribution"].astype(np.float32),
            loss_weight=data["loss_weight"].astype(np.float32),
            row_count=data["row_count"].astype(np.float32),
            true_tvt_relative=data["true_tvt_relative"].astype(np.float32),
            bin_md=data["bin_md"].astype(np.float32),
            bin_is_target=data["bin_is_target"].astype(bool),
            bin_valid=data["bin_valid"].astype(bool),
            relative_tvt_grid=data["relative_tvt_grid"].astype(np.float32),
            anchor_tvt=float(data["anchor_tvt"].item()),
            ps_index=int(data["ps_index"].item()),
            ps_md=float(data["ps_md"].item()),
            ps_bin=int(data["ps_bin"].item()),
            calibration_metadata=json.loads(str(data["calibration_metadata"].item())),
        )


def decode_probability_map(
    probability: np.ndarray,
    example: AlignmentExample,
    enforce_ps_anchor: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Вернуть ожидаемый относительный TVT и апостериорное стандартное отклонение по бинам."""

    probability = np.asarray(probability, dtype=float)
    if probability.shape != example.target_distribution.shape:
        raise ValueError(
            f"probability shape {probability.shape} != expected {example.target_distribution.shape}"
        )
    total = probability.sum(axis=1, keepdims=True)
    probability = probability / np.maximum(total, 1e-12)
    grid = example.relative_tvt_grid.astype(float)
    expected = probability @ grid
    variance = probability @ (grid**2) - expected**2
    uncertainty = np.sqrt(np.maximum(variance, 0.0))
    if enforce_ps_anchor and np.isfinite(expected[example.ps_bin]):
        expected -= expected[example.ps_bin]
    return expected.astype(np.float32), uncertainty.astype(np.float32)


def interpolate_bins_to_rows(
    horizontal_df: pd.DataFrame,
    example: AlignmentExample,
    relative_tvt_by_bin: np.ndarray,
    uncertainty_by_bin: np.ndarray,
) -> pd.DataFrame:
    """Интерполировать прогнозы целевых бинов обратно на каждую строку после PS."""

    horizontal = horizontal_df.sort_values("MD").reset_index(drop=True)
    target_rows = np.arange(example.ps_index + 1, len(horizontal), dtype=int)
    target_bins = example.bin_is_target & example.bin_valid & np.isfinite(example.bin_md)
    md_knots = np.concatenate([[example.ps_md], example.bin_md[target_bins].astype(float)])
    rel_knots = np.concatenate([[0.0], np.asarray(relative_tvt_by_bin)[target_bins].astype(float)])
    unc_knots = np.concatenate([[0.0], np.asarray(uncertainty_by_bin)[target_bins].astype(float)])
    order = np.argsort(md_knots)
    md_knots, rel_knots, unc_knots = md_knots[order], rel_knots[order], unc_knots[order]
    row_md = horizontal.loc[target_rows, "MD"].to_numpy(dtype=float)
    rel = np.interp(row_md, md_knots, rel_knots)
    uncertainty = np.interp(row_md, md_knots, unc_knots)
    direction_delta = np.gradient(rel, row_md) if len(row_md) > 1 else np.zeros_like(rel)
    direction = np.where(direction_delta > 0.002, "increasing", np.where(direction_delta < -0.002, "decreasing", "constant"))
    return pd.DataFrame(
        {
            "row_index": target_rows,
            "MD": row_md,
            "TVT_pred": example.anchor_tvt + rel,
            "TVT_relative_pred": rel,
            "TVT_uncertainty": uncertainty,
            "TVT_direction": direction,
        }
    )


def alignment_manifest(
    config: AlignmentConfig,
    canonical_config: CanonicalGRConfig,
) -> Dict[str, object]:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "alignment_config": asdict(config),
        "canonical_gr_config": asdict(canonical_config),
        "channels": list(ALIGNMENT_CHANNELS),
    }
