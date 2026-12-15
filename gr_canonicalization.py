"""Канонизация гамма-каротажа пар горизонтальных и опорных скважин без утечки.

Горизонтальный каротаж и назначенная опорная скважина измеряются разными
инструментами и в разных условиях ствола, поэтому их абсолютные шкалы API нельзя
сравнивать напрямую. Модуль обучает отдельную калибровку для каждой скважины
только по видимому префиксу: ``(TVT_input, горизонтальный GR)`` агрегируется на
оси TVT опорной скважины, сигнал опорной скважины приводится к тому же разрешению
и устойчиво отображается в шкалу горизонтального прибора, после чего обе кривые
выражаются в единой устойчивой канонической шкале.

Значения ``TVT`` не используются. В частности, целевой TVT после Prediction Start
не может попасть в канонизацию.

Исходные, скорректированные/калиброванные и нормализованные сигналы намеренно
хранятся отдельными массивами согласно разделам 11–12 AGENT_HANDOFF_RU.md.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.ndimage import gaussian_filter1d
except ImportError:  # pragma: no cover — scipy является зависимостью проекта
    gaussian_filter1d = None


@dataclass(frozen=True)
class CanonicalGRConfig:
    """Конфигурация калибровки GR одной скважины."""

    tvt_bin_size_ft: float = 0.5
    min_bin_count: int = 2
    min_affine_pairs: int = 8
    huber_delta: float = 1.5
    huber_iterations: int = 30
    resolution_sigmas_samples: Tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0)
    visible_blend_weight: float = 0.65
    visible_blend_decay_ft: float = 4.0
    normalization_radius_ft: float = 120.0
    scale_floor_api: float = 1.0
    # По умолчанию отключено: без флагов контроля качества ствола/прибора
    # экстремальное значение после PS может отражать реальную геологию. Поэтому
    # безопаснее сохранить его и положиться на normalized_clip, чем молча обрезать
    # по квантилям префикса.
    winsorize_horizontal: bool = False
    corrected_clip_quantiles: Tuple[float, float] = (0.005, 0.995)
    normalized_clip: float = 8.0


@dataclass
class CanonicalGRResult:
    """Канонические сигналы, выровненные по порядку строк входного dataframe."""

    horizontal_raw: np.ndarray
    horizontal_corrected: np.ndarray
    horizontal_norm: np.ndarray
    horizontal_is_nan: np.ndarray
    typewell_raw: np.ndarray
    typewell_calibrated: np.ndarray
    typewell_norm: np.ndarray
    typewell_is_nan: np.ndarray
    calibration_bins_tvt: np.ndarray
    calibration_bins_gr: np.ndarray
    calibration_bins_count: np.ndarray
    metadata: Dict[str, float | int | bool | str]


def _finite_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Линейная интерполяция, возвращающая NaN вне поддерживаемого интервала."""

    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    valid = np.isfinite(xp) & np.isfinite(fp)
    out = np.full(x.shape, np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    order = np.argsort(xp[valid])
    xp_valid = xp[valid][order]
    fp_valid = fp[valid][order]
    inside = np.isfinite(x) & (x >= xp_valid[0]) & (x <= xp_valid[-1])
    out[inside] = np.interp(x[inside], xp_valid, fp_valid)
    return out


def _fill_signal(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    series = pd.Series(values).interpolate(limit_direction="both")
    if series.notna().any():
        series = series.fillna(series.median())
    else:
        series[:] = 0.0
    return series.to_numpy(dtype=float)


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    filled = _fill_signal(values)
    if sigma <= 0:
        return filled
    if gaussian_filter1d is not None:
        return gaussian_filter1d(filled, sigma=sigma, mode="nearest")
    radius = max(int(round(3.0 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(filled, radius, mode="edge"), kernel, mode="valid")


def _weighted_rmse(residual: np.ndarray, weight: np.ndarray) -> float:
    valid = np.isfinite(residual) & np.isfinite(weight) & (weight > 0)
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.average(residual[valid] ** 2, weights=weight[valid])))


def _robust_affine(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    config: CanonicalGRConfig,
) -> Tuple[float, float, float]:
    """Оценить ``y = slope*x + intercept`` методом Huber IRLS."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sample_weight = np.asarray(sample_weight, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(sample_weight) & (sample_weight > 0)
    x, y, sample_weight = x[valid], y[valid], sample_weight[valid]
    if len(x) < 2 or np.nanstd(x) < 1e-8:
        offset = float(np.nanmedian(y) - np.nanmedian(x)) if len(x) else 0.0
        return 1.0, offset, float("nan")

    design = np.column_stack([x, np.ones_like(x)])
    weight = sample_weight.copy()
    beta = np.array([1.0, float(np.nanmedian(y) - np.nanmedian(x))])
    for _ in range(config.huber_iterations):
        sw = np.sqrt(np.maximum(weight, 1e-12))
        new_beta, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        residual = y - design @ new_beta
        mad = np.median(np.abs(residual - np.median(residual)))
        scale = max(1.4826 * mad, config.scale_floor_api)
        cutoff = config.huber_delta * scale
        huber_weight = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-12))
        weight = sample_weight * huber_weight
        if np.max(np.abs(new_beta - beta)) < 1e-7:
            beta = new_beta
            break
        beta = new_beta

    residual = y - design @ beta
    return float(beta[0]), float(beta[1]), _weighted_rmse(residual, sample_weight)


def _robust_center_scale(values: np.ndarray, floor: float) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0.0, max(floor, 1.0)
    center = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < floor:
        scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale < floor:
        scale = float(np.std(values))
    return center, max(scale, floor)


def aggregate_visible_gr(
    horizontal_df: pd.DataFrame,
    config: CanonicalGRConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Агрегировать видимый горизонтальный GR в бины TVT устойчивыми медианами."""

    valid = horizontal_df["TVT_input"].notna() & horizontal_df["GR"].notna()
    visible = horizontal_df.loc[valid, ["TVT_input", "GR"]].copy()
    if visible.empty:
        return np.array([]), np.array([]), np.array([], dtype=int)
    visible["_bin"] = (
        np.round(visible["TVT_input"].to_numpy(dtype=float) / config.tvt_bin_size_ft)
        * config.tvt_bin_size_ft
    )
    grouped = visible.groupby("_bin", sort=True)["GR"].agg(["median", "count"])
    grouped = grouped[grouped["count"] >= config.min_bin_count]
    return (
        grouped.index.to_numpy(dtype=float),
        grouped["median"].to_numpy(dtype=float),
        grouped["count"].to_numpy(dtype=int),
    )


def canonicalize_gr_pair(
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    config: CanonicalGRConfig | None = None,
) -> CanonicalGRResult:
    """Канонизировать одну пару горизонтальной/опорной скважин по видимому префиксу."""

    config = config or CanonicalGRConfig()
    required_h = {"GR", "TVT_input"}
    required_t = {"TVT", "GR"}
    if missing := required_h - set(horizontal_df.columns):
        raise ValueError(f"horizontal dataframe missing columns: {sorted(missing)}")
    if missing := required_t - set(typewell_df.columns):
        raise ValueError(f"typewell dataframe missing columns: {sorted(missing)}")

    h_raw = horizontal_df["GR"].to_numpy(dtype=float)
    tw_tvt = typewell_df["TVT"].to_numpy(dtype=float)
    tw_raw = typewell_df["GR"].to_numpy(dtype=float)
    order = np.argsort(tw_tvt)
    tw_tvt_sorted = tw_tvt[order]
    tw_raw_sorted = tw_raw[order]

    bin_tvt, bin_gr, bin_count = aggregate_visible_gr(horizontal_df, config)
    best = None
    candidate_sigmas = config.resolution_sigmas_samples or (0.0,)
    for sigma in candidate_sigmas:
        smoothed = _smooth(tw_raw_sorted, sigma)
        sampled = _finite_interp(bin_tvt, tw_tvt_sorted, smoothed)
        valid = np.isfinite(sampled) & np.isfinite(bin_gr)
        if valid.sum() < 2:
            continue
        weight = np.sqrt(np.maximum(bin_count[valid], 1)).clip(max=5.0)
        slope, intercept, fit_rmse = _robust_affine(
            sampled[valid], bin_gr[valid], weight, config
        )
        pred = slope * sampled[valid] + intercept
        score = _weighted_rmse(bin_gr[valid] - pred, weight)
        if best is None or score < best[0]:
            best = (score, float(sigma), slope, intercept, fit_rmse, smoothed)

    if best is None or len(bin_tvt) < config.min_affine_pairs:
        h_visible = h_raw[horizontal_df["TVT_input"].notna().to_numpy()]
        h_center = float(np.nanmedian(h_visible)) if np.isfinite(h_visible).any() else 0.0
        tw_center = float(np.nanmedian(tw_raw_sorted)) if np.isfinite(tw_raw_sorted).any() else 0.0
        best = (float("nan"), 0.0, 1.0, h_center - tw_center, float("nan"), _fill_signal(tw_raw_sorted))
        fallback = True
    else:
        fallback = False

    _, sigma, slope, intercept, fit_rmse, smoothed_tw = best
    affine_tw = slope * smoothed_tw + intercept

    visible_interp = _finite_interp(tw_tvt_sorted, bin_tvt, bin_gr)
    if len(bin_tvt):
        nearest = np.min(np.abs(tw_tvt_sorted[:, None] - bin_tvt[None, :]), axis=1)
        blend = config.visible_blend_weight * np.exp(
            -nearest / max(config.visible_blend_decay_ft, 1e-6)
        )
        blend[~np.isfinite(visible_interp)] = 0.0
    else:
        blend = np.zeros_like(tw_tvt_sorted)
    tw_blended_sorted = blend * np.nan_to_num(visible_interp) + (1.0 - blend) * affine_tw

    visible_raw = h_raw[horizontal_df["TVT_input"].notna().to_numpy()]
    finite_visible = visible_raw[np.isfinite(visible_raw)]
    if config.winsorize_horizontal and len(finite_visible) >= 5:
        lo, hi = np.quantile(finite_visible, config.corrected_clip_quantiles)
        h_corrected = np.where(np.isfinite(h_raw), np.clip(h_raw, lo, hi), np.nan)
    else:
        h_corrected = h_raw.copy()

    # Шлюз контроля качества только по префиксу. Смешивание полезно для большинства
    # скважин, но может вредить, если латеральные фации делают видимую горизонтальную
    # кривую плохой прямой заменой опорной. Вариант raw / affine / blended выбирается
    # только по видимому префиксу и никогда по скрытой цели.
    visible_tvt_all = horizontal_df["TVT_input"].to_numpy(dtype=float)
    pre_valid = np.isfinite(visible_tvt_all) & np.isfinite(h_corrected)
    calibration_candidates = {
        "raw": _fill_signal(tw_raw_sorted),
        "affine": affine_tw,
        "blended": tw_blended_sorted,
    }
    candidate_rmse: Dict[str, float] = {}
    for name, candidate in calibration_candidates.items():
        sampled = _finite_interp(visible_tvt_all, tw_tvt_sorted, candidate)
        residual = h_corrected[pre_valid] - sampled[pre_valid]
        candidate_rmse[name] = (
            float(np.sqrt(np.nanmean(residual**2)))
            if np.isfinite(residual).any()
            else float("inf")
        )
    selected_variant = min(candidate_rmse, key=candidate_rmse.get)
    tw_calibrated_sorted = calibration_candidates[selected_variant]

    anchor_values = horizontal_df.loc[horizontal_df["TVT_input"].notna(), "TVT_input"]
    anchor_tvt = float(anchor_values.iloc[-1]) if len(anchor_values) else float(np.nanmedian(tw_tvt_sorted))
    norm_mask = np.abs(tw_tvt_sorted - anchor_tvt) <= config.normalization_radius_ft
    norm_source = tw_calibrated_sorted[norm_mask]
    if np.isfinite(norm_source).sum() < 10:
        norm_source = tw_calibrated_sorted
    center, scale = _robust_center_scale(norm_source, config.scale_floor_api)
    h_norm = (h_corrected - center) / scale
    tw_norm_sorted = (tw_calibrated_sorted - center) / scale
    h_norm = np.clip(h_norm, -config.normalized_clip, config.normalized_clip)
    tw_norm_sorted = np.clip(tw_norm_sorted, -config.normalized_clip, config.normalized_clip)

    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    tw_calibrated = tw_calibrated_sorted[inverse_order]
    tw_norm = tw_norm_sorted[inverse_order]

    tw_at_visible_raw = _finite_interp(
        horizontal_df["TVT_input"].to_numpy(dtype=float), tw_tvt_sorted, _fill_signal(tw_raw_sorted)
    )
    tw_at_visible_cal = _finite_interp(
        horizontal_df["TVT_input"].to_numpy(dtype=float), tw_tvt_sorted, tw_calibrated_sorted
    )
    before = h_raw[pre_valid] - tw_at_visible_raw[pre_valid]
    after = h_corrected[pre_valid] - tw_at_visible_cal[pre_valid]

    metadata: Dict[str, float | int | bool | str] = {
        "anchor_tvt": anchor_tvt,
        "n_visible_samples": int(pre_valid.sum()),
        "n_calibration_bins": int(len(bin_tvt)),
        "affine_slope": float(slope),
        "affine_intercept": float(intercept),
        "resolution_sigma_samples": float(sigma),
        "affine_fit_rmse_api": float(fit_rmse),
        "visible_rmse_before_api": float(np.sqrt(np.nanmean(before**2))) if len(before) else float("nan"),
        "visible_rmse_after_api": float(np.sqrt(np.nanmean(after**2))) if len(after) else float("nan"),
        "canonical_center_api": center,
        "canonical_scale_api": scale,
        "selected_variant": selected_variant,
        "visible_rmse_affine_api": candidate_rmse["affine"],
        "visible_rmse_blended_api": candidate_rmse["blended"],
        "used_fallback": fallback,
    }
    return CanonicalGRResult(
        horizontal_raw=h_raw,
        horizontal_corrected=h_corrected,
        horizontal_norm=h_norm,
        horizontal_is_nan=~np.isfinite(h_raw),
        typewell_raw=tw_raw,
        typewell_calibrated=tw_calibrated,
        typewell_norm=tw_norm,
        typewell_is_nan=~np.isfinite(tw_raw),
        calibration_bins_tvt=bin_tvt,
        calibration_bins_gr=bin_gr,
        calibration_bins_count=bin_count,
        metadata=metadata,
    )


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_canonical_pair(
    horizontal_path: str | Path,
    typewell_path: str | Path,
    output_prefix: str | Path,
    config: CanonicalGRConfig | None = None,
) -> Tuple[Path, Path, Path]:
    horizontal = pd.read_csv(horizontal_path)
    typewell = pd.read_csv(typewell_path)
    result = canonicalize_gr_pair(horizontal, typewell, config)
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    horizontal_out = horizontal.copy()
    horizontal_out["GR_RAW"] = result.horizontal_raw
    horizontal_out["GR_CORRECTED"] = result.horizontal_corrected
    horizontal_out["GR_NORM"] = result.horizontal_norm
    horizontal_out["GR_IS_NAN"] = result.horizontal_is_nan.astype(np.int8)
    typewell_out = typewell.copy()
    typewell_out["GR_RAW"] = result.typewell_raw
    typewell_out["GR_CALIBRATED"] = result.typewell_calibrated
    typewell_out["GR_NORM"] = result.typewell_norm
    typewell_out["GR_IS_NAN"] = result.typewell_is_nan.astype(np.int8)

    h_path = prefix.with_name(prefix.name + "__horizontal_canonical.csv")
    t_path = prefix.with_name(prefix.name + "__typewell_canonical.csv")
    m_path = prefix.with_name(prefix.name + "__canonical_metadata.json")
    horizontal_out.to_csv(h_path, index=False)
    typewell_out.to_csv(t_path, index=False)
    m_path.write_text(
        json.dumps(
            {
                "config": asdict(config or CanonicalGRConfig()),
                "calibration": _json_safe(result.metadata),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return h_path, t_path, m_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizontal", required=True)
    parser.add_argument("--typewell", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--bin-size-ft", type=float, default=CanonicalGRConfig.tvt_bin_size_ft)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    paths = write_canonical_pair(
        args.horizontal,
        args.typewell,
        args.output_prefix,
        CanonicalGRConfig(tvt_bin_size_ft=args.bin_size_ft),
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
