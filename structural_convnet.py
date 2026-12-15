"""Модель пространственного заполнения поверхностей кровель формаций на основе ConvNet.

В отличие от поточечного IDW модель обучается со скрытием непрерывных
географических блоков структурных контрольных точек. Поэтому её обучающая задача
похожа на пространственный разрыв валидации, а не на значительно более простую
постановку leave-one-well-out.

ConvNet предсказывает для всех шести кровель формаций остаток относительно
локального для фолда квадратичного регионального тренда. Маркеры формаций из
внешнего валидационного фолда не используются ни как входы, ни как цели
искусственного маскирования.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from alignment_data import AlignmentConfig, _fixed_bin_indices, _prediction_start, discover_well_pairs
from alignment_unet import make_spatial_folds, resolve_device
from structural_model import FORMATION_TOPS, StructuralModel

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


@dataclass(frozen=True)
class RasterConfig:
    width: int = 256
    height: int = 192
    subsample_stride: int = 15
    margin_fraction: float = 0.02
    polynomial_ridge: float = 1e-3
    min_residual_scale_ft: float = 5.0
    min_block_pixels: int = 8
    max_block_pixels: int = 48
    min_blocks: int = 1
    max_blocks: int = 4


@dataclass(frozen=True)
class ConvSurfaceConfig:
    base_channels: int = 16
    levels: int = 4
    dropout: float = 0.10


@dataclass(frozen=True)
class SurfaceTrainConfig:
    epochs: int = 40
    steps_per_epoch: int = 80
    batch_size: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 10
    hidden_loss_weight: float = 1.0
    context_loss_weight: float = 0.10
    smoothness_weight: float = 0.002
    seed: int = 42
    num_workers: int = 0


@dataclass
class SurfaceRaster:
    bounds: Tuple[float, float, float, float]
    observed_values: np.ndarray  # [F,H,W], абсолютная глубина кровли
    observed_mask: np.ndarray  # [F,H,W]
    polynomial_prior: np.ndarray  # [F,H,W]
    residual_scale: np.ndarray  # [F]
    polynomial_coefficients: np.ndarray  # [F,6]

    @property
    def normalized_residual(self) -> np.ndarray:
        residual = (self.observed_values - self.polynomial_prior) / self.residual_scale[:, None, None]
        return np.where(self.observed_mask, residual, 0.0).astype(np.float32)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for structural ConvNet training")


def field_bounds(pairs: Dict[str, Tuple[Path, Path]], margin_fraction: float) -> Tuple[float, ...]:
    extrema = []
    for horizontal, _ in pairs.values():
        data = pd.read_csv(horizontal, usecols=["X", "Y"])
        extrema.append((data.X.min(), data.X.max(), data.Y.min(), data.Y.max()))
    values = np.asarray(extrema, dtype=float)
    xmin, xmax = values[:, 0].min(), values[:, 1].max()
    ymin, ymax = values[:, 2].min(), values[:, 3].max()
    xmargin = (xmax - xmin) * margin_fraction
    ymargin = (ymax - ymin) * margin_fraction
    return xmin - xmargin, xmax + xmargin, ymin - ymargin, ymax + ymargin


def _xy_to_pixel(
    x: np.ndarray, y: np.ndarray, bounds: Sequence[float], config: RasterConfig
) -> Tuple[np.ndarray, np.ndarray]:
    xmin, xmax, ymin, ymax = bounds
    col = np.rint((np.asarray(x) - xmin) / (xmax - xmin) * (config.width - 1)).astype(int)
    row = np.rint((np.asarray(y) - ymin) / (ymax - ymin) * (config.height - 1)).astype(int)
    return np.clip(row, 0, config.height - 1), np.clip(col, 0, config.width - 1)


def _coordinate_channels(config: RasterConfig) -> Tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[-1.0:1.0:complex(config.height), -1.0:1.0:complex(config.width)]
    return xx.astype(np.float32), yy.astype(np.float32)


def _polynomial_design(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(xx), xx, yy, xx**2, xx * yy, yy**2], axis=-1)


def build_surface_raster(
    pairs: Dict[str, Tuple[Path, Path]],
    well_ids: Iterable[str],
    bounds: Sequence[float],
    config: RasterConfig,
) -> SurfaceRaster:
    sums = np.zeros((len(FORMATION_TOPS), config.height, config.width), dtype=np.float64)
    counts = np.zeros_like(sums, dtype=np.int32)
    for well_id in well_ids:
        horizontal = pairs[str(well_id)][0]
        data = pd.read_csv(
            horizontal,
            usecols=lambda c: c in {"X", "Y"} | set(FORMATION_TOPS),
        ).iloc[:: config.subsample_stride]
        row, col = _xy_to_pixel(data.X.to_numpy(), data.Y.to_numpy(), bounds, config)
        for formation_index, formation in enumerate(FORMATION_TOPS):
            if formation not in data:
                continue
            values = data[formation].to_numpy(dtype=float)
            valid = np.isfinite(values)
            np.add.at(sums[formation_index], (row[valid], col[valid]), values[valid])
            np.add.at(counts[formation_index], (row[valid], col[valid]), 1)
    mask = counts > 0
    values = np.zeros_like(sums, dtype=np.float32)
    values[mask] = (sums[mask] / counts[mask]).astype(np.float32)

    xx, yy = _coordinate_channels(config)
    design = _polynomial_design(xx, yy)
    prior = np.zeros_like(values)
    coefficients = np.zeros((len(FORMATION_TOPS), design.shape[-1]), dtype=np.float64)
    scales = np.ones(len(FORMATION_TOPS), dtype=np.float32)
    ridge = config.polynomial_ridge * np.eye(design.shape[-1])
    ridge[0, 0] = 0.0
    for formation_index in range(len(FORMATION_TOPS)):
        observed = mask[formation_index]
        if observed.sum() < design.shape[-1]:
            raise ValueError(f"not enough controls for {FORMATION_TOPS[formation_index]}")
        matrix = design[observed]
        target = values[formation_index, observed]
        coefficients[formation_index] = np.linalg.solve(
            matrix.T @ matrix + ridge, matrix.T @ target
        )
        prior[formation_index] = design @ coefficients[formation_index]
        residual = target - prior[formation_index, observed]
        robust_scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        scales[formation_index] = max(float(robust_scale), config.min_residual_scale_ft)
    return SurfaceRaster(
        bounds=tuple(map(float, bounds)),
        observed_values=values,
        observed_mask=mask,
        polynomial_prior=prior.astype(np.float32),
        residual_scale=scales,
        polynomial_coefficients=coefficients,
    )


def make_network_input(
    raster: SurfaceRaster, context_mask: np.ndarray
) -> np.ndarray:
    residual = raster.normalized_residual * context_mask
    mask = context_mask.astype(np.float32)
    union = context_mask.any(axis=0)
    distance = distance_transform_edt(~union).astype(np.float32)
    distance /= max(raster.observed_mask.shape[-2:])
    height, width = union.shape
    yy, xx = np.mgrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
    return np.concatenate(
        [residual, mask, xx[None].astype(np.float32), yy[None].astype(np.float32), distance[None]],
        axis=0,
    ).astype(np.float32)


class BlockMaskDataset(Dataset):
    def __init__(self, raster: SurfaceRaster, config: RasterConfig, length: int, seed: int):
        self.raster = raster
        self.config = config
        self.length = length
        self.seed = seed
        self.epoch = 0
        self.observed_union = raster.observed_mask.any(axis=0)
        self.observed_positions = np.argwhere(self.observed_union)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed + self.epoch * self.length + index)
        geographic_mask = np.zeros_like(self.observed_union)
        block_count = int(rng.integers(self.config.min_blocks, self.config.max_blocks + 1))
        for _ in range(block_count):
            center = self.observed_positions[rng.integers(len(self.observed_positions))]
            block_h = int(rng.integers(self.config.min_block_pixels, self.config.max_block_pixels + 1))
            block_w = int(rng.integers(self.config.min_block_pixels, self.config.max_block_pixels + 1))
            r0, c0 = center - np.array([block_h // 2, block_w // 2])
            r0, c0 = max(0, r0), max(0, c0)
            geographic_mask[r0 : r0 + block_h, c0 : c0 + block_w] = True
        hidden = self.raster.observed_mask & geographic_mask[None]
        if hidden.sum() == 0:
            hidden = self.raster.observed_mask.copy()
        context = self.raster.observed_mask & ~geographic_mask[None]
        return {
            "input": torch.from_numpy(make_network_input(self.raster, context)),
            "target": torch.from_numpy(self.raster.normalized_residual),
            "hidden_mask": torch.from_numpy(hidden.astype(np.float32)),
            "context_mask": torch.from_numpy(context.astype(np.float32)),
        }


if nn is not None:
    class SurfaceBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout: float):
            super().__init__()
            groups = min(8, out_channels)
            while out_channels % groups:
                groups -= 1
            self.body = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.GroupNorm(groups, out_channels),
                nn.SiLU(),
                nn.Dropout2d(dropout),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.GroupNorm(groups, out_channels),
            )
            self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

        def forward(self, x):
            return F.silu(self.body(x) + self.skip(x))


    class StructuralInpaintingUNet(nn.Module):
        def __init__(self, config: ConvSurfaceConfig | None = None):
            super().__init__()
            self.config = config or ConvSurfaceConfig()
            widths = [self.config.base_channels * 2**i for i in range(self.config.levels)]
            encoders, incoming = [], len(FORMATION_TOPS) * 2 + 3
            for width in widths:
                encoders.append(SurfaceBlock(incoming, width, self.config.dropout))
                incoming = width
            self.encoders = nn.ModuleList(encoders)
            self.bottleneck = SurfaceBlock(widths[-1], widths[-1] * 2, self.config.dropout)
            current = widths[-1] * 2
            decoders = []
            for skip in reversed(widths):
                decoders.append(SurfaceBlock(current + skip, skip, self.config.dropout))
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
    class StructuralInpaintingUNet:
        def __init__(self, *args, **kwargs):
            _require_torch()


def surface_loss(prediction, batch: dict, config: SurfaceTrainConfig):
    error = F.smooth_l1_loss(prediction, batch["target"], reduction="none", beta=0.1)
    hidden_denominator = batch["hidden_mask"].sum().clamp_min(1.0)
    context_denominator = batch["context_mask"].sum().clamp_min(1.0)
    hidden = (error * batch["hidden_mask"]).sum() / hidden_denominator
    context = (error * batch["context_mask"]).sum() / context_denominator
    dx = prediction[..., :, 1:] - prediction[..., :, :-1]
    dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    smoothness = dx.abs().mean() + dy.abs().mean()
    total = (
        config.hidden_loss_weight * hidden
        + config.context_loss_weight * context
        + config.smoothness_weight * smoothness
    )
    return total, hidden, context, smoothness


def predict_surface(model, raster: SurfaceRaster, device: str) -> np.ndarray:
    network_input = torch.from_numpy(make_network_input(raster, raster.observed_mask))[None].to(device)
    model.eval()
    with torch.no_grad():
        normalized = model(network_input).float().cpu().numpy()[0]
    return raster.polynomial_prior + normalized * raster.residual_scale[:, None, None]


def bilinear_sample(
    surface: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    bounds: Sequence[float],
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    height, width = surface.shape[-2:]
    col = (np.asarray(x) - xmin) / (xmax - xmin) * (width - 1)
    row = (np.asarray(y) - ymin) / (ymax - ymin) * (height - 1)
    col = np.clip(col, 0, width - 1)
    row = np.clip(row, 0, height - 1)
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    c1, r1 = np.minimum(c0 + 1, width - 1), np.minimum(r0 + 1, height - 1)
    wc, wr = col - c0, row - r0
    return (
        surface[..., r0, c0] * (1 - wc) * (1 - wr)
        + surface[..., r0, c1] * wc * (1 - wr)
        + surface[..., r1, c0] * (1 - wc) * wr
        + surface[..., r1, c1] * wc * wr
    )


def evaluate_tvt_prior(
    surface: np.ndarray,
    pairs: Dict[str, Tuple[Path, Path]],
    well_ids: Iterable[str],
    bounds: Sequence[float],
    alignment_config: AlignmentConfig | None = None,
) -> Tuple[float, pd.DataFrame]:
    prepared = prepare_tvt_evaluation(pairs, well_ids, alignment_config)
    return evaluate_prepared_tvt_prior(surface, prepared, bounds)


def prepare_tvt_evaluation(
    pairs: Dict[str, Tuple[Path, Path]],
    well_ids: Iterable[str],
    alignment_config: AlignmentConfig | None = None,
) -> List[dict]:
    alignment_config = alignment_config or AlignmentConfig()
    prepared: List[dict] = []
    for well_id in well_ids:
        data = pd.read_csv(pairs[str(well_id)][0]).sort_values("MD").reset_index(drop=True)
        ps = _prediction_start(data)
        anchor = float(data.loc[ps, "TVT_input"])
        xyz_rows, truths, weights = [], [], []
        for bin_index, indices in enumerate(_fixed_bin_indices(len(data), ps, alignment_config)):
            if bin_index < alignment_config.visible_bins:
                continue
            valid = indices[indices >= 0]
            if not len(valid):
                continue
            truth = data.loc[valid, "TVT"].to_numpy(dtype=float)
            truth = truth[np.isfinite(truth)]
            if not len(truth):
                continue
            xyz = data.loc[valid, ["X", "Y", "Z"]].mean().to_numpy(float)
            xyz_rows.append(xyz)
            truths.append(float(np.median(truth)) - anchor)
            weights.append(len(valid))
        prepared.append(
            {
                "well_id": str(well_id),
                "ps_xyz": data.loc[ps, ["X", "Y", "Z"]].to_numpy(float),
                "xyz": np.asarray(xyz_rows, dtype=float),
                "truth": np.asarray(truths, dtype=float),
                "weight": np.asarray(weights, dtype=float),
            }
        )
    return prepared


def evaluate_prepared_tvt_prior(
    surface: np.ndarray,
    prepared: Sequence[dict],
    bounds: Sequence[float],
) -> Tuple[float, pd.DataFrame]:
    total_squared, total_rows, reports = 0.0, 0.0, []
    for well in prepared:
        ps_xyz = well["ps_xyz"]
        xyz = well["xyz"]
        if not len(xyz):
            continue
        ps_top = bilinear_sample(surface, ps_xyz[None, 0], ps_xyz[None, 1], bounds)[:, 0]
        top = bilinear_sample(surface, xyz[:, 0], xyz[:, 1], bounds)
        relative = np.median(
            (top - ps_top[:, None]) - (xyz[:, 2] - ps_xyz[2])[None, :], axis=0
        )
        errors = relative - well["truth"]
        squared = float(np.sum(errors**2 * well["weight"]))
        rows = float(np.sum(well["weight"]))
        total_squared += squared
        total_rows += rows
        reports.append(
            {"well_id": well["well_id"], "rmse_binned_ft": math.sqrt(squared / max(rows, 1)), "n_rows": int(rows)}
        )
    return math.sqrt(total_squared / max(total_rows, 1)), pd.DataFrame(reports)


def idw_surface_on_raster(
    model: StructuralModel,
    bounds: Sequence[float],
    config: RasterConfig,
    fallback_surface: np.ndarray | None = None,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    y, x = np.mgrid[
        ymin:ymax:complex(config.height), xmin:xmax:complex(config.width)
    ]
    predictions = model.predict_all(x.ravel(), y.ravel())
    surface = np.full(
        (len(FORMATION_TOPS), config.height, config.width), np.nan, dtype=np.float32
    )
    for index, formation in enumerate(FORMATION_TOPS):
        if formation in predictions:
            surface[index] = predictions[formation].reshape(config.height, config.width)
    if fallback_surface is not None:
        surface = np.where(np.isfinite(surface), surface, fallback_surface)
    return surface


def save_visualization(
    path: str | Path,
    raster: SurfaceRaster,
    surface: np.ndarray,
    pairs: Dict[str, Tuple[Path, Path]],
    validation_ids: Iterable[str],
    formation: str = "ASTNL",
    idw_surface: np.ndarray | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = FORMATION_TOPS.index(formation)
    observed = np.where(raster.observed_mask[index], raster.observed_values[index], np.nan)
    residual = surface[index] - raster.polynomial_prior[index]
    distance = distance_transform_edt(~raster.observed_mask.any(axis=0))
    extent = [raster.bounds[0], raster.bounds[1], raster.bounds[2], raster.bounds[3]]
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    comparison = (
        idw_surface[index]
        if idw_surface is not None
        else raster.polynomial_prior[index]
    )
    comparison_title = "Fold-local IDW (+ trend fallback)" if idw_surface is not None else "Quadratic regional trend"
    panels = [
        (observed, "Train controls", "viridis"),
        (comparison, comparison_title, "viridis"),
        (surface[index], "ConvNN predicted surface", "viridis"),
        (surface[index] - comparison, "ConvNN minus comparison", "coolwarm"),
        (distance, "Distance to train control, pixels", "magma"),
    ]
    for axis, (image, title, cmap) in zip(axes.flat, panels):
        artist = axis.imshow(image, origin="lower", extent=extent, cmap=cmap, aspect="auto")
        axis.set_title(title)
        fig.colorbar(artist, ax=axis, shrink=0.8)
    axis = axes.flat[-1]
    artist = axis.imshow(surface[index], origin="lower", extent=extent, cmap="viridis", aspect="auto")
    for well_id in validation_ids:
        data = pd.read_csv(pairs[str(well_id)][0], usecols=["X", "Y"])
        axis.plot(data.X, data.Y, color="white", alpha=0.35, linewidth=0.5)
    axis.set_title("OOF validation trajectories over prediction")
    fig.colorbar(artist, ax=axis, shrink=0.8)
    fig.suptitle(f"Structural ConvNN — {formation}", fontsize=16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _to_device(batch: dict, device: str) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def train_fold(
    fold: int,
    pairs: Dict[str, Tuple[Path, Path]],
    folds: pd.DataFrame,
    bounds: Sequence[float],
    output_dir: str | Path,
    raster_config: RasterConfig,
    model_config: ConvSurfaceConfig,
    train_config: SurfaceTrainConfig,
    device: str,
    idw_model: StructuralModel | None = None,
) -> pd.DataFrame:
    _require_torch()
    random.seed(train_config.seed + fold)
    np.random.seed(train_config.seed + fold)
    torch.manual_seed(train_config.seed + fold)
    train_ids = folds.loc[folds.fold != fold, "well_id"].astype(str).tolist()
    validation_ids = folds.loc[folds.fold == fold, "well_id"].astype(str).tolist()
    raster = build_surface_raster(pairs, train_ids, bounds, raster_config)
    prepared_validation = prepare_tvt_evaluation(pairs, validation_ids)
    polynomial_rmse, _ = evaluate_prepared_tvt_prior(
        raster.polynomial_prior, prepared_validation, bounds
    )
    idw_surface = None
    idw_rmse = None
    if idw_model is not None:
        fold_idw = idw_model.excluding_wells(validation_ids)
        idw_surface = idw_surface_on_raster(
            fold_idw, bounds, raster_config, fallback_surface=raster.polynomial_prior
        )
        idw_rmse, _ = evaluate_prepared_tvt_prior(idw_surface, prepared_validation, bounds)
    print(
        f"фолд={fold} базовые_модели polynomial={polynomial_rmse:.4f} фута"
        + (f" idw={idw_rmse:.4f} фута" if idw_rmse is not None else ""),
        flush=True,
    )
    (fold_dir := Path(output_dir) / f"fold_{fold}").mkdir(parents=True, exist_ok=True)
    (fold_dir / "structural_baselines.json").write_text(
        json.dumps({"polynomial_rmse_binned_ft": polynomial_rmse, "idw_rmse_binned_ft": idw_rmse}, indent=2) + "\n",
        encoding="utf-8",
    )
    dataset = BlockMaskDataset(
        raster,
        raster_config,
        length=train_config.steps_per_epoch * train_config.batch_size,
        seed=train_config.seed + fold * 100_000,
    )
    loader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
    )
    model = StructuralInpaintingUNet(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_config.epochs)
    best_rmse, best_report, stale = float("inf"), pd.DataFrame(), 0
    for epoch in range(1, train_config.epochs + 1):
        dataset.set_epoch(epoch)
        model.train()
        losses = []
        for batch in loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["input"])
            loss, hidden, context, smoothness = surface_loss(prediction, batch, train_config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        surface = predict_surface(model, raster, device)
        validation_rmse, report = evaluate_prepared_tvt_prior(
            surface, prepared_validation, bounds
        )
        print(
            f"фолд={fold} эпоха={epoch:03d} ошибка_обучения={np.mean(losses):.5f} "
            f"структурный_tvt_rmse={validation_rmse:.4f} фута",
            flush=True,
        )
        if validation_rmse < best_rmse:
            best_rmse, best_report, stale = validation_rmse, report, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "raster_config": asdict(raster_config),
                    "model_config": asdict(model_config),
                    "train_config": asdict(train_config),
                    "bounds": list(map(float, bounds)),
                    "formations": FORMATION_TOPS,
                    "polynomial_coefficients": raster.polynomial_coefficients,
                    "residual_scale": raster.residual_scale,
                    "epoch": epoch,
                    "validation_tvt_rmse_binned_ft": validation_rmse,
                },
                fold_dir / "best.pt",
            )
            save_visualization(
                fold_dir / "structural_surface.png",
                raster,
                surface,
                pairs,
                validation_ids,
                idw_surface=idw_surface,
            )
            best_report.to_csv(fold_dir / "validation_report.csv", index=False)
            np.savez_compressed(
                fold_dir / "best_surface.npz",
                surface=surface.astype(np.float32),
                observed_mask=raster.observed_mask.astype(np.uint8),
                polynomial_prior=raster.polynomial_prior.astype(np.float32),
                bounds=np.asarray(bounds, dtype=float),
                formations=np.asarray(FORMATION_TOPS),
            )
        else:
            stale += 1
            if stale >= train_config.patience:
                break
    best_report["fold"] = fold
    return best_report


def train(args: argparse.Namespace) -> None:
    pairs = discover_well_pairs(args.data_dir)
    if args.well_limit:
        ids = sorted(pairs)[: args.well_limit]
        pairs = {well_id: pairs[well_id] for well_id in ids}
    raster_config = RasterConfig(
        width=args.width,
        height=args.height,
        subsample_stride=args.subsample_stride,
        min_block_pixels=args.min_block_pixels,
        max_block_pixels=args.max_block_pixels,
    )
    model_config = ConvSurfaceConfig(base_channels=args.base_channels, dropout=args.dropout)
    train_config = SurfaceTrainConfig(
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    device = resolve_device(args.device)
    folds = make_spatial_folds(pairs, args.n_folds, args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output_dir / "spatial_folds.csv", index=False)
    bounds = field_bounds(pairs, raster_config.margin_fraction)
    idw_model = StructuralModel.load(args.idw_model) if args.idw_model else None
    if idw_model is not None and not idw_model.supports_well_exclusion:
        raise RuntimeError("--idw-model must contain source-well provenance")
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "raster_config": asdict(raster_config),
                "model_config": asdict(model_config),
                "train_config": asdict(train_config),
                "bounds": bounds,
                "device": device,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    selected_folds = [int(x) for x in args.folds.split(",")] if args.folds else sorted(folds.fold.unique())
    reports = [
        train_fold(
            fold, pairs, folds, bounds, output_dir, raster_config, model_config, train_config, device, idw_model
        )
        for fold in selected_folds
    ]
    combined = pd.concat(reports, ignore_index=True)
    combined.to_csv(output_dir / "oof_report.csv", index=False)
    pooled = math.sqrt(np.average(combined.rmse_binned_ft**2, weights=combined.n_rows))
    print(f"Биновый OOF RMSE структурного prior по обученным фолдам: {pooled:.4f} фута")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", nargs="?")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--idw-model", help="Optional provenance-aware IDW baseline for comparison")
    parser.add_argument("--folds", help="Comma-separated fold subset, e.g. 0")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--well-limit", type=int)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--subsample-stride", type=int, default=15)
    parser.add_argument("--min-block-pixels", type=int, default=8)
    parser.add_argument("--max-block-pixels", type=int, default=48)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    train(_parser().parse_args())
