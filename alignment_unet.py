"""Обучение и запуск двумерной U-Net для TVT-выравнивания горизонтальной и опорной скважин.

Модель предсказывает карту вероятностей с осями

    бин горизонтальной позиции × кандидат относительного TVT опорной скважины.

Поэтому она оптимизирует абсолютную траекторию выравнивания, а не интегрирует
независимые однофутовые прогнозы dTVT. Траектория может возрастать, убывать или
оставаться постоянной. Входной GR канонизируется модулем
:mod:`gr_canonicalization` только по видимому префиксу ``TVT_input``.

Типичный порядок работы::

    python alignment_unet.py cache --data-dir train --cache-dir alignment_cache
    python alignment_unet.py train --data-dir train --cache-dir alignment_cache \
        --output-dir alignment_runs/unet_v1 --device cuda
    python alignment_unet.py predict --horizontal test/W__horizontal_well.csv \
        --typewell test/W__typewell.csv --checkpoints alignment_runs/unet_v1/fold_*/best.pt \
        --output prediction.csv --device cuda

Остаточная U-Net остаётся обратно совместимой базовой моделью. Более мощную
U-Net с ConvNeXt-Tiny, предобученной на ImageNet, можно выбрать параметром
``--architecture convnext_tiny``, сохранив те же данные, функцию потерь,
фолды, декодер и протокол оценки.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from alignment_data import (
    ALIGNMENT_CHANNELS,
    AlignmentConfig,
    AlignmentExample,
    alignment_manifest,
    build_alignment_example_from_paths,
    decode_probability_map,
    discover_well_pairs,
    interpolate_bins_to_rows,
    load_alignment_example,
    save_alignment_example,
)
from gr_canonicalization import CanonicalGRConfig
from alignment_structural import (
    ALL_ALIGNMENT_CHANNELS,
    STRUCTURAL_ALIGNMENT_CHANNELS,
    augment_with_structural_prior,
    build_structural_fold_cache,
)
from alignment_local_structural import (
    ALL_LOCAL_ALIGNMENT_CHANNELS,
    LOCAL_STRUCTURAL_ALIGNMENT_CHANNELS,
    augment_with_local_structural_prediction,
    build_local_structural_fold_cache,
    load_local_prediction,
)
from alignment_winner_features import (
    FEATURE_FAMILY_CHANNELS,
    WinnerFeatureConfig,
    XYNeighborPriorModel,
    augment_example_for_family,
    build_winner_feature_fold_cache,
    channels_for_family,
    family_from_channels,
)
from alignment_convnext_unet import (
    AlignmentConvNeXtUNet,
    CONVNEXT_TINY_DEPTHS,
    CONVNEXT_TINY_DIMS,
)
from alignment_augmentation import (
    AlignmentAugmentationConfig,
    augment_alignment_example,
)
from structural_model import StructuralModel

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # Кэш данных и средства проверки должны работать без torch.
    torch = None
    nn = None
    F = None
    DataLoader = None
    Dataset = object


@dataclass(frozen=True)
class UNetConfig:
    architecture: str = "residual"
    in_channels: int = len(ALIGNMENT_CHANNELS)
    base_channels: int = 16
    levels: int = 4
    dropout: float = 0.05
    norm: str = "batch"
    convnext_depths: Tuple[int, int, int, int] = CONVNEXT_TINY_DEPTHS
    convnext_dims: Tuple[int, int, int, int] = CONVNEXT_TINY_DIMS
    convnext_stochastic_depth: float = 0.1
    pretrained: bool = False
    pretrained_weights: str | None = None


@dataclass(frozen=True)
class LossConfig:
    huber_weight: float = 0.25
    huber_delta_ft: float = 5.0
    gr_penalty_weight: float = 0.02


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 2
    learning_rate: float = 3e-4
    encoder_learning_rate_multiplier: float = 1.0
    weight_decay: float = 1e-4
    num_workers: int = 0
    patience: int = 6
    grad_clip: float = 1.0
    seed: int = 42
    n_folds: int = 5
    ema_decay: float = 0.999


class ModelEMA:
    """Поддерживать экспоненциально сглаженную копию обучаемой модели."""

    def __init__(self, model, decay: float = 0.999):
        _require_torch()
        if not 0.0 < float(decay) < 1.0:
            raise ValueError("коэффициент EMA должен находиться между 0 и 1")
        self.decay = float(decay)
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)

    def update(self, model) -> None:
        """Обновить параметры EMA и синхронизировать служебные буферы модели."""

        self.updates += 1
        with torch.no_grad():
            for averaged, current in zip(self.module.parameters(), model.parameters()):
                averaged.mul_(self.decay).add_(current.detach(), alpha=1.0 - self.decay)
            # Счётчики и running statistics не являются обучаемыми весами. Их
            # копирование сохраняет корректность BatchNorm и целочисленных буферов.
            for averaged, current in zip(self.module.buffers(), model.buffers()):
                averaged.copy_(current.detach())


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "Для обучения и инференса U-Net требуется PyTorch. Установите обновлённый "
            "requirements.txt в окружение проекта. Кэширование данных может работать без него."
        )


if nn is not None:

    def _normalization(kind: str, channels: int) -> nn.Module:
        if kind == "batch":
            return nn.BatchNorm2d(channels)
        if kind == "group":
            groups = min(8, channels)
            while channels % groups:
                groups -= 1
            return nn.GroupNorm(groups, channels)
        raise ValueError(f"unknown normalization: {kind}")


    class ResidualBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dropout: float, norm: str):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
            self.norm1 = _normalization(norm, out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
            self.norm2 = _normalization(norm, out_channels)
            self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
            self.skip = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv2d(in_channels, out_channels, 1, bias=False)
            )

        def forward(self, x):
            identity = self.skip(x)
            x = F.silu(self.norm1(self.conv1(x)))
            x = self.dropout(x)
            x = self.norm2(self.conv2(x))
            return F.silu(x + identity)


    class AlignmentUNet(nn.Module):
        """Остаточная U-Net с усредняющим пулингом и повышением разрешения интерполяцией."""

        def __init__(self, config: UNetConfig | None = None):
            super().__init__()
            self.config = config or UNetConfig()
            channels = [self.config.base_channels * (2**i) for i in range(self.config.levels)]
            encoders = []
            in_channels = self.config.in_channels
            for out_channels in channels:
                encoders.append(
                    ResidualBlock(in_channels, out_channels, self.config.dropout, self.config.norm)
                )
                in_channels = out_channels
            self.encoders = nn.ModuleList(encoders)
            self.pool = nn.AvgPool2d(2, stride=2, ceil_mode=True)
            self.bottleneck = ResidualBlock(
                channels[-1], channels[-1] * 2, self.config.dropout, self.config.norm
            )
            decoder_blocks = []
            current = channels[-1] * 2
            for skip_channels in reversed(channels):
                decoder_blocks.append(
                    ResidualBlock(
                        current + skip_channels,
                        skip_channels,
                        self.config.dropout,
                        self.config.norm,
                    )
                )
                current = skip_channels
            self.decoders = nn.ModuleList(decoder_blocks)
            self.head = nn.Conv2d(channels[0], 1, 1)

        def forward(self, x):
            skips = []
            for encoder in self.encoders:
                x = encoder(x)
                skips.append(x)
                x = self.pool(x)
            x = self.bottleneck(x)
            for decoder, skip in zip(self.decoders, reversed(skips)):
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                x = decoder(torch.cat([x, skip], dim=1))
            return self.head(x).squeeze(1)

else:

    class AlignmentUNet:  # pragma: no cover — используется только для понятной ошибки
        def __init__(self, *args, **kwargs):
            _require_torch()


def build_alignment_model(
    config: UNetConfig,
    *,
    load_pretrained: bool | None = None,
):
    """Построить прежнюю остаточную модель либо ConvNeXt-U-Net.

    При восстановлении контрольной точки выравнивания используется
    ``load_pretrained=False``: состояние уже содержит полный энкодер и не должно
    запускать сетевую загрузку во время инференса.
    """

    _require_torch()
    if config.architecture == "residual":
        return AlignmentUNet(config)
    if config.architecture == "convnext_tiny":
        should_load = config.pretrained if load_pretrained is None else load_pretrained
        return AlignmentConvNeXtUNet(
            in_channels=config.in_channels,
            depths=config.convnext_depths,
            dims=config.convnext_dims,
            stochastic_depth_probability=config.convnext_stochastic_depth,
            pretrained=should_load,
            pretrained_weights=config.pretrained_weights,
        )
    raise ValueError(f"unknown alignment architecture: {config.architecture}")


class CachedAlignmentDataset(Dataset):
    def __init__(
        self,
        cache_paths: Sequence[str | Path],
        augmentation_config: AlignmentAugmentationConfig | None = None,
        seed: int = 42,
    ):
        self.cache_paths = [Path(path) for path in cache_paths]
        self.augmentation_config = augmentation_config or AlignmentAugmentationConfig()
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.cache_paths)

    def __getitem__(self, index: int):
        _require_torch()
        example = load_alignment_example(self.cache_paths[index])
        augmented = augment_alignment_example(
            example,
            self.augmentation_config,
            np.random.default_rng(self.seed + 1_000_003 * self.epoch + index),
        )
        return {
            "image": torch.from_numpy(augmented["image"]),
            "target": torch.from_numpy(augmented["target"]),
            "loss_weight": torch.from_numpy(augmented["loss_weight"]),
            "row_count": torch.from_numpy(augmented["row_count"]),
            "true_tvt_relative": torch.from_numpy(augmented["true_tvt_relative"]),
            "bin_is_target": torch.from_numpy(augmented["bin_is_target"]),
            "relative_tvt_grid": torch.from_numpy(example.relative_tvt_grid),
            "ps_bin": torch.tensor(example.ps_bin, dtype=torch.long),
            "well_id": example.well_id,
        }


def alignment_loss(
    logits,
    target_distribution,
    loss_weight,
    relative_tvt_grid,
    gr_gap,
    config: LossConfig | None = None,
):
    """Мягкая CE + Huber для ожидаемой траектории + малый штраф совместимости GR."""

    _require_torch()
    config = config or LossConfig()
    probability = torch.softmax(logits, dim=-1)
    log_probability = torch.log_softmax(logits, dim=-1)
    denominator = loss_weight.sum().clamp_min(1.0)
    cross_entropy = (
        -(target_distribution * log_probability).sum(dim=-1) * loss_weight
    ).sum() / denominator

    grid = relative_tvt_grid
    if grid.ndim == 2:
        grid = grid[:, None, :]
    expected = (probability * grid).sum(dim=-1)
    true_expected = (target_distribution * grid).sum(dim=-1)
    huber = F.huber_loss(
        expected,
        true_expected,
        reduction="none",
        delta=config.huber_delta_ft,
    )
    huber = (huber * loss_weight).sum() / denominator
    gr_penalty = ((probability * gr_gap).sum(dim=-1) * loss_weight).sum() / denominator
    total = cross_entropy + config.huber_weight * huber + config.gr_penalty_weight * gr_penalty
    return total, {
        "loss": float(total.detach().cpu()),
        "cross_entropy": float(cross_entropy.detach().cpu()),
        "huber": float(huber.detach().cpu()),
        "gr_penalty": float(gr_penalty.detach().cpu()),
    }


def _seed_everything(seed: int) -> None:
    # Метки фолдов pandas/numpy являются скалярами np.integer. Python 3.11+
    # отклоняет их в random.seed, хотя NumPy и PyTorch их принимают.
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> str:
    _require_torch()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return requested


def build_cache(
    data_dir: str | Path,
    cache_dir: str | Path,
    alignment_config: AlignmentConfig | None = None,
    canonical_config: CanonicalGRConfig | None = None,
    well_ids: Iterable[str] | None = None,
    force: bool = False,
) -> List[Path]:
    alignment_config = alignment_config or AlignmentConfig()
    canonical_config = canonical_config or CanonicalGRConfig()
    pairs = discover_well_pairs(data_dir)
    selected = list(well_ids) if well_ids is not None else sorted(pairs)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = alignment_manifest(alignment_config, canonical_config)
    # В JSON нет типа tuple: кортежи dataclass (например, сигмы сглаживания
    # кандидатов) сохраняются массивами и загружаются как списки. Сравниваем
    # нормализованное для JSON представление, иначе после первой записи каждый
    # корректный кэш ошибочно объявляется несовместимым.
    normalized_manifest = json.loads(json.dumps(manifest, sort_keys=True))
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists() and not force:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != normalized_manifest:
            raise ValueError(
                f"cache config mismatch in {manifest_path}; rerun cache with --force "
                "or choose a new cache directory"
            )
    manifest_path.write_text(
        json.dumps(normalized_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    paths: List[Path] = []
    calibration_rows: List[dict] = []
    for number, well_id in enumerate(selected, start=1):
        if well_id not in pairs:
            raise KeyError(f"well {well_id} not found under {data_dir}")
        output = cache_dir / f"{well_id}.npz"
        if force or not output.exists():
            horizontal, typewell = pairs[well_id]
            example = build_alignment_example_from_paths(
                horizontal, typewell, alignment_config, canonical_config
            )
            save_alignment_example(example, output)
        else:
            example = load_alignment_example(output)
        paths.append(output)
        calibration_rows.append({"well_id": well_id, **example.calibration_metadata})
        if number == 1 or number % 25 == 0 or number == len(selected):
            print(f"Кэшировано {number}/{len(selected)}: {well_id}", flush=True)
    pd.DataFrame(calibration_rows).to_csv(
        cache_dir / "canonicalization_report.csv", index=False
    )
    return paths


def _well_centroids(pairs: Dict[str, Tuple[Path, Path]]) -> pd.DataFrame:
    rows = []
    for well_id, (horizontal, _) in pairs.items():
        data = pd.read_csv(horizontal, usecols=["X", "Y"])
        rows.append({"well_id": well_id, "X": data["X"].mean(), "Y": data["Y"].mean()})
    return pd.DataFrame(rows).sort_values("well_id").reset_index(drop=True)


def _numpy_kmeans(points: np.ndarray, clusters: int, seed: int, iterations: int = 100) -> np.ndarray:
    """Небольшой k-means без зависимостей для построения географических фолдов."""

    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    scale = points.std(axis=0)
    normalized = (points - center) / np.where(scale > 0, scale, 1.0)
    rng = np.random.default_rng(seed)
    centers = [normalized[rng.integers(len(normalized))]]
    while len(centers) < clusters:
        distance = np.min(
            np.stack([np.sum((normalized - c) ** 2, axis=1) for c in centers]), axis=0
        )
        if distance.sum() <= 0:
            centers.append(normalized[len(centers) % len(normalized)])
        else:
            centers.append(normalized[rng.choice(len(normalized), p=distance / distance.sum())])
    centers = np.asarray(centers)
    labels = np.zeros(len(points), dtype=int)
    for _ in range(iterations):
        distance = np.stack([np.sum((normalized - c) ** 2, axis=1) for c in centers], axis=1)
        new_labels = distance.argmin(axis=1)
        if np.array_equal(labels, new_labels):
            labels = new_labels
            break
        labels = new_labels
        for cluster in range(clusters):
            members = normalized[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
            else:
                centers[cluster] = normalized[np.argmax(distance.min(axis=1))]
    return labels


def make_spatial_folds(
    pairs: Dict[str, Tuple[Path, Path]], n_folds: int, seed: int
) -> pd.DataFrame:
    centroids = _well_centroids(pairs)
    n_folds = max(2, min(n_folds, len(centroids)))
    centroids["fold"] = _numpy_kmeans(
        centroids[["X", "Y"]].to_numpy(), n_folds, seed
    )
    return centroids


def _batch_to_device(batch: dict, device: str) -> dict:
    return {
        key: value.to(device, non_blocking=True) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _autocast_context(device: str):
    enabled = device.startswith("cuda")
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _evaluate(model, loader, device: str, loss_config: LossConfig) -> Tuple[float, List[dict]]:
    model.eval()
    total_squared = 0.0
    total_rows = 0.0
    report: List[dict] = []
    with torch.no_grad():
        for batch in loader:
            batch = _batch_to_device(batch, device)
            with _autocast_context(device):
                logits = model(batch["image"])
            probability = torch.softmax(logits.float(), dim=-1)
            grid = batch["relative_tvt_grid"][:, None, :]
            expected = (probability * grid).sum(dim=-1)
            for index, well_id in enumerate(batch["well_id"]):
                # Рабочее декодирование точно привязано к Prediction Start;
                # при выборе контрольной точки нужно оценивать ту же траекторию.
                expected_i = expected[index] - expected[index, batch["ps_bin"][index]]
                mask = batch["bin_is_target"][index].bool() & torch.isfinite(
                    batch["true_tvt_relative"][index]
                )
                weight = batch["row_count"][index] * mask.float()
                # NaN × 0 всё ещё даёт NaN, поэтому неактивную разметку нужно
                # удалять явно, а не полагаться на умножение на маску.
                error = torch.where(
                    mask,
                    expected_i - torch.nan_to_num(batch["true_tvt_relative"][index]),
                    torch.zeros_like(expected_i),
                )
                squared = (error**2 * weight).sum()
                count = weight.sum()
                total_squared += float(squared.cpu())
                total_rows += float(count.cpu())
                well_rmse = math.sqrt(float(squared.cpu()) / max(float(count.cpu()), 1.0))
                report.append({"well_id": well_id, "rmse_binned_ft": well_rmse, "n_rows": int(count.cpu())})
    return math.sqrt(total_squared / max(total_rows, 1.0)), report


def _save_checkpoint(
    path: Path,
    model,
    unet_config: UNetConfig,
    alignment_config: AlignmentConfig,
    canonical_config: CanonicalGRConfig,
    loss_config: LossConfig,
    augmentation_config: AlignmentAugmentationConfig,
    epoch: int,
    validation_rmse: float,
    channels: Sequence[str] = ALIGNMENT_CHANNELS,
    winner_feature_config: WinnerFeatureConfig | None = None,
    ema_decay: float | None = None,
    ema_updates: int = 0,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_architecture": unet_config.architecture,
            "unet_config": asdict(unet_config),
            "alignment_config": asdict(alignment_config),
            "canonical_config": asdict(canonical_config),
            "loss_config": asdict(loss_config),
            "augmentation_config": asdict(augmentation_config),
            "channels": list(channels),
            "winner_feature_config": (
                asdict(winner_feature_config) if winner_feature_config is not None else None
            ),
            "epoch": epoch,
            "validation_rmse_binned_ft": validation_rmse,
            "weight_source": "ema" if ema_decay is not None else "raw",
            "ema": {
                "enabled": ema_decay is not None,
                "decay": ema_decay,
                "updates": int(ema_updates),
            },
        },
        path,
    )


def train_fold(
    fold: int,
    fold_table: pd.DataFrame,
    cache_dir: str | Path,
    output_dir: str | Path,
    alignment_config: AlignmentConfig,
    canonical_config: CanonicalGRConfig,
    unet_config: UNetConfig,
    loss_config: LossConfig,
    train_config: TrainConfig,
    augmentation_config: AlignmentAugmentationConfig,
    device: str,
    channels: Sequence[str] = ALIGNMENT_CHANNELS,
    init_checkpoint: str | Path | None = None,
    winner_feature_config: WinnerFeatureConfig | None = None,
) -> pd.DataFrame:
    _require_torch()
    _seed_everything(train_config.seed + fold)
    cache_dir = Path(cache_dir)
    train_ids = fold_table.loc[fold_table["fold"] != fold, "well_id"].tolist()
    val_ids = fold_table.loc[fold_table["fold"] == fold, "well_id"].tolist()
    train_paths = [cache_dir / f"{well_id}.npz" for well_id in train_ids]
    val_paths = [cache_dir / f"{well_id}.npz" for well_id in val_ids]
    if not all(path.exists() for path in train_paths + val_paths):
        raise FileNotFoundError("alignment cache is incomplete; run the cache command first")

    train_dataset = CachedAlignmentDataset(
        train_paths,
        augmentation_config=augmentation_config,
        seed=train_config.seed + fold,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        CachedAlignmentDataset(val_paths),
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    model = build_alignment_model(
        unet_config,
        load_pretrained=unet_config.pretrained and init_checkpoint is None,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"фолд={fold} архитектура={unet_config.architecture} "
        f"параметров={parameter_count:,}",
        flush=True,
    )
    if init_checkpoint is not None:
        checkpoint_path = Path(str(init_checkpoint).format(fold=fold))
        source = torch.load(checkpoint_path, map_location=device, weights_only=False)
        source_architecture = source.get(
            "model_architecture",
            source.get("unet_config", {}).get("architecture", "residual"),
        )
        if source_architecture != unet_config.architecture:
            raise ValueError(
                "init checkpoint architecture mismatch: "
                f"{source_architecture} -> {unet_config.architecture}"
            )
        source_channels = source.get("channels", list(ALIGNMENT_CHANNELS))
        if list(channels[: len(source_channels)]) != list(source_channels):
            raise ValueError(
                f"init checkpoint channels must be a prefix of target channels: {checkpoint_path}"
            )
        target_state = model.state_dict()
        for name, value in source["model_state"].items():
            if name not in target_state:
                continue
            if target_state[name].shape == value.shape:
                target_state[name] = value
            elif (
                name
                in {
                    "encoders.0.conv1.weight",
                    "encoders.0.skip.weight",
                    "encoder.features.0.0.weight",
                    "input_skip.0.weight",
                }
                and target_state[name].shape[0] == value.shape[0]
                and target_state[name].shape[2:] == value.shape[2:]
                and target_state[name].shape[1] >= value.shape[1]
            ):
                expanded = torch.zeros_like(target_state[name])
                expanded[:, : value.shape[1]] = value
                target_state[name] = expanded
            else:
                raise ValueError(
                    f"cannot transfer {name}: {tuple(value.shape)} -> {tuple(target_state[name].shape)}"
                )
        model.load_state_dict(target_state)
        print(f"фолд={fold} инициализирован из {checkpoint_path}", flush=True)
    if hasattr(model, "encoder"):
        encoder_parameters = list(model.encoder.parameters())
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        decoder_parameters = [
            parameter for parameter in model.parameters() if id(parameter) not in encoder_ids
        ]
        optimizer_parameters = [
            {
                "params": encoder_parameters,
                "lr": train_config.learning_rate
                * train_config.encoder_learning_rate_multiplier,
            },
            {"params": decoder_parameters, "lr": train_config.learning_rate},
        ]
    else:
        optimizer_parameters = model.parameters()
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(train_config.epochs, 1)
    )
    ema = ModelEMA(model, train_config.ema_decay) if train_config.ema_decay > 0.0 else None
    if ema is not None:
        print(
            f"фолд={fold} EMA включена, коэффициент={train_config.ema_decay:.6f}",
            flush=True,
        )
    fold_dir = Path(output_dir) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")
    best_report: List[dict] = []
    epochs_without_improvement = 0
    if init_checkpoint is not None:
        validation_model = ema.module if ema is not None else model
        best_rmse, best_report = _evaluate(
            validation_model, val_loader, device, loss_config
        )
        _save_checkpoint(
            fold_dir / "best.pt",
            validation_model,
            unet_config,
            alignment_config,
            canonical_config,
            loss_config,
            augmentation_config,
            0,
            best_rmse,
            channels,
            winner_feature_config,
            ema.decay if ema is not None else None,
            ema.updates if ema is not None else 0,
        )
        print(f"фолд={fold} эпоха=000 валидационный_биновый_rmse={best_rmse:.4f} фута", flush=True)
    for epoch in range(1, train_config.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        running = []
        for batch in train_loader:
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device):
                logits = model(batch["image"])
                loss, parts = alignment_loss(
                    logits,
                    batch["target"],
                    batch["loss_weight"],
                    batch["relative_tvt_grid"],
                    batch["image"][:, list(channels).index("abs_gr_gap")],
                    loss_config,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            running.append(parts["loss"])
        scheduler.step()
        validation_model = ema.module if ema is not None else model
        val_rmse, val_report = _evaluate(
            validation_model, val_loader, device, loss_config
        )
        print(
            f"фолд={fold} эпоха={epoch:03d} ошибка_обучения={np.mean(running):.5f} "
            f"валидационный_биновый_rmse={val_rmse:.4f} фута",
            flush=True,
        )
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_report = val_report
            epochs_without_improvement = 0
            _save_checkpoint(
                fold_dir / "best.pt",
                validation_model,
                unet_config,
                alignment_config,
                canonical_config,
                loss_config,
                augmentation_config,
                epoch,
                val_rmse,
                channels,
                winner_feature_config,
                ema.decay if ema is not None else None,
                ema.updates if ema is not None else 0,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= train_config.patience:
                break
    report = pd.DataFrame(best_report)
    report["fold"] = fold
    report.to_csv(fold_dir / "validation_report.csv", index=False)
    return report


def train_cross_validation(args: argparse.Namespace) -> None:
    _require_torch()
    alignment_config = AlignmentConfig()
    canonical_config = CanonicalGRConfig()
    feature_family = args.feature_family
    channels: Sequence[str] = channels_for_family(feature_family)
    if sum(
        bool(value)
        for value in (
            args.structural_model,
            args.local_structural_predictions,
            feature_family != "default",
        )
    ) > 1:
        raise ValueError(
            "structural, local-structural and winner feature families are separate ablations"
        )
    if args.structural_model:
        channels = ALL_ALIGNMENT_CHANNELS
    elif args.local_structural_predictions:
        channels = ALL_LOCAL_ALIGNMENT_CHANNELS
    pretrained = (
        args.pretrained
        if args.pretrained is not None
        else args.architecture == "convnext_tiny"
    )
    if args.pretrained_weights and not pretrained:
        raise ValueError("--pretrained-weights requires --pretrained")
    if pretrained and args.architecture != "convnext_tiny":
        raise ValueError("ImageNet pretraining is only available for convnext_tiny")
    unet_config = UNetConfig(
        architecture=args.architecture,
        in_channels=len(channels),
        base_channels=args.base_channels,
        norm=args.norm,
        pretrained=pretrained,
        pretrained_weights=args.pretrained_weights,
    )
    loss_config = LossConfig(
        huber_weight=args.huber_weight,
        gr_penalty_weight=args.gr_penalty_weight,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        encoder_learning_rate_multiplier=(
            args.encoder_learning_rate_multiplier
            if args.encoder_learning_rate_multiplier is not None
            else (0.1 if args.architecture == "convnext_tiny" else 1.0)
        ),
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        patience=args.patience,
        seed=args.seed,
        n_folds=args.n_folds,
        ema_decay=args.ema_decay,
    )
    if train_config.encoder_learning_rate_multiplier <= 0:
        raise ValueError("--encoder-learning-rate-multiplier must be positive")
    if not 0.0 <= train_config.ema_decay < 1.0:
        raise ValueError("--ema-decay должен находиться в диапазоне [0, 1)")
    augmentation_config = AlignmentAugmentationConfig(
        enabled=args.augmentation == "winner_lite"
    )
    feature_config = WinnerFeatureConfig(
        pf_profiles=tuple(
            value.strip() for value in args.pf_profiles.split(",") if value.strip()
        ),
        pf_particles=args.pf_particles,
        pf_trajectories=args.pf_trajectories,
        pf_block_bins=args.pf_block_bins,
        seed=args.seed,
    )
    feature_config.validate()
    device = resolve_device(args.device)
    pairs = discover_well_pairs(args.data_dir)
    if args.well_limit:
        selected_ids = sorted(pairs)[: args.well_limit]
        pairs = {well_id: pairs[well_id] for well_id in selected_ids}
    build_cache(
        args.data_dir,
        args.cache_dir,
        alignment_config,
        canonical_config,
        well_ids=sorted(pairs),
        force=False,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds = make_spatial_folds(pairs, args.n_folds, args.seed)
    folds.to_csv(output_dir / "spatial_folds.csv", index=False)
    manifest = {
        **alignment_manifest(alignment_config, canonical_config),
        "unet_config": asdict(unet_config),
        "loss_config": asdict(loss_config),
        "train_config": asdict(train_config),
        "augmentation_config": asdict(augmentation_config),
        "device": device,
        "channels": list(channels),
        "structural_model": args.structural_model,
        "local_structural_predictions": args.local_structural_predictions,
        "feature_family": feature_family,
        "winner_feature_config": asdict(feature_config),
        "init_checkpoint": args.init_checkpoint,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    selected_folds = (
        [int(value) for value in args.folds.split(",")]
        if args.folds
        else [int(value) for value in sorted(folds["fold"].unique())]
    )
    reports = []
    structural_model = StructuralModel.load(args.structural_model) if args.structural_model else None
    if structural_model is not None and not structural_model.supports_well_exclusion:
        raise RuntimeError(
            "the structural model lacks well provenance; use structural_model_v7_crossfit.pkl "
            "or rebuild it with the current structural_model.py"
        )
    structural_cache_root = (
        Path(args.structural_cache_dir)
        if args.structural_cache_dir
        else Path(str(args.cache_dir) + "_structural")
    )
    local_structural_cache_root = (
        Path(args.local_structural_cache_dir)
        if args.local_structural_cache_dir
        else Path(str(args.cache_dir) + "_local_structural")
    )
    winner_feature_cache_root = (
        Path(args.winner_feature_cache_dir)
        if args.winner_feature_cache_dir
        else Path(str(args.cache_dir) + "_winner_features")
    )
    for fold in selected_folds:
        fold_cache_dir = Path(args.cache_dir)
        if structural_model is not None:
            fold_cache_dir = build_structural_fold_cache(
                args.data_dir,
                args.cache_dir,
                structural_cache_root,
                fold,
                folds,
                structural_model,
                alignment_config,
                force=args.force_structural_cache,
            )
        elif args.local_structural_predictions:
            fold_cache_dir = build_local_structural_fold_cache(
                args.cache_dir,
                args.local_structural_predictions,
                local_structural_cache_root,
                fold,
                folds,
                alignment_config,
                force=args.force_local_structural_cache,
            )
        elif feature_family != "default":
            fold_cache_dir = build_winner_feature_fold_cache(
                args.data_dir,
                args.cache_dir,
                winner_feature_cache_root,
                fold,
                folds,
                feature_family,
                alignment_config,
                feature_config,
                force=args.force_winner_feature_cache,
            )
        reports.append(
            train_fold(
                fold,
                folds,
                fold_cache_dir,
                output_dir,
                alignment_config,
                canonical_config,
                unet_config,
                loss_config,
                train_config,
                augmentation_config,
                device,
                channels,
                args.init_checkpoint,
                feature_config if feature_family != "default" else None,
            )
        )
    if reports:
        combined = pd.concat(reports, ignore_index=True)
        combined.to_csv(output_dir / "oof_report.csv", index=False)
        pooled = math.sqrt(
            np.average(combined["rmse_binned_ft"] ** 2, weights=combined["n_rows"])
        )
        print(f"Биновый OOF RMSE по обученным фолдам: {pooled:.4f} фута")


def _load_checkpoint(path: str | Path, device: str):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    channels = checkpoint.get("channels")
    valid_schemas = {
        tuple(ALIGNMENT_CHANNELS),
        tuple(ALL_ALIGNMENT_CHANNELS),
        tuple(ALL_LOCAL_ALIGNMENT_CHANNELS),
        *(tuple(schema) for schema in FEATURE_FAMILY_CHANNELS.values()),
    }
    if channels is None or tuple(channels) not in valid_schemas:
        raise ValueError(f"channel schema mismatch in checkpoint {path}")
    unet_config = UNetConfig(**checkpoint["unet_config"])
    model = build_alignment_model(unet_config, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def predict(args: argparse.Namespace) -> None:
    _require_torch()
    device = resolve_device(args.device)
    checkpoint_paths: List[str] = []
    for pattern in args.checkpoints:
        matches = glob.glob(pattern)
        checkpoint_paths.extend(matches or [pattern])
    if not checkpoint_paths:
        raise ValueError("no checkpoints supplied")
    first = torch.load(checkpoint_paths[0], map_location="cpu", weights_only=False)
    alignment_config = AlignmentConfig(**first["alignment_config"])
    canonical_config = CanonicalGRConfig(**first["canonical_config"])
    example = build_alignment_example_from_paths(
        args.horizontal, args.typewell, alignment_config, canonical_config
    )
    checkpoint_channels = first.get("channels", list(ALIGNMENT_CHANNELS))
    feature_family = family_from_channels(checkpoint_channels)
    if feature_family in {"pf", "xy", "xy_pf"}:
        stored_feature_config = first.get("winner_feature_config")
        if stored_feature_config:
            stored_feature_config = dict(stored_feature_config)
            stored_feature_config["pf_profiles"] = tuple(
                stored_feature_config.get("pf_profiles", ())
            )
            feature_config = WinnerFeatureConfig(**stored_feature_config)
        else:
            feature_config = WinnerFeatureConfig(
                pf_profiles=tuple(
                    value.strip() for value in args.pf_profiles.split(",") if value.strip()
                ),
                pf_particles=args.pf_particles,
                pf_trajectories=args.pf_trajectories,
                pf_block_bins=args.pf_block_bins,
                seed=args.seed,
            )
        transition_prior = None
        if feature_family in {"pf", "xy_pf"}:
            if not args.transition_prior:
                raise ValueError("--transition-prior is required for PF-input checkpoints")
            from alignment_particle_filter import TransitionPrior

            transition_prior = TransitionPrior.load(args.transition_prior)
        xy_model = None
        if feature_family in {"xy", "xy_pf"}:
            if not args.xy_support_data_dir:
                raise ValueError("--xy-support-data-dir is required for XY-input checkpoints")
            support_pairs = discover_well_pairs(args.xy_support_data_dir)
            xy_model = XYNeighborPriorModel.from_data_dir(
                args.xy_support_data_dir, sorted(support_pairs), feature_config
            )
        example, _, _ = augment_example_for_family(
            example,
            pd.read_csv(args.horizontal),
            feature_family,
            feature_config,
            alignment_config=alignment_config,
            transition_prior=transition_prior,
            xy_model=xy_model,
        )
    elif checkpoint_channels == list(ALL_ALIGNMENT_CHANNELS):
        if not args.structural_model:
            raise ValueError("--structural-model is required for structural checkpoints")
        structural_model = StructuralModel.load(args.structural_model)
        example = augment_with_structural_prior(
            example,
            pd.read_csv(args.horizontal),
            structural_model,
            alignment_config,
        )
    elif checkpoint_channels == list(ALL_LOCAL_ALIGNMENT_CHANNELS):
        if not args.local_structural_prediction:
            raise ValueError(
                "--local-structural-prediction is required for local structural checkpoints"
            )
        example = augment_with_local_structural_prediction(
            example,
            load_local_prediction(args.local_structural_prediction),
            alignment_config,
        )
    image = torch.from_numpy(example.image[None]).to(device)
    probabilities = []
    for path in checkpoint_paths:
        model, checkpoint = _load_checkpoint(path, device)
        if checkpoint["alignment_config"] != first["alignment_config"]:
            raise ValueError("all checkpoints must use the same alignment config")
        if checkpoint.get("channels") != checkpoint_channels:
            raise ValueError("all checkpoints must use the same channel schema")
        with torch.no_grad(), _autocast_context(device):
            logits = model(image)
        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu().numpy()[0])
    probability = np.mean(probabilities, axis=0)
    relative, uncertainty = decode_probability_map(probability, example)
    horizontal = pd.read_csv(args.horizontal)
    output = interpolate_bins_to_rows(horizontal, example, relative, uncertainty)
    if "TVT" in horizontal.columns and horizontal["TVT"].notna().any():
        truth = horizontal.sort_values("MD").reset_index(drop=True).loc[output["row_index"], "TVT"].to_numpy()
        output["TVT_true"] = truth
        output["error"] = output["TVT_pred"] - truth
        print(f"Построчный RMSE: {np.sqrt(np.mean(output['error'] ** 2)):.4f} фута")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    if args.probability_output:
        np.savez_compressed(
            args.probability_output,
            probability=probability.astype(np.float16),
            relative_tvt_grid=example.relative_tvt_grid,
            bin_md=example.bin_md,
            bin_valid=example.bin_valid,
        )
    print(args.output)


def evaluate_fold_rows(args: argparse.Namespace) -> None:
    """Оценить одну контрольную точку на всех исходных строках фолда после PS."""

    _require_torch()
    device = resolve_device(args.device)
    model, checkpoint = _load_checkpoint(args.checkpoint, device)
    folds = pd.read_csv(args.fold_table)
    well_ids = folds.loc[folds.fold == args.fold, "well_id"].astype(str).tolist()
    cache_dir = Path(args.cache_dir)
    total_squared = 0.0
    total_rows = 0
    report = []
    with torch.no_grad():
        for number, well_id in enumerate(well_ids, start=1):
            example = load_alignment_example(cache_dir / f"{well_id}.npz")
            if example.image.shape[0] != len(checkpoint["channels"]):
                raise ValueError(
                    f"{well_id} has {example.image.shape[0]} channels; "
                    f"checkpoint expects {len(checkpoint['channels'])}"
                )
            image = torch.from_numpy(example.image[None]).to(device)
            with _autocast_context(device):
                logits = model(image)
            probability = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]
            relative, uncertainty = decode_probability_map(probability, example)
            horizontal = pd.read_csv(
                Path(args.data_dir) / f"{well_id}__horizontal_well.csv"
            ).sort_values("MD").reset_index(drop=True)
            predicted = interpolate_bins_to_rows(
                horizontal, example, relative, uncertainty
            )
            truth = horizontal.loc[predicted.row_index, "TVT"].to_numpy(float)
            valid = np.isfinite(truth)
            error = predicted.loc[valid, "TVT_pred"].to_numpy(float) - truth[valid]
            squared = float(np.sum(error**2))
            count = int(valid.sum())
            total_squared += squared
            total_rows += count
            report.append(
                {
                    "well_id": well_id,
                    "rmse_row_ft": math.sqrt(squared / max(count, 1)),
                    "n_rows": count,
                }
            )
            if number == 1 or number % 25 == 0 or number == len(well_ids):
                print(f"Построчная оценка {number}/{len(well_ids)}: {well_id}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(output, index=False)
    rmse = math.sqrt(total_squared / max(total_rows, 1))
    print(f"фолд={args.fold} построчный RMSE={rmse:.4f} фута ({total_rows} строк)")


def smoke(args: argparse.Namespace) -> None:
    _require_torch()
    pairs = discover_well_pairs(args.data_dir)
    well_id = args.well_id or sorted(pairs)[0]
    example = build_alignment_example_from_paths(*pairs[well_id])
    device = resolve_device(args.device)
    config = UNetConfig(
        architecture=args.architecture,
        base_channels=args.base_channels,
        pretrained=args.pretrained,
        pretrained_weights=args.pretrained_weights,
    )
    model = build_alignment_model(config).to(device)
    image = torch.from_numpy(example.image[None]).to(device)
    target = torch.from_numpy(example.target_distribution[None]).to(device)
    weight = torch.from_numpy(example.loss_weight[None]).to(device)
    grid = torch.from_numpy(example.relative_tvt_grid[None]).to(device)
    with torch.no_grad(), _autocast_context(device):
        logits = model(image)
        loss, parts = alignment_loss(
            logits,
            target,
            weight,
            grid,
            image[:, ALIGNMENT_CHANNELS.index("abs_gr_gap")],
        )
    print(
        json.dumps(
            {
                "well_id": well_id,
                "architecture": config.architecture,
                "image_shape": list(image.shape),
                "logits_shape": list(logits.shape),
                **parts,
            },
            indent=2,
        )
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    cache = commands.add_parser("cache", help="Canonicalize wells and cache 2D examples")
    cache.add_argument("--data-dir", required=True)
    cache.add_argument("--cache-dir", required=True)
    cache.add_argument("--well-limit", type=int)
    cache.add_argument("--force", action="store_true")

    train = commands.add_parser("train", help="Run geographic cross-validation")
    train.add_argument("--data-dir", required=True)
    train.add_argument("--cache-dir", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--device", default="auto")
    train.add_argument(
        "--well-limit",
        type=int,
        help="Debug-only limit; changes the recipe and must not be used for final OOF",
    )
    train.add_argument("--n-folds", type=int, default=5)
    train.add_argument("--folds", help="Comma-separated subset, e.g. 0 or 0,1")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--patience", type=int, default=6)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument(
        "--architecture",
        choices=["residual", "convnext_tiny"],
        default="residual",
        help="Model family; convnext_tiny uses ImageNet weights by default",
    )
    train.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable official ImageNet weights (default: enabled for ConvNeXt)",
    )
    train.add_argument(
        "--pretrained-weights",
        help="Optional local torchvision ConvNeXt-Tiny checkpoint; otherwise download official weights",
    )
    train.add_argument("--base-channels", type=int, default=16)
    train.add_argument("--norm", choices=["batch", "group"], default="batch")
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument(
        "--encoder-learning-rate-multiplier",
        type=float,
        help="Encoder LR / decoder LR (default: 0.1 for ConvNeXt, 1.0 otherwise)",
    )
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA обучаемых весов; 0 отключает EMA (по умолчанию: 0.999)",
    )
    train.add_argument("--huber-weight", type=float, default=0.25)
    train.add_argument("--gr-penalty-weight", type=float, default=0.02)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--augmentation",
        choices=["none", "winner_lite"],
        default="none",
        help="Winner-inspired Z-shift, GR affine, masking and tail-crop augmentation",
    )
    train.add_argument(
        "--structural-model",
        help="Provenance-aware full structural model; enables fold-local structural channels",
    )
    train.add_argument(
        "--structural-cache-dir",
        help="Separate fold cache root (default: <cache-dir>_structural)",
    )
    train.add_argument("--force-structural-cache", action="store_true")
    train.add_argument(
        "--local-structural-predictions",
        help="Run root containing fold_N/predictions from local_structural_convnet.py",
    )
    train.add_argument(
        "--local-structural-cache-dir",
        help="Alignment cache for local priors (default: <cache-dir>_local_structural)",
    )
    train.add_argument("--force-local-structural-cache", action="store_true")
    train.add_argument(
        "--init-checkpoint",
        help="Optional checkpoint path; {fold} is expanded and extra input channels start at zero",
    )
    train.add_argument(
        "--feature-family",
        choices=sorted(FEATURE_FAMILY_CHANNELS),
        default="default",
        help="Neural input family: base, PF posterior, analytical XY prior, or XY+PF",
    )
    train.add_argument(
        "--winner-feature-cache-dir",
        help="Fold cache root for PF/XY families (default: <cache-dir>_winner_features)",
    )
    train.add_argument("--force-winner-feature-cache", action="store_true")
    train.add_argument("--pf-profiles", default="stable,stable,recovery,recovery")
    train.add_argument("--pf-particles", type=int, default=384)
    train.add_argument("--pf-trajectories", type=int, default=48)
    train.add_argument("--pf-block-bins", type=int, default=2)

    prediction = commands.add_parser("predict", help="Predict one well with one or more folds")
    prediction.add_argument("--horizontal", required=True)
    prediction.add_argument("--typewell", required=True)
    prediction.add_argument("--checkpoints", nargs="+", required=True)
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--probability-output")
    prediction.add_argument("--device", default="auto")
    prediction.add_argument(
        "--structural-model",
        help="Full structural model, required by checkpoints trained with structural channels",
    )
    prediction.add_argument(
        "--local-structural-prediction",
        help="Per-well NPZ produced by the local structural ConvNet",
    )
    prediction.add_argument(
        "--xy-support-data-dir",
        help="Training-well directory used as analytical XY support",
    )
    prediction.add_argument(
        "--transition-prior",
        help="Full-train transition prior required by PF-input checkpoints",
    )
    prediction.add_argument("--pf-profiles", default="stable,stable,recovery,recovery")
    prediction.add_argument("--pf-particles", type=int, default=384)
    prediction.add_argument("--pf-trajectories", type=int, default=48)
    prediction.add_argument("--pf-block-bins", type=int, default=2)
    prediction.add_argument("--seed", type=int, default=42)

    evaluation = commands.add_parser(
        "evaluate-fold", help="Evaluate a checkpoint on original post-PS rows"
    )
    evaluation.add_argument("--data-dir", required=True)
    evaluation.add_argument("--cache-dir", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--fold-table", required=True)
    evaluation.add_argument("--fold", type=int, required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--device", default="auto")

    check = commands.add_parser("smoke", help="One forward/loss pass on a real well")
    check.add_argument("--data-dir", required=True)
    check.add_argument("--well-id")
    check.add_argument("--device", default="auto")
    check.add_argument(
        "--architecture",
        choices=["residual", "convnext_tiny"],
        default="residual",
    )
    check.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    check.add_argument("--pretrained-weights")
    check.add_argument("--base-channels", type=int, default=8)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "cache":
        pairs = discover_well_pairs(args.data_dir)
        well_ids = sorted(pairs)
        if args.well_limit:
            well_ids = well_ids[: args.well_limit]
        build_cache(args.data_dir, args.cache_dir, well_ids=well_ids, force=args.force)
    elif args.command == "train":
        train_cross_validation(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "evaluate-fold":
        evaluate_fold_rows(args)
    elif args.command == "smoke":
        smoke(args)


if __name__ == "__main__":
    main()
