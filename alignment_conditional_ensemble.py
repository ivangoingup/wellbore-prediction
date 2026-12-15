"""Маршрутизация и OOF-калибровка семейств default, PF, XY и XY+PF.

Исходные шесть весов повторяют решение победителя. Политика маршрутизации
обучается только по OOF/валидационной XY-диагностике, помечает заданную долю
худших скважин как ненадёжные и переводит их на ветвь default/PF. После
локального обучения веса обеих ветвей можно честно переподобрать внешним
cross-fit по компактным OOF-траекториям.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from alignment_data import (
    AlignmentConfig,
    build_alignment_example_from_paths,
    decode_probability_map,
    discover_well_pairs,
    interpolate_bins_to_rows,
)
from alignment_particle_filter import TransitionPrior
from alignment_unet import (
    CachedAlignmentDataset,
    _autocast_context,
    _batch_to_device,
    _load_checkpoint,
    resolve_device,
)
from alignment_winner_features import (
    WinnerFeatureConfig,
    XYNeighborPriorModel,
    XY_QUALITY_COLUMNS,
    augment_example_for_family,
    family_from_channels,
    summarize_xy_quality,
)
from gr_canonicalization import CanonicalGRConfig


GENERAL_FAMILY_WEIGHTS: dict[str, float] = {
    "default_0719": 0.07,
    "pf_0729": 0.00,
    "default_0801": 0.07,
    "xy_0724": 0.28,
    "xy_0801": 0.28,
    "xy_pf_0803": 0.28,
}

NO_XY_FAMILY_WEIGHTS: dict[str, float] = {
    "default_0719": 0.40,
    "pf_0729": 0.20,
    "default_0801": 0.40,
    "xy_0724": 0.00,
    "xy_0801": 0.00,
    "xy_pf_0803": 0.00,
}


@dataclass(frozen=True)
class RoutingPolicy:
    quality_scales: dict[str, float]
    risk_threshold: float
    unreliable_fraction: float = 0.10
    general_weights: dict[str, float] | None = None
    no_xy_weights: dict[str, float] | None = None
    fit_wells: int = 0
    calibration: dict[str, Any] | None = None

    def __post_init__(self):
        if self.general_weights is None:
            object.__setattr__(self, "general_weights", dict(GENERAL_FAMILY_WEIGHTS))
        if self.no_xy_weights is None:
            object.__setattr__(self, "no_xy_weights", dict(NO_XY_FAMILY_WEIGHTS))

    def risk(self, quality: Mapping[str, float]) -> float:
        values = []
        for name in XY_QUALITY_COLUMNS:
            value = float(quality.get(name, math.inf))
            scale = max(float(self.quality_scales.get(name, 0.0)), 1e-9)
            values.append(value / scale if np.isfinite(value) else math.inf)
        return float(max(values, default=math.inf))

    def is_xy_reliable(self, quality: Mapping[str, float]) -> bool:
        return self.risk(quality) <= float(self.risk_threshold)

    def selected_weights(self, quality: Mapping[str, float]) -> tuple[str, dict[str, float]]:
        if self.is_xy_reliable(quality):
            return "general", dict(self.general_weights or {})
        return "no_xy", dict(self.no_xy_weights or {})

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RoutingPolicy":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _quality_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(XY_QUALITY_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"feature quality report is missing columns: {missing}")
    if "role" in frame:
        validation = frame.loc[frame.role.astype(str) == "validation"]
        if len(validation):
            frame = validation
    columns = ["well_id", *XY_QUALITY_COLUMNS] if "well_id" in frame else list(XY_QUALITY_COLUMNS)
    output = frame[columns].copy()
    if "well_id" in output:
        output = output.groupby("well_id", sort=True, as_index=False).median(numeric_only=True)
    for name in XY_QUALITY_COLUMNS:
        output[name] = pd.to_numeric(output[name], errors="coerce")
    return output.replace([np.inf, -np.inf], np.nan).dropna(subset=list(XY_QUALITY_COLUMNS))


def fit_routing_policy(
    frame: pd.DataFrame,
    *,
    unreliable_fraction: float = 0.10,
    scale_quantile: float = 0.95,
    general_weights: Mapping[str, float] | None = None,
    no_xy_weights: Mapping[str, float] | None = None,
) -> RoutingPolicy:
    """Обучить безопасный для инференса маршрутизатор худшего хвоста по OOF-диагностике скважин."""

    if not 0.0 < unreliable_fraction < 1.0:
        raise ValueError("unreliable_fraction must be between zero and one")
    if not 0.5 <= scale_quantile < 1.0:
        raise ValueError("scale_quantile must be in [0.5, 1.0)")
    quality = _quality_frame(frame)
    if len(quality) < 5:
        raise ValueError("at least five complete OOF wells are required to fit routing")
    scales = {
        name: max(float(np.quantile(quality[name], scale_quantile)), 1e-9)
        for name in XY_QUALITY_COLUMNS
    }
    risk = np.max(
        np.column_stack(
            [quality[name].to_numpy(dtype=float) / scales[name] for name in XY_QUALITY_COLUMNS]
        ),
        axis=1,
    )
    threshold = float(np.quantile(risk, 1.0 - unreliable_fraction))
    return RoutingPolicy(
        quality_scales=scales,
        risk_threshold=threshold,
        unreliable_fraction=float(unreliable_fraction),
        general_weights=dict(general_weights or GENERAL_FAMILY_WEIGHTS),
        no_xy_weights=dict(no_xy_weights or NO_XY_FAMILY_WEIGHTS),
        fit_wells=int(len(quality)),
    )


def blend_family_probabilities(
    family_probabilities: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, float]]:
    active = {
        name: float(weight)
        for name, weight in weights.items()
        if name in family_probabilities and float(weight) > 0.0
    }
    if not active:
        raise ValueError("routing selected no available model family")
    total = sum(active.values())
    normalized = {name: weight / total for name, weight in active.items()}
    shapes = {np.asarray(family_probabilities[name]).shape for name in normalized}
    if len(shapes) != 1:
        raise ValueError(f"family probability shapes differ: {sorted(shapes)}")
    blended = sum(
        normalized[name] * np.asarray(family_probabilities[name], dtype=np.float64)
        for name in normalized
    )
    blended /= np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
    return blended.astype(np.float32), normalized


def _checkpoint_paths(patterns: Sequence[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        paths.extend(matches or [str(pattern)])
    if not paths:
        raise ValueError("model family contains no checkpoints")
    return paths


def load_family_spec(path: str | Path) -> dict[str, list[str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("family spec must be a non-empty JSON object")
    output = {}
    for name, value in raw.items():
        patterns = value.get("checkpoints") if isinstance(value, dict) else value
        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"family {name!r} must contain a checkpoint list")
        output[str(name)] = _checkpoint_paths([str(pattern) for pattern in patterns])
    return output


def load_family_oof_spec(path: str | Path) -> dict[str, dict[str, Any]]:
    """Загрузить расширенную спецификацию checkpoint и фолдовых OOF-кэшей."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("спецификация семейств должна быть непустым JSON-объектом")
    output: dict[str, dict[str, Any]] = {}
    for family_name, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(
                f"{family_name}: для сбора OOF нужны поля checkpoints, fold_table и cache_pattern"
            )
        patterns = value.get("checkpoints")
        fold_table = value.get("fold_table")
        cache_pattern = value.get("cache_pattern")
        if not isinstance(patterns, list) or not patterns:
            raise ValueError(f"{family_name}: поле checkpoints должно быть непустым списком")
        if not fold_table or not cache_pattern:
            raise ValueError(f"{family_name}: не заданы fold_table или cache_pattern")
        output[str(family_name)] = {
            "checkpoints": _checkpoint_paths([str(pattern) for pattern in patterns]),
            "fold_table": str(fold_table),
            "cache_pattern": str(cache_pattern),
        }
    return output


def _fold_from_checkpoint(path: str | Path) -> int:
    matches = re.findall(r"(?:^|[/\\])fold_(\d+)(?:[/\\]|$)", str(path))
    if len(matches) != 1:
        raise ValueError(f"не удалось однозначно определить фолд checkpoint: {path}")
    return int(matches[0])


def _selected_family_names(
    available: Sequence[str], requested: str | None
) -> list[str]:
    if not requested:
        return list(available)
    selected = [value.strip() for value in requested.split(",") if value.strip()]
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"неизвестные семейства: {unknown}")
    return selected


def collect_oof_paths_command(args: argparse.Namespace) -> None:
    """Выполнить fold-safe инференс и сохранить компактные OOF-траектории."""

    import torch
    from torch.utils.data import DataLoader

    if args.batch_size < 1:
        raise ValueError("--batch-size должен быть положительным")
    if args.num_workers < 0:
        raise ValueError("--num-workers не может быть отрицательным")
    device = resolve_device(args.device)
    specification = load_family_oof_spec(args.family_spec)
    family_names = _selected_family_names(list(specification), args.families)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "family_spec": str(args.family_spec),
        "device": device,
        "batch_size": int(args.batch_size),
        "families": {},
    }
    for family_number, family_name in enumerate(family_names, start=1):
        entry = specification[family_name]
        checkpoints_by_fold: dict[int, str] = {}
        for checkpoint_path in entry["checkpoints"]:
            fold = _fold_from_checkpoint(checkpoint_path)
            if fold in checkpoints_by_fold:
                raise ValueError(f"{family_name}: несколько checkpoint для фолда {fold}")
            checkpoints_by_fold[fold] = checkpoint_path
        fold_table = pd.read_csv(entry["fold_table"])
        expected_folds = sorted(int(value) for value in fold_table["fold"].unique())
        missing_folds = sorted(set(expected_folds) - set(checkpoints_by_fold))
        if missing_folds:
            raise ValueError(f"{family_name}: отсутствуют checkpoint фолдов {missing_folds}")
        family_dir = output_root / family_name
        family_dir.mkdir(parents=True, exist_ok=True)
        first_checkpoint = torch.load(
            checkpoints_by_fold[expected_folds[0]], map_location="cpu", weights_only=False
        )
        feature_family = family_from_channels(first_checkpoint.get("channels", ()))
        if feature_family is None:
            raise ValueError(f"{family_name}: неизвестная схема входных каналов")
        print(
            f"OOF-семейство {family_number}/{len(family_names)}: {family_name} "
            f"({feature_family})",
            flush=True,
        )
        family_wells = 0
        for fold in expected_folds:
            destination = family_dir / f"fold_{fold}.npz"
            validation_ids = (
                fold_table.loc[fold_table["fold"] == fold, "well_id"].astype(str).tolist()
            )
            if destination.exists() and not args.force:
                with np.load(destination, allow_pickle=False) as stored:
                    stored_ids = stored["well_id"].astype(str).tolist()
                if stored_ids != validation_ids:
                    raise ValueError(
                        f"состав скважин не совпадает в существующем {destination}; "
                        "используйте --force"
                    )
                family_wells += len(stored_ids)
                print(
                    f"  фолд={fold}: используется готовый OOF ({len(stored_ids)} скважин)",
                    flush=True,
                )
                continue
            cache_paths = [
                Path(
                    entry["cache_pattern"].format(
                        family=feature_family, fold=fold, well_id=well_id
                    )
                )
                for well_id in validation_ids
            ]
            missing_cache = [str(path) for path in cache_paths if not path.exists()]
            if missing_cache:
                raise FileNotFoundError(
                    f"{family_name}, фолд {fold}: нет OOF-кэша {missing_cache[0]}"
                )
            loader = DataLoader(
                CachedAlignmentDataset(cache_paths),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.startswith("cuda"),
            )
            model, checkpoint = _load_checkpoint(checkpoints_by_fold[fold], device)
            predicted_batches = []
            truth_batches = []
            row_count_batches = []
            valid_batches = []
            received_ids: list[str] = []
            with torch.inference_mode():
                for batch in loader:
                    batch = _batch_to_device(batch, device)
                    if batch["image"].shape[1] != len(checkpoint["channels"]):
                        raise ValueError(
                            f"{family_name}, фолд {fold}: число каналов OOF-кэша "
                            "не совпадает с checkpoint"
                        )
                    with _autocast_context(device):
                        logits = model(batch["image"])
                    probability = torch.softmax(logits.float(), dim=-1)
                    grid = batch["relative_tvt_grid"][:, None, :]
                    expected = (probability * grid).sum(dim=-1)
                    anchor = expected.gather(1, batch["ps_bin"][:, None])
                    predicted_batches.append((expected - anchor).cpu().numpy())
                    truth_batches.append(batch["true_tvt_relative"].cpu().numpy())
                    row_count_batches.append(batch["row_count"].cpu().numpy())
                    valid_batches.append(batch["bin_is_target"].bool().cpu().numpy())
                    received_ids.extend(str(value) for value in batch["well_id"])
                    if (
                        len(received_ids) == len(validation_ids)
                        or len(received_ids) // 25
                        != (len(received_ids) - len(batch["well_id"])) // 25
                    ):
                        print(
                            f"    фолд={fold}: {len(received_ids)}/{len(validation_ids)}",
                            flush=True,
                        )
            if received_ids != validation_ids:
                raise RuntimeError(f"{family_name}, фолд {fold}: нарушен порядок OOF-скважин")
            np.savez_compressed(
                destination,
                family_name=np.asarray(family_name),
                feature_family=np.asarray(feature_family),
                fold=np.full(len(received_ids), fold, dtype=np.int16),
                well_id=np.asarray(received_ids),
                prediction=np.concatenate(predicted_batches).astype(np.float32),
                truth=np.concatenate(truth_batches).astype(np.float32),
                row_count=np.concatenate(row_count_batches).astype(np.float32),
                valid=np.concatenate(valid_batches).astype(np.uint8),
            )
            family_wells += len(received_ids)
            print(
                f"  фолд={fold}: сохранено {len(received_ids)} скважин -> {destination}",
                flush=True,
            )
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        manifest["families"][family_name] = {
            "feature_family": feature_family,
            "wells": family_wells,
            **entry,
        }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"OOF-траектории сохранены: {output_root}", flush=True)


def _load_oof_family(path: Path) -> dict[str, Any]:
    files = sorted(path.glob("fold_*.npz"))
    if not files:
        raise FileNotFoundError(f"не найдены OOF-файлы в {path}")
    chunks: dict[str, list[np.ndarray]] = {
        "well_id": [],
        "fold": [],
        "prediction": [],
        "truth": [],
        "row_count": [],
        "valid": [],
    }
    feature_families = set()
    for file_path in files:
        with np.load(file_path, allow_pickle=False) as data:
            for name in chunks:
                chunks[name].append(np.asarray(data[name]))
            feature_families.add(str(data["feature_family"].item()))
    if len(feature_families) != 1:
        raise ValueError(f"в {path} смешаны разные семейства признаков")
    combined = {name: np.concatenate(values) for name, values in chunks.items()}
    order = np.argsort(combined["well_id"].astype(str))
    combined = {name: value[order] for name, value in combined.items()}
    ids = combined["well_id"].astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError(f"в {path} обнаружены повторные OOF-скважины")
    combined["feature_family"] = feature_families.pop()
    return combined


def _fit_simplex_weights(
    prediction: np.ndarray,
    truth: np.ndarray,
    row_count: np.ndarray,
    valid: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Минимизировать взвешенный MSE при неотрицательных весах с суммой 1."""

    from scipy.optimize import minimize

    family_count = prediction.shape[-1]
    flat_prediction = prediction.reshape(-1, family_count)
    flat_truth = truth.reshape(-1)
    flat_weight = row_count.reshape(-1)
    active = valid.reshape(-1).astype(bool)
    active &= np.isfinite(flat_truth) & np.isfinite(flat_weight) & (flat_weight > 0)
    active &= np.isfinite(flat_prediction).all(axis=1)
    x = flat_prediction[active].astype(np.float64, copy=False)
    y = flat_truth[active].astype(np.float64, copy=False)
    weight = flat_weight[active].astype(np.float64, copy=False)
    if len(y) == 0:
        raise ValueError("нет валидных OOF-точек для калибровки весов")
    denominator = float(weight.sum())

    def objective(value: np.ndarray) -> float:
        residual = x @ value - y
        return float((weight @ (residual**2)) / denominator + ridge * (value @ value))

    def gradient(value: np.ndarray) -> np.ndarray:
        residual = x @ value - y
        return 2.0 * (x.T @ (weight * residual)) / denominator + 2.0 * ridge * value

    initial = np.full(family_count, 1.0 / family_count, dtype=np.float64)
    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * family_count,
        constraints={"type": "eq", "fun": lambda value: value.sum() - 1.0},
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"оптимизатор весов не сошёлся: {result.message}")
    weights = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
    weights[weights < 1e-8] = 0.0
    return weights / weights.sum()


def _pooled_path_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    row_count: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    active = valid.astype(bool) & np.isfinite(truth) & np.isfinite(prediction)
    error = np.where(active, prediction - np.nan_to_num(truth), 0.0)
    weight = np.where(active, row_count, 0.0)
    squared_by_well = np.sum(error**2 * weight, axis=1)
    rows_by_well = np.sum(weight, axis=1)
    pooled = math.sqrt(float(squared_by_well.sum()) / max(float(rows_by_well.sum()), 1.0))
    return pooled, squared_by_well, rows_by_well


def _weight_mapping(names: Sequence[str], values: Sequence[float]) -> dict[str, float]:
    return {name: float(value) for name, value in zip(names, values)}


def calibrate_weights_command(args: argparse.Namespace) -> None:
    """Cross-fit подобрать веса ветвей general/no_xy и записать новую политику."""

    if args.ridge < 0.0:
        raise ValueError("--ridge не может быть отрицательным")
    specification = load_family_oof_spec(args.family_spec)
    family_names = _selected_family_names(list(specification), args.families)
    loaded = {
        name: _load_oof_family(Path(args.oof_dir) / name) for name in family_names
    }
    reference_ids = loaded[family_names[0]]["well_id"].astype(str)
    reference_truth = loaded[family_names[0]]["truth"]
    reference_rows = loaded[family_names[0]]["row_count"]
    reference_valid = loaded[family_names[0]]["valid"].astype(bool)
    for name in family_names[1:]:
        current = loaded[name]
        if not np.array_equal(current["well_id"].astype(str), reference_ids):
            raise ValueError(f"{name}: набор OOF-скважин не совпадает")
        if not np.allclose(current["truth"], reference_truth, equal_nan=True):
            raise ValueError(f"{name}: OOF-цели не совпадают")
        if not np.allclose(current["row_count"], reference_rows):
            raise ValueError(f"{name}: веса строк OOF не совпадают")
    prediction = np.stack([loaded[name]["prediction"] for name in family_names], axis=-1)
    feature_families = {
        name: str(loaded[name]["feature_family"]) for name in family_names
    }

    quality_frames = [
        pd.read_csv(path)
        for pattern in args.feature_reports
        for path in (glob.glob(pattern) or [pattern])
    ]
    quality = _quality_frame(pd.concat(quality_frames, ignore_index=True)).set_index("well_id")
    policy = RoutingPolicy.load(args.routing_policy)
    missing_quality = sorted(set(reference_ids) - set(quality.index.astype(str)))
    if missing_quality:
        raise ValueError(f"нет XY-диагностики для OOF-скважины {missing_quality[0]}")
    route = np.asarray(
        [
            policy.selected_weights(quality.loc[well_id].to_dict())[0]
            for well_id in reference_ids
        ]
    )

    meta_fold_path = args.meta_fold_table or specification[family_names[0]]["fold_table"]
    meta_table = pd.read_csv(meta_fold_path).set_index("well_id")
    missing_meta = sorted(set(reference_ids) - set(meta_table.index.astype(str)))
    if missing_meta:
        raise ValueError(f"нет meta-фолда для OOF-скважины {missing_meta[0]}")
    meta_fold = np.asarray([int(meta_table.loc[well_id, "fold"]) for well_id in reference_ids])

    branch_indices = {
        "general": np.arange(len(family_names), dtype=int),
        "no_xy": np.asarray(
            [
                index
                for index, name in enumerate(family_names)
                if feature_families[name] not in {"xy", "xy_pf"}
            ],
            dtype=int,
        ),
    }
    if not len(branch_indices["no_xy"]):
        raise ValueError("в спецификации нет ни одного семейства без XY")

    crossfit_prediction = np.full(reference_truth.shape, np.nan, dtype=np.float32)
    crossfit_weights: dict[str, dict[str, dict[str, float]]] = {}
    for fold in sorted(np.unique(meta_fold)):
        crossfit_weights[str(int(fold))] = {}
        for branch in ("general", "no_xy"):
            validation_wells = (meta_fold == fold) & (route == branch)
            if not validation_wells.any():
                continue
            training_wells = (meta_fold != fold) & (route == branch)
            indices = branch_indices[branch]
            fitted = _fit_simplex_weights(
                prediction[training_wells][..., indices],
                reference_truth[training_wells],
                reference_rows[training_wells],
                reference_valid[training_wells],
                args.ridge,
            )
            crossfit_prediction[validation_wells] = np.tensordot(
                prediction[validation_wells][..., indices], fitted, axes=([-1], [0])
            )
            crossfit_weights[str(int(fold))][branch] = _weight_mapping(
                [family_names[index] for index in indices], fitted
            )
    crossfit_rmse, crossfit_squared, crossfit_rows = _pooled_path_metrics(
        crossfit_prediction, reference_truth, reference_rows, reference_valid
    )

    final_weights: dict[str, dict[str, float]] = {}
    fitted_prediction = np.full(reference_truth.shape, np.nan, dtype=np.float32)
    for branch in ("general", "no_xy"):
        wells = route == branch
        indices = branch_indices[branch]
        fitted = _fit_simplex_weights(
            prediction[wells][..., indices],
            reference_truth[wells],
            reference_rows[wells],
            reference_valid[wells],
            args.ridge,
        )
        complete = np.zeros(len(family_names), dtype=float)
        complete[indices] = fitted
        final_weights[branch] = _weight_mapping(family_names, complete)
        fitted_prediction[wells] = np.tensordot(
            prediction[wells][..., indices], fitted, axes=([-1], [0])
        )
    fitted_rmse, _, _ = _pooled_path_metrics(
        fitted_prediction, reference_truth, reference_rows, reference_valid
    )

    original_prediction = np.full(reference_truth.shape, np.nan, dtype=np.float32)
    for branch, weights in (
        ("general", policy.general_weights or {}),
        ("no_xy", policy.no_xy_weights or {}),
    ):
        wells = route == branch
        available = np.asarray([max(float(weights.get(name, 0.0)), 0.0) for name in family_names])
        if available.sum() <= 0:
            continue
        available /= available.sum()
        original_prediction[wells] = np.tensordot(
            prediction[wells], available, axes=([-1], [0])
        )
    original_rmse, _, _ = _pooled_path_metrics(
        original_prediction, reference_truth, reference_rows, reference_valid
    )
    per_family_rmse = {
        name: _pooled_path_metrics(
            prediction[..., index], reference_truth, reference_rows, reference_valid
        )[0]
        for index, name in enumerate(family_names)
    }
    calibration = {
        "method": "OOF cross-fit simplex weighted MSE",
        "families": family_names,
        "feature_families": feature_families,
        "ridge": float(args.ridge),
        "meta_fold_table": str(meta_fold_path),
        "route_wells": {
            branch: int(np.sum(route == branch)) for branch in ("general", "no_xy")
        },
        "per_family_rmse_binned_ft": per_family_rmse,
        "original_policy_rmse_binned_ft": original_rmse,
        "crossfit_rmse_binned_ft": crossfit_rmse,
        "final_fit_rmse_binned_ft": fitted_rmse,
        "crossfit_weights": crossfit_weights,
    }
    calibrated_policy = RoutingPolicy(
        quality_scales=dict(policy.quality_scales),
        risk_threshold=policy.risk_threshold,
        unreliable_fraction=policy.unreliable_fraction,
        general_weights=final_weights["general"],
        no_xy_weights=final_weights["no_xy"],
        fit_wells=policy.fit_wells,
        calibration=calibration,
    )
    calibrated_policy.save(args.output)
    summary_path = Path(args.summary) if args.summary else Path(args.output).with_suffix(
        ".calibration.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {**calibration, "final_weights": final_weights},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    well_report = pd.DataFrame(
        {
            "well_id": reference_ids,
            "meta_fold": meta_fold,
            "route": route,
            "rmse_binned_ft": np.sqrt(
                crossfit_squared / np.maximum(crossfit_rows, 1.0)
            ),
            "n_rows": crossfit_rows.astype(int),
        }
    )
    report_path = Path(args.report) if args.report else Path(args.output).with_suffix(
        ".oof_report.csv"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    well_report.to_csv(report_path, index=False)
    print(f"Исходная политика OOF RMSE: {original_rmse:.4f} фута", flush=True)
    print(f"Cross-fit калибровка OOF RMSE: {crossfit_rmse:.4f} фута", flush=True)
    print(f"Финальная подгонка на всех OOF: {fitted_rmse:.4f} фута", flush=True)
    print(json.dumps(final_weights, indent=2, ensure_ascii=False), flush=True)
    print(f"Калиброванная политика сохранена: {args.output}", flush=True)


def _feature_config(metadata: dict) -> WinnerFeatureConfig:
    values = metadata.get("winner_feature_config")
    if not values:
        return WinnerFeatureConfig()
    values = dict(values)
    values["pf_profiles"] = tuple(values.get("pf_profiles", ()))
    return WinnerFeatureConfig(**values)


def fit_router_command(args: argparse.Namespace) -> None:
    frames = [pd.read_csv(path) for pattern in args.feature_reports for path in (glob.glob(pattern) or [pattern])]
    if not frames:
        raise ValueError("no feature quality reports found")
    policy = fit_routing_policy(
        pd.concat(frames, ignore_index=True),
        unreliable_fraction=args.unreliable_fraction,
        scale_quantile=args.scale_quantile,
    )
    policy.save(args.output)
    print(json.dumps(asdict(policy), indent=2), flush=True)


def predict_command(args: argparse.Namespace) -> None:
    import torch

    device = resolve_device(args.device)
    policy = RoutingPolicy.load(args.routing_policy)
    family_paths = load_family_spec(args.family_spec)
    first_paths = next(iter(family_paths.values()))
    first = torch.load(first_paths[0], map_location="cpu", weights_only=False)
    alignment_config = AlignmentConfig(**first["alignment_config"])
    canonical_config = CanonicalGRConfig(**first["canonical_config"])
    base = build_alignment_example_from_paths(
        args.horizontal, args.typewell, alignment_config, canonical_config
    )
    horizontal = pd.read_csv(args.horizontal)
    support_pairs = discover_well_pairs(args.xy_support_data_dir)
    support_ids = sorted(support_pairs)
    transition_prior = TransitionPrior.load(args.transition_prior) if args.transition_prior else None

    family_probability: dict[str, np.ndarray] = {}
    family_metadata: dict[str, tuple[dict, str, WinnerFeatureConfig]] = {}
    xy_model_cache: dict[WinnerFeatureConfig, XYNeighborPriorModel] = {}
    xy_result_cache = {}
    particle_result_cache = {}
    routing_config = None
    for family_name, checkpoint_paths in family_paths.items():
        metadata = torch.load(checkpoint_paths[0], map_location="cpu", weights_only=False)
        if metadata["alignment_config"] != first["alignment_config"]:
            raise ValueError("все семейства маршрутизатора должны иметь общую геометрию")
        feature_family = family_from_channels(metadata.get("channels", ()))
        if feature_family is None:
            raise ValueError(f"{family_name}: неподдерживаемая схема входных каналов")
        config = _feature_config(metadata)
        family_metadata[family_name] = (metadata, feature_family, config)
        if routing_config is None and feature_family in {"xy", "xy_pf"}:
            routing_config = config

    # Решение роутера принимается до нейросетевого инференса. Поэтому семейства
    # с нулевым весом вообще не загружаются и не расходуют GPU/CPU-время.
    routing_config = routing_config or WinnerFeatureConfig()
    xy_model_cache[routing_config] = XYNeighborPriorModel.from_data_dir(
        args.xy_support_data_dir, support_ids, routing_config
    )
    xy_result_cache[routing_config] = xy_model_cache[routing_config].predict_frame(
        horizontal, base.well_id
    )
    route_quality = summarize_xy_quality(
        xy_result_cache[routing_config], base.ps_index + 1
    )
    route, requested_weights = policy.selected_weights(route_quality)
    active_family_paths = {
        name: paths
        for name, paths in family_paths.items()
        if float(requested_weights.get(name, 0.0)) > 0.0
    }
    if not active_family_paths:
        raise ValueError(f"ветвь {route} не выбрала ни одного доступного семейства")

    for family_name, checkpoint_paths in active_family_paths.items():
        metadata, feature_family, config = family_metadata[family_name]
        xy_model = None
        xy_result = None
        if feature_family in {"xy", "xy_pf"}:
            if config not in xy_model_cache:
                xy_model_cache[config] = XYNeighborPriorModel.from_data_dir(
                    args.xy_support_data_dir, support_ids, config
                )
                xy_result_cache[config] = xy_model_cache[config].predict_frame(
                    horizontal, base.well_id
                )
            xy_model = xy_model_cache[config]
            xy_result = xy_result_cache[config]
        if feature_family in {"pf", "xy_pf"} and transition_prior is None:
            raise ValueError("для активного PF-семейства требуется --transition-prior")
        particle_result = None
        if feature_family in {"pf", "xy_pf"}:
            particle_result = particle_result_cache.get(config)
        example, xy_result, particle_result = augment_example_for_family(
            base,
            horizontal,
            feature_family,
            config,
            alignment_config=alignment_config,
            transition_prior=transition_prior,
            xy_model=xy_model,
            precomputed_xy_result=xy_result,
            precomputed_particle_result=particle_result,
        )
        if feature_family in {"pf", "xy_pf"} and config not in particle_result_cache:
            particle_result_cache[config] = particle_result
        image = torch.from_numpy(example.image[None]).to(device)
        maps = []
        for checkpoint_path in checkpoint_paths:
            model, checkpoint = _load_checkpoint(checkpoint_path, device)
            if checkpoint.get("channels") != metadata.get("channels"):
                raise ValueError(f"{family_name}: схемы каналов checkpoint различаются")
            with torch.no_grad(), _autocast_context(device):
                logits = model(image)
            maps.append(torch.softmax(logits.float(), dim=-1).cpu().numpy()[0])
        family_probability[family_name] = np.mean(maps, axis=0).astype(np.float32)

    probability, effective_weights = blend_family_probabilities(
        family_probability, requested_weights
    )
    relative, uncertainty = decode_probability_map(probability, base)
    output = interpolate_bins_to_rows(horizontal, base, relative, uncertainty)
    output["model_route"] = route
    output["xy_reliable"] = route == "general"
    output["xy_quality_risk"] = policy.risk(route_quality)
    for family_name, family_map in family_probability.items():
        family_relative, family_uncertainty = decode_probability_map(family_map, base)
        rows = interpolate_bins_to_rows(
            horizontal, base, family_relative, family_uncertainty
        )
        output[f"TVT_{family_name}"] = rows.TVT_pred.to_numpy()
    sorted_horizontal = horizontal.sort_values("MD").reset_index(drop=True)
    if "TVT" in sorted_horizontal and sorted_horizontal["TVT"].notna().any():
        truth = sorted_horizontal.loc[output.row_index, "TVT"].to_numpy(dtype=float)
        valid = np.isfinite(truth)
        output["TVT_true"] = truth
        output["error"] = output.TVT_pred - truth
        if valid.any():
            print(
                f"Условный построчный RMSE: {np.sqrt(np.mean(output.loc[valid, 'error'] ** 2)):.4f} фута",
                flush=True,
            )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    decision = {
        "well_id": base.well_id,
        "route": route,
        "xy_reliable": route == "general",
        "risk": policy.risk(route_quality),
        "risk_threshold": policy.risk_threshold,
        "quality": route_quality,
        "requested_weights": requested_weights,
        "effective_weights": effective_weights,
        "family_checkpoints": active_family_paths,
    }
    decision_path = destination.with_suffix(destination.suffix + ".routing.json")
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    if args.probability_output:
        np.savez_compressed(
            args.probability_output,
            probability=probability.astype(np.float16),
            relative_tvt_grid=base.relative_tvt_grid,
            bin_md=base.bin_md,
            bin_valid=base.bin_valid,
        )
    print(destination, flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "fit-router", help="Обучить маршрутизатор худшего хвоста качества XY"
    )
    fit.add_argument("--feature-reports", nargs="+", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--unreliable-fraction", type=float, default=0.10)
    fit.add_argument("--scale-quantile", type=float, default=0.95)

    collect = commands.add_parser(
        "collect-oof",
        help="Собрать компактные OOF-траектории всех семейств",
    )
    collect.add_argument("--family-spec", required=True)
    collect.add_argument("--output-dir", required=True)
    collect.add_argument("--families", help="Необязательный список имён через запятую")
    collect.add_argument("--batch-size", type=int, default=2)
    collect.add_argument("--num-workers", type=int, default=0)
    collect.add_argument("--device", default="auto")
    collect.add_argument("--force", action="store_true")

    calibrate = commands.add_parser(
        "calibrate-weights",
        help="Cross-fit подобрать веса general/no_xy по OOF-траекториям",
    )
    calibrate.add_argument("--family-spec", required=True)
    calibrate.add_argument("--oof-dir", required=True)
    calibrate.add_argument("--routing-policy", required=True)
    calibrate.add_argument("--feature-reports", nargs="+", required=True)
    calibrate.add_argument("--meta-fold-table")
    calibrate.add_argument("--families", help="Необязательный список имён через запятую")
    calibrate.add_argument("--ridge", type=float, default=1e-4)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--summary")
    calibrate.add_argument("--report")

    predict = commands.add_parser(
        "predict", help="Выполнить условно маршрутизируемый ансамбль"
    )
    predict.add_argument("--horizontal", required=True)
    predict.add_argument("--typewell", required=True)
    predict.add_argument("--xy-support-data-dir", required=True)
    predict.add_argument("--transition-prior")
    predict.add_argument("--family-spec", required=True)
    predict.add_argument("--routing-policy", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--probability-output")
    predict.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "fit-router":
        fit_router_command(args)
    elif args.command == "collect-oof":
        collect_oof_paths_command(args)
    elif args.command == "calibrate-weights":
        calibrate_weights_command(args)
    elif args.command == "predict":
        predict_command(args)


if __name__ == "__main__":
    main()
