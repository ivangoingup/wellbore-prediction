"""
structural_model.py — межскважинное восстановление структурной геологической поверхности.

Реализованная рекомендация: «Восстановить структуру самой формации — это
ключевая задача».

Для одной скважины доступны только калибровочные данные короткого окна GR/TVT
перед Prediction Start (PS). Именно поэтому наивный базовый тренд отдельной
скважины расходится на длинных горизонтах; это уже отмечено в разделе 6.3
architecture.md. Однако каждый `horizontal_well.csv` из сотен обучающих скважин
содержит глубину именованных кровель (ANCC, ASTNU, ASTNL, EGFDU, EGFDL, BUDA)
*в каждой точке траектории*. Получается распределённое по месторождению плотное
облако (X, Y, глубина кровли) для каждой формации. По нему можно оценить гладкую
пространственную поверхность и использовать её как сигнал соседних скважин для
любой новой/тестовой скважины, даже если в её файле нет колонок кровель.

Модуль выполняет следующие действия:
  1. Собирает точки (X, Y, глубина кровли) каждой формации из всех обучающих скважин.
  2. Оценивает быстрый устойчивый пространственный интерполятор: взвешивание по
     обратному расстоянию в k-d-дереве. Метод выбран вместо кригинга/RBF для
     облаков порядка 10^5–10^6 точек, где кригинг/RBF непрактичны без сильного
     прореживания.
  3. Возвращает интерполированную глубину кровли в любой точке (X, Y). Далее
     «структурное смещение» = Z минус интерполированная кровля используется как
     инженерный признак истинного локального структурного наклона, независимый
     от ограниченного окна калибровки отдельной скважины до PS.

Для итогового обучения/инференса модель один раз оценивается на полном обучающем
наборе и сохраняется. При OOF-валидации ``model.py`` заново строит интерполятор
в каждом фолде после удаления его валидационных скважин; иначе их собственные
кровли просочились бы через KD-дерево.
"""

from __future__ import annotations

import glob
import logging
import os
import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FORMATION_TOPS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


@dataclass
class StructuralModelConfig:
    subsample_stride: int = 15   # при построении облака оставлять 1 из N строк скважины
    k_neighbors: int = 12        # число ближайших соседей для интерполяции IDW
    idw_power: float = 2.0       # показатель степени при взвешивании по обратному расстоянию
    max_query_distance_ft: float = 15000.0  # дальше поверхность считается неизвестной (NaN)
    exclusion_candidate_multiplier: int = 64  # дополнительные кандидаты при исключении скважины запроса


class StructuralModel:
    """Пространственный интерполятор глубины кровли по отдельным формациям.

    Оценивается по множеству скважин и доступен в любой точке (X, Y), включая
    скважины, которые сами не предоставили данных о кровлях."""

    def __init__(self, config: Optional[StructuralModelConfig] = None):
        self.config = config or StructuralModelConfig()
        self._trees: Dict[str, cKDTree] = {}
        self._values: Dict[str, np.ndarray] = {}
        self._well_ids: Dict[str, np.ndarray] = {}
        self.formations: List[str] = []

    # -- обучение ------------------------------------------------------

    def fit(self, well_paths: Iterable[str]) -> "StructuralModel":
        points: Dict[str, List[np.ndarray]] = {f: [] for f in FORMATION_TOPS}
        source_wells: Dict[str, List[np.ndarray]] = {f: [] for f in FORMATION_TOPS}
        n_wells_used = 0
        for path in well_paths:
            well_id = os.path.basename(path).replace("__horizontal_well.csv", "")
            try:
                df = pd.read_csv(path, usecols=lambda c: c in {"X", "Y"} | set(FORMATION_TOPS))
            except ValueError:
                continue  # В файле нет ни одной колонки кровель — пропускаем.
            available_tops = [f for f in FORMATION_TOPS if f in df.columns]
            if not available_tops:
                continue
            df = df.iloc[:: self.config.subsample_stride]
            for formation in available_tops:
                sub = df[["X", "Y", formation]].dropna()
                if len(sub) == 0:
                    continue
                points[formation].append(sub.values)
                source_wells[formation].append(np.full(len(sub), well_id, dtype=object))
            n_wells_used += 1

        self.formations = [f for f, chunks in points.items() if chunks]
        if not self.formations:
            raise ValueError(
                "Ни в одном файле скважины не найдены колонки кровель формаций — "
                "структурной модели нужны обучающие скважины с колонками ANCC/ASTNU/"
                "ASTNL/EGFDU/EGFDL/BUDA."
            )

        for formation in self.formations:
            arr = np.concatenate(points[formation], axis=0)
            xy = arr[:, :2].astype(float)
            z = arr[:, 2].astype(float)
            self._trees[formation] = cKDTree(xy)
            self._values[formation] = z
            self._well_ids[formation] = np.concatenate(source_wells[formation])
            logger.info("Структурная модель: формация '%s' обучена на %d точках из %d скважин", formation, len(z), n_wells_used)

        return self

    # -- запросы -------------------------------------------------------

    @property
    def supports_well_exclusion(self) -> bool:
        """Хранит ли pickle происхождение точек, необходимое для LOO-признаков."""
        return hasattr(self, "_well_ids") and all(f in self._well_ids for f in self.formations)

    def excluding_wells(self, held_out_well_ids: Iterable[str]) -> "StructuralModel":
        """Вернуть новую поверхность без контрольных точек отложенных скважин.

        Это быстрый путь структурной кросс-валидации: полное облако один раз
        читается командой ``build-structure``, после чего KD-деревья отдельных
        фолдов перестраиваются в памяти без повторного открытия сотен CSV-файлов.
        """
        if not self.supports_well_exclusion:
            raise RuntimeError(
                "В структурной модели нет данных о происхождении точек; перестройте её "
                "текущим structural_model.py или используйте резервный путь через CSV"
            )
        held_out = set(map(str, held_out_well_ids))
        subset = StructuralModel(config=self.config)
        for formation in self.formations:
            keep = ~np.isin(self._well_ids[formation], list(held_out))
            if not keep.any():
                continue
            xy = np.asarray(self._trees[formation].data)[keep]
            subset._trees[formation] = cKDTree(xy)
            subset._values[formation] = self._values[formation][keep]
            subset._well_ids[formation] = self._well_ids[formation][keep]
            subset.formations.append(formation)
        if not subset.formations:
            raise ValueError("No structural control points remain after excluding validation wells")
        return subset

    def predict(
        self,
        formation: str,
        x: np.ndarray,
        y: np.ndarray,
        exclude_well_id: Optional[str] = None,
    ) -> np.ndarray:
        """Интерполировать глубину кровли формации в заданных точках (x, y),
        взвешивая значения по обратному расстоянию.

        ``exclude_well_id`` удаляет все контрольные точки указанной скважины.
        Это необходимо для обучающих признаков без утечки: обучающая скважина
        должна выглядеть как действительно новая скважина инференса, а не получать
        из KD-дерева собственные плотные маркеры кровель. Возвращает NaN там, где
        формация неизвестна или в пределах ``max_query_distance_ft`` нет допустимых
        контрольных точек.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        out = np.full(len(x), np.nan)
        if formation not in self._trees:
            return out

        tree = self._trees[formation]
        values = self._values[formation]
        k = min(self.config.k_neighbors, len(values))
        query_k = k
        if exclude_well_id is not None:
            if not self.supports_well_exclusion:
                raise RuntimeError(
                    "В структурной модели нет данных о происхождении точек; перестройте её "
                    "текущим structural_model.py перед обучением без утечки"
                )
            query_k = min(
                len(values),
                max(k, k * self.config.exclusion_candidate_multiplier),
            )
        query_xy = np.column_stack([x, y])
        dist, idx = tree.query(query_xy, k=query_k)
        if query_k == 1:  # scipy сжимает последнее измерение при k == 1
            dist = dist[:, None]
            idx = idx[:, None]

        eligible = dist <= self.config.max_query_distance_ft
        if exclude_well_id is not None:
            eligible &= self._well_ids[formation][idx] != exclude_well_id
        # Результаты KD-дерева отсортированы по расстоянию. После исключения
        # скважины запроса оставляем не более первых k допустимых точек.
        eligible &= np.cumsum(eligible, axis=1) <= k

        with np.errstate(divide="ignore"):
            weights = 1.0 / np.power(np.maximum(dist, 1e-6), self.config.idw_power)
        weights[~eligible] = 0.0
        weight_sum = weights.sum(axis=1)
        valid = weight_sum > 0

        interpolated = np.full(len(x), np.nan)
        interpolated[valid] = (weights[valid] * values[idx[valid]]).sum(axis=1) / weight_sum[valid]
        return interpolated

    def predict_all(
        self,
        x: np.ndarray,
        y: np.ndarray,
        exclude_well_id: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        return {
            formation: self.predict(formation, x, y, exclude_well_id=exclude_well_id)
            for formation in self.formations
        }

    def nearest_control_distance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        exclude_well_id: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Расстояние до ближайшей допустимой контрольной точки каждой формации.

        Это доступный при инференсе сигнал неопределённости, а не метрика из
        целевой переменной. Он позволяет следующим моделям отличать интерполяцию
        от дальней пространственной экстраполяции.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        query_xy = np.column_stack([x, y])
        result: Dict[str, np.ndarray] = {}
        for formation in self.formations:
            tree = self._trees[formation]
            if exclude_well_id is None:
                distance, _ = tree.query(query_xy, k=1)
                result[formation] = np.asarray(distance, dtype=float)
                continue
            if not self.supports_well_exclusion:
                raise RuntimeError(
                    "В структурной модели нет данных о происхождении точек; перестройте её перед LOO"
                )
            k = min(
                len(self._values[formation]),
                max(1, self.config.k_neighbors * self.config.exclusion_candidate_multiplier),
            )
            distance, index = tree.query(query_xy, k=k)
            if k == 1:
                distance, index = distance[:, None], index[:, None]
            eligible = self._well_ids[formation][index] != exclude_well_id
            masked = np.where(eligible, distance, np.inf)
            result[formation] = masked.min(axis=1)
        return result

    # -- сохранение ------------------------------------------------------

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Структурная модель (%d формаций) сохранена в %s", len(self.formations), path)

    @classmethod
    def load(cls, path: str) -> "StructuralModel":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} не содержит StructuralModel")
        return obj


def fit_structural_model_from_dir(data_dir: str, config: Optional[StructuralModelConfig] = None) -> StructuralModel:
    """Обучить StructuralModel на всех найденных в каталоге файлах
    `*__horizontal_well.csv` (обычно это каталог train)."""
    paths = sorted(glob.glob(os.path.join(data_dir, "*__horizontal_well.csv")))
    if not paths:
        raise FileNotFoundError(f"В каталоге {data_dir} не найдены файлы *__horizontal_well.csv")
    logger.info("Обучение структурной модели на %d файлах скважин из %s", len(paths), data_dir)
    return StructuralModel(config).fit(paths)


def add_structural_features(
    df: pd.DataFrame,
    structural_model: StructuralModel,
    exclude_well_id: Optional[str] = None,
) -> pd.DataFrame:
    """Добавить для каждой известной структурной модели формации:
      * `struct_{formation}_depth` — интерполированную глубину кровли в (X, Y);
      * `struct_{formation}_offset` — Z минус эту глубину, то есть положение
        относительно структурной поверхности; именно этот признак переносит
        информацию о межскважинном наклоне.
    """
    df = df.copy()
    preds = structural_model.predict_all(
        df["X"].values,
        df["Y"].values,
        exclude_well_id=exclude_well_id,
    )
    for formation, depth in preds.items():
        df[f"struct_{formation}_depth"] = depth
        df[f"struct_{formation}_offset"] = df["Z"].values - depth
    return df


if __name__ == "__main__":
    raise SystemExit(
        "Do not run this file directly (python structural_model.py) — pickled "
        "classes would bind to '__main__' and fail to load on a normal "
        "'import structural_model'. Fit and save a structural model via:\n"
        "    python model.py build-structure --data-dir <train_dir> --output structural_model.pkl"
    )
