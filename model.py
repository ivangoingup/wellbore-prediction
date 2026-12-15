"""
model.py — модели CatBoost для задачи прогноза геологии скважины (TVT).

Модуль использует таблицы из features.py, содержащие по одной строке на каждую
точку MD горизонта прогнозирования, то есть MD >= Prediction Start, и обучает
регрессоры градиентного бустинга CatBoost для прогноза TVT после Prediction
Start (PS). Целевая метрика — RMSE(dTVT) < 8 футов, см. раздел 3 architecture.md.

В версии реализованы три рекомендации поверх исходного подхода с одной моделью
и остатком TVT:

  1. ПРЕДСКАЗЫВАТЬ dTVT, А НЕ TVT или остаток относительно базовой линии.
     Модель предсказывает построчное ИЗМЕНЕНИЕ TVT — `target_dTVT` из features.py.
     При инференсе абсолютная кривая TVT восстанавливается накопленной суммой
     дельт с привязкой к единственной точно известной точке: TVT_input в строке
     Prediction Start. Такая цель хорошо масштабирована и почти одинаково
     распределена между скважинами независимо от абсолютной глубины и качества
     короткой экстраполяции до PS. Этого свойства не было у прежней цели «остаток
     относительно потенциально плохой линейной базы»; диагностика val_report.csv
     показала, что несколько катастрофических скважин из-за этого доминировали в RMSE.

  2. ЗОНАЛЬНЫЙ БУСТИНГ. Скважины кластеризуются по положению (X, Y) с помощью
     ZoneRouter и KMeans по средней латеральной позиции. Для каждой зоны вместо
     одной глобальной модели месторождения обучается отдельный CatBoost. Характер
     GR и структурное поведение могут заметно различаться по районам, а глобальная
     модель усредняет эти различия. Зоны с малым числом скважин используют
     резервную глобальную модель, обученную на всех данных, поэтому маршрутизация
     не завершается скрытой ошибкой.

  3. ВОССТАНОВЛЕННАЯ СТРУКТУРА ФОРМАЦИЙ. В structural_model.py плотные колонки
     кровель ANCC/ASTNU/ASTNL/EGFDU/EGFDL/BUDA всех обучающих
     horizontal_well.csv объединяются в пространственную поверхность
     (X, Y) -> глубина кровли для каждой формации. Она запрашивается для любой
     обучающей или тестовой скважины, даже если у тестовой нет таких колонок,
     и даёт признаки структурного смещения с реальной межскважинной информацией
     о наклоне. Короткое собственное окно отдельной скважины до PS принципиально
     не может дать такой сигнал.

Сохранённые проектные решения, см. раздел 6 architecture.md:
  * CatBoost нативно обрабатывает NaN в числовых признаках. Некоторые инженерные
    признаки — TVT_gr_match, его уверенность и покрытие окна GR — равны NaN,
    когда в окне нет надёжного соответствия или покрытия GR. Кроме того,
    CatBoost устойчив на табличных данных такого размера при сравнительно
    небольшой настройке гиперпараметров.
  * Единицей разделения train/validation/test является скважина; GroupKFold
    предотвращает перенос строк одной скважины между частями, см. раздел 7.6
    architecture.md. Зональная CV дополнительно не позволяет скважине видеть
    отложенный фолд своей зоны, что соответствует маршрутизации новой скважины.

CLI:
    # необязательное, но рекомендуемое однократное обучение межскважинной структурной модели
    python model.py build-structure --data-dir ./train --output structural_model.pkl

    # Обучение на каталоге парных CSV горизонтальных и опорных скважин.
    # --model-out теперь является КАТАЛОГОМ: маршрутизатор зон, по одной модели
    # CatBoost на зону и резервная глобальная модель.
    python model.py train --data-dir ./train --model-out ./model_bundle \
        --structural-model structural_model.pkl --n-zones 6 \
        --report-out val_report.csv

    # Прогноз TVT для одной новой пары горизонтальной и опорной скважин.
    python model.py predict --horizontal W__horizontal_well.csv \
        --typewell W__typewell.csv --model ./model_bundle \
        --structural-model structural_model.pkl --output predictions.csv

    # Прогноз для всех пар в каталоге, например test/, и сборка готового submission.csv.
    python model.py predict-batch --data-dir ./test --model ./model_bundle \
        --structural-model structural_model.pkl --output-dir ./test_predictions \
        --submission-output ./submission.csv --sample-submission ./sample_submission.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from features import FeatureConfig, build_feature_table

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Колонки features.py, которые НЕЛЬЗЯ подавать модели: это цели, служебные
# колонки либо ANCC..BUDA / TVT / TVT_input, доступные только обучающим скважинам
# и отсутствующие при инференсе в реальном бурении, см. раздел 2.1 architecture.md.
TARGET_COLUMN = "target_dTVT"
GROUND_TRUTH_COLUMN = "target_TVT"

LEAKAGE_OR_UNUSABLE_COLUMNS = [
    "TVT", "TVT_input", "target_TVT", "target_TVT_residual", "target_dTVT",
    "ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA",
    "GR",  # исходный GR содержит NaN и заменён GR_filled + GR_is_missing
    "MD",  # абсолютный MD индивидуален; MD_from_PS обобщается между скважинами
    "row_index",  # используется только для id отправки, а не как настоящий признак
]

RMSE_TARGET_FT = 8.0
GLOBAL_ZONE_KEY = "global"


# ---------------------------------------------------------------------------
# Поиск и сборка данных
# ---------------------------------------------------------------------------

def discover_well_pairs(data_dir: str) -> Dict[str, Tuple[str, str]]:
    """Найти в каталоге пары `{well_id}__horizontal_well.csv` / `{well_id}__typewell.csv`.

    Возвращается {well_id: (путь_горизонтальной, путь_опорной)}.
    """
    pairs: Dict[str, Tuple[str, str]] = {}
    horizontal_files = sorted(glob.glob(os.path.join(data_dir, "*__horizontal_well.csv")))
    for h_path in horizontal_files:
        well_id = os.path.basename(h_path).replace("__horizontal_well.csv", "")
        t_path_candidates = glob.glob(os.path.join(data_dir, f"{well_id}__typewell*.csv"))
        if not t_path_candidates:
            logger.warning("Для %s не найден соответствующий файл опорной скважины; пропуск", well_id)
            continue
        pairs[well_id] = (h_path, t_path_candidates[0])
    if not pairs:
        raise FileNotFoundError(f"В каталоге {data_dir} не найдены пары горизонтальных/опорных скважин")
    return pairs


def build_dataset(
    pairs: Dict[str, Tuple[str, str]],
    config: Optional[FeatureConfig] = None,
    structural_model=None,
) -> pd.DataFrame:
    """Построить и объединить таблицы признаков всех скважин.

    Каждая строка отмечается well_id для корректной группировки частей и зон.
    """
    config = config or FeatureConfig()
    frames = []
    for well_id, (h_path, t_path) in pairs.items():
        try:
            feats = build_feature_table(h_path, t_path, config, structural_model=structural_model)
        except Exception as exc:  # noqa: BLE001 — продолжаем обработку остальных скважин
            logger.warning("Скважина %s пропущена: %s", well_id, exc)
            continue
        feats["well_id"] = well_id
        frames.append(feats)
    if not frames:
        raise RuntimeError("После построения признаков не осталось пригодных скважин")
    return pd.concat(frames, ignore_index=True)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = set(LEAKAGE_OR_UNUSABLE_COLUMNS) | {"well_id"}
    return [c for c in df.columns if c not in exclude]


def add_structural_features_to_dataset(
    dataset: pd.DataFrame,
    structural_model,
    exclude_own_well: bool = False,
) -> pd.DataFrame:
    """Добавить структурные признаки в уже построенный набор из нескольких скважин.

    ``build_feature_table`` возвращает каждую скважину начиная со строки PS,
    поэтому привязка структурной базы всегда находится в строке 0 её группы.
    Отдельное преобразование позволяет групповой CV переиспользовать дорогие
    признаки GR/траектории, строя новую структурную поверхность для каждого фолда.
    """
    from features import add_structural_baseline_feature
    from structural_model import add_structural_features

    frames = []
    for well_id, group in dataset.groupby("well_id", sort=False):
        original_index = group.index
        enriched = add_structural_features(
            group,
            structural_model,
            exclude_well_id=str(well_id) if exclude_own_well else None,
        )
        enriched = add_structural_baseline_feature(
            enriched, ps_idx=0, structural_model=structural_model
        )
        enriched.index = original_index
        frames.append(enriched)
    if not frames:
        raise RuntimeError("Нельзя добавить структурные признаки в пустой набор данных")
    return pd.concat(frames).sort_index()


def _fit_fold_structural_model(
    pairs: Dict[str, Tuple[str, str]],
    held_out_well_ids: Sequence[str],
    structural_config,
    label: str,
    fold: int,
    source_structural_model=None,
):
    """Обучить поверхность IDW без точек валидационных скважин."""
    from structural_model import StructuralModel

    held_out = set(held_out_well_ids)
    fit_paths = [h_path for well_id, (h_path, _) in pairs.items() if well_id not in held_out]
    if not fit_paths:
        raise RuntimeError(f"[{label}] фолд {fold + 1}: для структурной кросс-валидации не осталось скважин")
    logger.info(
        "[%s] фолд %d: структурная модель без утечки обучается на %d скважинах; отложено %d",
        label, fold + 1, len(fit_paths), len(held_out),
    )
    if source_structural_model is not None and source_structural_model.supports_well_exclusion:
        return source_structural_model.excluding_wells(held_out)
    return StructuralModel(config=structural_config).fit(fit_paths)


def _ensure_feature_schema(df: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Добавить колонки из NaN для формаций, отсутствующих в малом CV-фолде."""
    df = df.copy()
    for column in feature_columns:
        if column not in df.columns:
            df[column] = np.nan
    return df


# ---------------------------------------------------------------------------
# Метрика
# ---------------------------------------------------------------------------

def rmse_dtvt(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Рассчитать RMSE(dTVT) по определению из раздела 3 architecture.md.

    Несмотря на общее с целью модели имя, метрика всегда считается по
    АБСОЛЮТНЫМ значениям TVT, а не по построчному target_dTVT, используемому
    внутри как цель регрессии.
    """
    d = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(d**2)))


# ---------------------------------------------------------------------------
# Маршрутизация зон: рекомендация 2, зональный бустинг
# ---------------------------------------------------------------------------

class ZoneRouter:
    """Назначает скважине пространственную зону через KMeans по её (X, Y).

    Благодаря этому для каждой зоны можно обучить отдельную модель CatBoost.
    """

    def __init__(self, n_zones: int = 6, random_state: int = 42):
        self.n_zones = n_zones
        self.random_state = random_state
        self.kmeans: Optional[KMeans] = None

    def fit(self, well_locations: pd.DataFrame) -> "ZoneRouter":
        """`well_locations` должен содержать ['X', 'Y'] и по одной строке на скважину."""
        k = max(1, min(self.n_zones, len(well_locations)))
        if k != self.n_zones:
            logger.warning("Запрошено n_zones=%d, но доступно только %d скважин; используется %d зон",
                           self.n_zones, len(well_locations), k)
        self.n_zones = k
        self.kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        self.kmeans.fit(well_locations[["X", "Y"]].values)
        return self

    def assign(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.kmeans is None:
            raise RuntimeError("Перед assign() необходимо обучить ZoneRouter")
        xy = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
        return self.kmeans.predict(xy)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "ZoneRouter":
        with open(path, "rb") as f:
            return pickle.load(f)


def compute_well_locations(dataset: pd.DataFrame) -> pd.DataFrame:
    """Вернуть одну пару (X, Y) на well_id — среднюю латеральную позицию строк.

    Значение используется только для назначения пространственной зоны.
    """
    return dataset.groupby("well_id")[["X", "Y"]].mean().reset_index()


# ---------------------------------------------------------------------------
# Обёртка модели одной зоны
# ---------------------------------------------------------------------------

class WellboreTVTModel:
    """Тонкая обёртка одного CatBoostRegressor.

      * Обучается на `target_dTVT`, построчном изменении TVT.
      * При инференсе восстанавливает абсолютный TVT отдельной скважины
        накопленной суммой предсказанных дельт с привязкой к известному TVT_input
        в PS, затем ограничивает результат покрытием TVT опорной скважины.
    """

    def __init__(self, feature_columns: Sequence[str], catboost_params: Optional[dict] = None):
        self.feature_columns = list(feature_columns)
        default_params = dict(
            loss_function="RMSE",
            eval_metric="RMSE",
            iterations=4000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=6.0,
            random_seed=42,
            od_type="Iter",
            od_wait=150,
            verbose=False,
            allow_writing_files=False,
        )
        if catboost_params:
            default_params.update(catboost_params)
        self.model = CatBoostRegressor(**default_params)

    def fit(self, train_df: pd.DataFrame, eval_df: Optional[pd.DataFrame] = None) -> "WellboreTVTModel":
        train_pool = Pool(train_df[self.feature_columns], label=train_df[TARGET_COLUMN])
        eval_pool = None
        if eval_df is not None:
            eval_pool = Pool(eval_df[self.feature_columns], label=eval_df[TARGET_COLUMN])
        self.model.fit(train_pool, eval_set=eval_pool, use_best_model=eval_pool is not None)
        return self

    def best_iteration(self) -> Optional[int]:
        """Итерация ранней остановки из последнего fit() с eval_df.

        Возвращает None, если модель обучалась без него или od_type='Iter'
        не успел сработать.
        """
        try:
            it = self.model.get_best_iteration()
            return int(it) if it is not None else None
        except Exception:  # noqa: BLE001 — CatBoost выдаёт ошибку без eval-набора
            return None

    def predict_tvt(
        self,
        df: pd.DataFrame,
        clamp_margin_ft: float = 50.0,
        drift_dampening_halflife_ft: Optional[float] = None,
    ) -> np.ndarray:
        """Предсказать абсолютный TVT накопленной суммой dTVT для каждой скважины.

        Сумма привязывается к известному TVT_input в строке Prediction Start,
        после чего ограничивается покрытием TVT опорной скважины с заданным
        запасом. Это защищает от расходящегося интегрирования на длинном горизонте.

        `df` может содержать одну скважину без колонки 'well_id' или несколько
        объединённых скважин с обязательной 'well_id'. Привязка и накопленная
        сумма для каждой скважины вычисляются независимо.

        drift_dampening_halflife_ft — необязательный параметр, по умолчанию
        отключённый. У чистой суммы dTVT нет возвращающей силы: даже малое
        постоянное построчное смещение может линейно накопиться до 50–100+ футов,
        не достигнув широких границ опорной скважины. Диагностика val-report
        подтвердила этот шаблон: frac_clamped == 0.0 у всех скважин, включая
        худшие, а малое отношение max_abs_error/rmse указывает на устойчивый дрейф,
        а не локальную ошибку. Положительное значение смешивает накопленный прогноз
        с устойчивым ограниченным по наклону трендом `TVT_baseline` из
        compute_baseline_trend в features.py с весом
        2**(-MD_from_PS/halflife). Возле PS доминирует модель со свежими сигналами
        GR/траектории, вдали — более безопасная линейная база. Нужны колонки
        'TVT_baseline' и 'MD_from_PS', присутствующие после build_feature_table.
        Это проверяемый параметр, а не доказанное исправление: перед применением
        нужно сравнить объединённый RMSE и список худших скважин с ним и без него.
        """
        dtvt_pred = self.model.predict(df[self.feature_columns])
        work = df.copy()
        work["_dtvt_pred"] = dtvt_pred
        # Собственная дельта строки Prediction Start, то есть переход в горизонт
        # из последней калиброванной точки, не интегрируется: привязка уже её учитывает.
        work.loc[work["is_prediction_horizon"] == 0, "_dtvt_pred"] = 0.0

        group_col = "well_id" if "well_id" in work.columns else None
        if group_col:
            cum = work.groupby(group_col)["_dtvt_pred"].cumsum().values
            ps_rows = work[work["is_prediction_horizon"] == 0]
            anchor_by_well = ps_rows.groupby(group_col)["TVT_input"].first()
            anchor = work[group_col].map(anchor_by_well).values
            missing_anchor = pd.isna(anchor)
            if missing_anchor.any():
                # В этом срезе нет строки PS, чего обычно быть не должно.
                # В качестве резервной привязки используем базовый тренд.
                anchor[missing_anchor] = work.loc[missing_anchor, "TVT_baseline"].values
        else:
            cum = work["_dtvt_pred"].cumsum().values
            ps_rows = work[work["is_prediction_horizon"] == 0]
            anchor_val = ps_rows["TVT_input"].iloc[0] if len(ps_rows) else work["TVT_baseline"].iloc[0]
            anchor = np.full(len(work), anchor_val)

        raw_pred = anchor + cum

        if drift_dampening_halflife_ft and drift_dampening_halflife_ft > 0:
            if "TVT_baseline" in work.columns and "MD_from_PS" in work.columns:
                alpha = np.power(2.0, -work["MD_from_PS"].values / drift_dampening_halflife_ft)
                raw_pred = alpha * raw_pred + (1.0 - alpha) * work["TVT_baseline"].values
            else:
                logger.warning(
                    "Задан drift_dampening_halflife_ft, но в df нет 'TVT_baseline'/'MD_from_PS'; параметр пропущен"
                )

        if "typewell_TVT_min" in df.columns and "typewell_TVT_max" in df.columns:
            lo = df["typewell_TVT_min"].values - clamp_margin_ft
            hi = df["typewell_TVT_max"].values + clamp_margin_ft
            raw_pred = np.clip(raw_pred, lo, hi)
        return raw_pred

    def save(self, path: str) -> None:
        self.model.save_model(path)
        meta_path = _meta_path(path)
        with open(meta_path, "w") as f:
            json.dump({"feature_columns": self.feature_columns}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "WellboreTVTModel":
        meta_path = _meta_path(path)
        with open(meta_path) as f:
            meta = json.load(f)
        obj = cls(feature_columns=meta["feature_columns"])
        obj.model.load_model(path)
        return obj


def _meta_path(model_path: str) -> str:
    root, _ = os.path.splitext(model_path)
    return f"{root}.features.json"


# ---------------------------------------------------------------------------
# Комплект моделей: маршрутизатор, WellboreTVTModel каждой зоны и глобальный резерв
# ---------------------------------------------------------------------------

class ModelBundle:
    """Всё необходимое для перехода от признаков скважины к прогнозу TVT.

    Содержит необязательный ZoneRouter и словарь WellboreTVTModel по зонам.
    Обязательно включает резервную модель 'global' для зон с малым числом
    обучающих скважин и граничных случаев маршрутизации.
    """

    def __init__(self, zone_router: Optional[ZoneRouter] = None):
        self.zone_router = zone_router
        self.models: Dict[str, WellboreTVTModel] = {}

    def zone_for_well(self, x_mean: float, y_mean: float) -> str:
        if self.zone_router is None:
            return GLOBAL_ZONE_KEY
        zone_idx = int(self.zone_router.assign([x_mean], [y_mean])[0])
        zone_key = f"zone_{zone_idx}"
        return zone_key if zone_key in self.models else GLOBAL_ZONE_KEY

    def predict_tvt(
        self,
        df: pd.DataFrame,
        clamp_margin_ft: float = 50.0,
        drift_dampening_halflife_ft: Optional[float] = None,
    ) -> np.ndarray:
        """Направить каждую скважину `df` в модель зоны или глобальный резерв.

        `df` может содержать одну или несколько скважин; во втором случае
        обязательна колонка 'well_id'.
        """
        if GLOBAL_ZONE_KEY not in self.models:
            raise RuntimeError("В ModelBundle нет резервной модели 'global'; была ли она обучена?")

        if "well_id" not in df.columns:
            x_mean, y_mean = df["X"].mean(), df["Y"].mean()
            zone_key = self.zone_for_well(x_mean, y_mean)
            return self.models[zone_key].predict_tvt(
                df, clamp_margin_ft=clamp_margin_ft, drift_dampening_halflife_ft=drift_dampening_halflife_ft
            )

        preds = np.full(len(df), np.nan)
        for well_id, group in df.groupby("well_id"):
            x_mean, y_mean = group["X"].mean(), group["Y"].mean()
            zone_key = self.zone_for_well(x_mean, y_mean)
            preds[df["well_id"].values == well_id] = self.models[zone_key].predict_tvt(
                group, clamp_margin_ft=clamp_margin_ft, drift_dampening_halflife_ft=drift_dampening_halflife_ft
            )
        return preds

    def save(self, dir_path: str) -> None:
        os.makedirs(dir_path, exist_ok=True)
        if self.zone_router is not None:
            self.zone_router.save(os.path.join(dir_path, "zone_router.pkl"))
        for zone_key, model in self.models.items():
            model.save(os.path.join(dir_path, f"{zone_key}.cbm"))
        with open(os.path.join(dir_path, "bundle_meta.json"), "w") as f:
            json.dump({"zone_keys": list(self.models.keys()), "has_zone_router": self.zone_router is not None}, f)
        logger.info("Комплект из %d моделей сохранён в %s/", len(self.models), dir_path)

    @classmethod
    def load(cls, dir_path: str) -> "ModelBundle":
        with open(os.path.join(dir_path, "bundle_meta.json")) as f:
            meta = json.load(f)
        zone_router = None
        if meta["has_zone_router"]:
            zone_router = ZoneRouter.load(os.path.join(dir_path, "zone_router.pkl"))
        bundle = cls(zone_router=zone_router)
        for zone_key in meta["zone_keys"]:
            bundle.models[zone_key] = WellboreTVTModel.load(os.path.join(dir_path, f"{zone_key}.cbm"))
        return bundle


# ---------------------------------------------------------------------------
# Необязательная постобработка: сглаживание шумных поточечных прогнозов
# ---------------------------------------------------------------------------

def smooth_predictions(df: pd.DataFrame, pred_col: str, window_ft: int = 9) -> np.ndarray:
    """Слегка сгладить кривую TVT скользящей медианой, убирая дрожание точек.

    Предполагается шаг MD 1 фут, см. features.py.
    """
    return (
        pd.Series(df[pred_col].values)
        .rolling(window=window_ft, center=True, min_periods=1)
        .median()
        .values
    )


# ---------------------------------------------------------------------------
# Обучение и оценка
# ---------------------------------------------------------------------------

def _fit_and_evaluate_group(
    group_dataset: pd.DataFrame,
    feature_columns: List[str],
    n_splits: int,
    catboost_params: Optional[dict],
    label: str,
    drift_dampening_halflife_ft: Optional[float] = None,
    all_pairs: Optional[Dict[str, Tuple[str, str]]] = None,
    structural_config=None,
    source_structural_model=None,
) -> Tuple[WellboreTVTModel, np.ndarray, float]:
    """Выполнить GroupKFold CV внутри зоны или всего набора и итоговое переобучение.

    Возвращает итоговую модель, OOF-прогнозы TVT в порядке строк `group_dataset`
    и внутривыборочный обучающий RMSE(dTVT) итоговой модели на тех же скважинах.

    Если задан ``structural_config``, каждый фолд обучает новую структурную
    модель на всех доступных скважинах, КРОМЕ валидационных скважин этого фолда,
    и перестраивает только блок структурных признаков. Так кровли отложенной
    скважины не могут вернуться через глобальное IDW-дерево.

    Разрыв train-vs-OOF между train_rmse и объединённым RMSE oof_pred — стандартная
    диагностика переобучения. Если train_rmse зоны намного ниже OOF RMSE, модель
    запоминает данные вместо обобщения. Согласно открытому вопросу HANDOFF.md,
    это особенно вероятно в малых зонах при одинаковой глубине дерева 8.
    """
    well_ids = group_dataset["well_id"].values
    n_unique_wells = group_dataset["well_id"].nunique()
    oof_pred = np.full(len(group_dataset), np.nan)
    fold_best_iterations: List[int] = []

    if n_unique_wells < 2:
        logger.warning("[%s] Только %d скважин(а): CV пропущена, считаются лишь внутривыборочные метрики", label, n_unique_wells)
        model = WellboreTVTModel(feature_columns, catboost_params)
        model.fit(group_dataset)
        oof_pred = model.predict_tvt(group_dataset, drift_dampening_halflife_ft=drift_dampening_halflife_ft)
    else:
        k = max(2, min(n_splits, n_unique_wells))
        gkf = GroupKFold(n_splits=k)
        for fold, (train_idx, val_idx) in enumerate(gkf.split(group_dataset, groups=well_ids)):
            train_fold = group_dataset.iloc[train_idx]
            val_fold = group_dataset.iloc[val_idx]
            if structural_config is not None:
                if all_pairs is None:
                    raise ValueError("для структурной кросс-валидации требуется all_pairs")
                held_out_wells = val_fold["well_id"].unique().tolist()
                fold_structural_model = _fit_fold_structural_model(
                    all_pairs,
                    held_out_well_ids=held_out_wells,
                    structural_config=structural_config,
                    label=label,
                    fold=fold,
                    source_structural_model=source_structural_model,
                )
                # Начинаем с неструктурных колонок, чтобы значения поверхности,
                # построенной по полным данным, не сохранились в валидационном фолде.
                non_structural_columns = [
                    c for c in group_dataset.columns
                    if not c.startswith("struct_") and c != "TVT_structural_baseline"
                ]
                train_fold = add_structural_features_to_dataset(
                    train_fold[non_structural_columns], fold_structural_model
                )
                val_fold = add_structural_features_to_dataset(
                    val_fold[non_structural_columns], fold_structural_model
                )
                train_fold = _ensure_feature_schema(train_fold, feature_columns)
                val_fold = _ensure_feature_schema(val_fold, feature_columns)
                structural_depth_columns = [
                    c for c in feature_columns
                    if c.startswith("struct_") and c.endswith("_depth")
                ]
                if structural_depth_columns:
                    val_coverage = float(
                        val_fold[structural_depth_columns].notna().to_numpy().mean()
                    )
                    logger.info(
                        "[%s] фолд %d: покрытие структурных признаков валидации=%.1f%%",
                        label, fold + 1, 100.0 * val_coverage,
                    )
            fold_model = WellboreTVTModel(feature_columns, catboost_params)
            fold_model.fit(train_fold, eval_df=val_fold)
            oof_pred[val_idx] = fold_model.predict_tvt(
                val_fold, drift_dampening_halflife_ft=drift_dampening_halflife_ft
            )
            fold_rmse = rmse_dtvt(val_fold[GROUND_TRUTH_COLUMN].values, oof_pred[val_idx])
            best_it = fold_model.best_iteration()
            if best_it is not None:
                fold_best_iterations.append(best_it)
            logger.info("[%s] фолд %d/%d — скважины=%s — RMSE(dTVT)=%.2f фута — best_iteration=%s",
                        label, fold + 1, k, sorted(val_fold["well_id"].unique()), fold_rmse, best_it)

    # КРИТИЧНО: итоговая модель переобучается на всём group_dataset без eval_df,
    # поэтому ранняя остановка use_best_model не срабатывает. Без исправления
    # выполнялись бы все заданные `iterations`, по умолчанию 4000, независимо от
    # результатов ранней остановки CV. В результате модель в комплекте
    # переобучалась гораздо сильнее моделей фолдов, давших oof_pred. Ошибка
    # обнаружена диагностикой train_rmse: 1–5 футов на обучении против 12–20
    # футов OOF во всех зонах независимо от размера. Это системная проблема, а
    # не следствие малого числа примеров в зоне.
    #
    # Исправление: медиана best_iteration по CV-фолдам с настоящим отложенным
    # сигналом используется как ФИКСИРОВАННОЕ число итераций итогового обучения.
    # При этом используются 100% данных; eval_df больше не нужен, поскольку число
    # итераций уже определено, и данные не приходится повторно отдавать под остановку.
    final_params = dict(catboost_params) if catboost_params else {}
    if fold_best_iterations:
        median_best_it = int(np.median(fold_best_iterations))
        # od_wait уже может отодвигать момент принятия решения на `od_wait`
        # раундов после оптимума. CatBoost сообщает итерацию ДО этого плато,
        # поэтому двойного учёта нет; оставляем лишь малый запас на стандартное
        # поведение CatBoost, возвращающее лучшую замеченную итерацию.
        final_params["iterations"] = max(median_best_it, 50)
        logger.info(
            "[%s] итоговая модель: фиксировано iterations=%d (медиана best_iterations фолдов=%s); "
            "ранняя остановка при переобучении не нужна",
            label, final_params["iterations"], fold_best_iterations,
        )
    else:
        logger.warning(
            "[%s] best_iteration фолдов недоступна (одна скважина или CatBoost не вернул значение); "
            "итоговая модель использует заданное iterations=%s и может переобучиться",
            label, final_params.get("iterations", "default"),
        )

    final_model = WellboreTVTModel(feature_columns, final_params)
    final_model.fit(group_dataset)
    train_pred = final_model.predict_tvt(group_dataset, drift_dampening_halflife_ft=drift_dampening_halflife_ft)
    train_rmse = rmse_dtvt(group_dataset[GROUND_TRUTH_COLUMN].values, train_pred)
    return final_model, oof_pred, train_rmse


def train_and_evaluate(
    data_dir: str,
    model_out: str,
    report_out: Optional[str] = None,
    n_splits: int = 5,
    n_zones: int = 1,
    min_wells_per_zone: int = 15,
    config: Optional[FeatureConfig] = None,
    catboost_params: Optional[dict] = None,
    smoothing_window_ft: int = 9,
    structural_model_path: Optional[str] = None,
    drift_dampening_halflife_ft: Optional[float] = None,
) -> pd.DataFrame:
    """Выполнить групповую по well_id CV с необязательным делением на зоны.

    Затем итоговые модели обучаются на всех скважинах. ModelBundle сохраняется
    в каталог `model_out`, возвращается валидационный отчёт по скважинам и
    выводится общий RMSE(dTVT) относительно цели 8 футов из architecture.md.
    """
    structural_model = None
    effective_catboost_params = {
        "loss_function": "RMSE", "eval_metric": "RMSE", "iterations": 4000,
        "learning_rate": 0.03, "depth": 8, "l2_leaf_reg": 6.0,
        "random_seed": 42, "od_type": "Iter", "od_wait": 150,
    }
    if catboost_params:
        effective_catboost_params.update(catboost_params)
    logger.info("Параметры CatBoost для запуска: %s", effective_catboost_params)
    logger.info("drift_dampening_halflife_ft: %s", drift_dampening_halflife_ft or "отключён (чистая накопленная сумма)")
    structural_config = None
    if structural_model_path:
        from structural_model import StructuralModel
        structural_model = StructuralModel.load(structural_model_path)
        structural_config = structural_model.config
        logger.info("Из %s загружена структурная модель (%d формаций)",
                    structural_model_path, len(structural_model.formations))
        logger.info(
            "Структурный OOF-режим: кросс-валидация включена; каждая валидационная скважина исключена из IDW-поверхности фолда"
        )

    pairs = discover_well_pairs(data_dir)
    logger.info("Найдено %d пар горизонтальных/опорных скважин", len(pairs))
    # Дорогие неструктурные признаки вычисляются один раз. Структурная модель
    # полных данных используется только для итогового обучения и рабочего
    # комплекта; OOF-фолды заменяют её колонки локальными поверхностями без утечки.
    dataset = build_dataset(pairs, config, structural_model=None)
    if structural_model is not None:
        dataset = add_structural_features_to_dataset(dataset, structural_model)
    feature_columns = get_feature_columns(dataset)
    logger.info("Используется %d колонок признаков: %s", len(feature_columns), feature_columns)

    zone_router = None
    zone_of_well: Dict[str, str] = {}
    if n_zones and n_zones > 1:
        well_locations = compute_well_locations(dataset)
        zone_router = ZoneRouter(n_zones=n_zones).fit(well_locations)
        zone_ids = zone_router.assign(well_locations["X"].values, well_locations["Y"].values)
        for well_id, zone_idx in zip(well_locations["well_id"], zone_ids):
            zone_of_well[well_id] = f"zone_{zone_idx}"
        zone_counts = pd.Series(zone_of_well).value_counts()
        logger.info("Распределение по зонам (скважин в каждой зоне):\n%s", zone_counts.to_string())
    else:
        zone_of_well = {w: GLOBAL_ZONE_KEY for w in dataset["well_id"].unique()}

    dataset["zone_id"] = dataset["well_id"].map(zone_of_well)

    bundle = ModelBundle(zone_router=zone_router)
    dataset["TVT_pred_raw"] = np.nan
    all_importances = []
    # По строке на каждую обученную модель: глобальную и каждую нерезервную зону.
    # Это позволяет сравнить внутривыборочный RMSE с объединённым OOF RMSE зоны
    # и выявить переобучение. В открытых вопросах 3/4 HANDOFF.md главный
    # подозреваемый — малые зоны и ненастроенный CatBoost глубины 8.
    train_vs_oof_rows = []

    # Глобальная резервная модель всегда обучается на ВСЕХ скважинах. Она нужна
    # зонам с малым числом скважин и остаётся единственной при n_zones <= 1.
    global_model, global_oof, global_train_rmse = _fit_and_evaluate_group(
        dataset, feature_columns, n_splits, catboost_params, label=GLOBAL_ZONE_KEY,
        drift_dampening_halflife_ft=drift_dampening_halflife_ft,
        all_pairs=pairs,
        structural_config=structural_config,
        source_structural_model=structural_model,
    )
    bundle.models[GLOBAL_ZONE_KEY] = global_model
    dataset["TVT_pred_raw"] = global_oof
    all_importances.append((GLOBAL_ZONE_KEY, global_model.model.get_feature_importance(prettified=True)))
    train_vs_oof_rows.append({
        "zone_id": GLOBAL_ZONE_KEY,
        "n_wells": dataset["well_id"].nunique(),
        "n_rows": len(dataset),
        "train_rmse": global_train_rmse,
        "oof_rmse_pooled": rmse_dtvt(dataset[GROUND_TRUTH_COLUMN].values, global_oof),
    })

    if zone_router is not None:
        for zone_key in sorted(dataset["zone_id"].unique()):
            if zone_key == GLOBAL_ZONE_KEY:
                continue
            zone_mask = dataset["zone_id"] == zone_key
            n_wells_in_zone = dataset.loc[zone_mask, "well_id"].nunique()
            if n_wells_in_zone < min_wells_per_zone:
                logger.info("В %s только %d скважин(а) (< min_wells_per_zone=%d); используется глобальный резерв",
                            zone_key, n_wells_in_zone, min_wells_per_zone)
                continue
            zone_dataset = dataset.loc[zone_mask].reset_index(drop=True)
            zone_model, zone_oof, zone_train_rmse = _fit_and_evaluate_group(
                zone_dataset, feature_columns, n_splits, catboost_params, label=zone_key,
                drift_dampening_halflife_ft=drift_dampening_halflife_ft,
                all_pairs=pairs,
                structural_config=structural_config,
                source_structural_model=structural_model,
            )
            bundle.models[zone_key] = zone_model
            dataset.loc[zone_mask, "TVT_pred_raw"] = zone_oof
            all_importances.append((zone_key, zone_model.model.get_feature_importance(prettified=True)))
            zone_oof_pooled = rmse_dtvt(zone_dataset[GROUND_TRUTH_COLUMN].values, zone_oof)
            train_vs_oof_rows.append({
                "zone_id": zone_key,
                "n_wells": n_wells_in_zone,
                "n_rows": int(zone_mask.sum()),
                "train_rmse": zone_train_rmse,
                "oof_rmse_pooled": zone_oof_pooled,
            })
            gap = zone_oof_pooled - zone_train_rmse
            logger.info(
                "[%s] train RMSE=%.2f фута | OOF RMSE=%.2f фута | разрыв=%.2f фута%s",
                zone_key, zone_train_rmse, zone_oof_pooled, gap,
                "  <-- большой разрыв train/OOF, вероятно переобучение" if gap > 5.0 else "",
            )

    dataset["TVT_pred_smoothed"] = np.nan
    for well_id, grp in dataset.groupby("well_id"):
        smoothed = smooth_predictions(grp, "TVT_pred_raw", smoothing_window_ft)
        dataset.loc[grp.index, "TVT_pred_smoothed"] = smoothed

    overall_rmse_raw = rmse_dtvt(dataset[GROUND_TRUTH_COLUMN].values, dataset["TVT_pred_raw"].values)
    overall_rmse_smoothed = rmse_dtvt(dataset[GROUND_TRUTH_COLUMN].values, dataset["TVT_pred_smoothed"].values)
    logger.info("Общий OOF RMSE(dTVT), исходные прогнозы:     %.2f фута", overall_rmse_raw)
    logger.info("Общий OOF RMSE(dTVT), сглаженные прогнозы: %.2f фута", overall_rmse_smoothed)
    target_met = min(overall_rmse_raw, overall_rmse_smoothed) < RMSE_TARGET_FT
    logger.info(
        "Цель RMSE < %.1f фута: %s",
        RMSE_TARGET_FT,
        "ДОСТИГНУТА" if target_met else "НЕ ДОСТИГНУТА (нужно больше/лучше обучающих скважин или настройка признаков)",
    )

    structural_depth_columns = [
        c for c in dataset.columns
        if c.startswith("struct_") and c.endswith("_depth")
    ]
    per_well_report = (
        dataset.groupby("well_id")
        .apply(lambda g: pd.Series({
            "zone_id": g["zone_id"].iloc[0],
            "n_rows": len(g),
            "rmse_raw": rmse_dtvt(g[GROUND_TRUTH_COLUMN].values, g["TVT_pred_raw"].values),
            "rmse_smoothed": rmse_dtvt(g[GROUND_TRUTH_COLUMN].values, g["TVT_pred_smoothed"].values),
            "max_abs_error_raw": float(np.abs(g[GROUND_TRUTH_COLUMN].values - g["TVT_pred_raw"].values).max()),
            # Доля исходных прогнозов скважины в пределах 0,5 фута от границы
            # ограничения typewell_TVT_min/max ± 50 футов, см.
            # WellboreTVTModel.predict_tvt. Большое значение означает, что модель
            # стремилась выйти за покрытие TVT опорной скважины и была ограничена.
            # Тогда ошибку определяет само ограничение, а не качество модели.
            # Проектирование признаков и настройка гиперпараметров такую скважину
            # не исправят: нужен больший запас либо, что вероятнее, истинная
            # геология лежит вне диапазона опорной и требует отдельного анализа.
            "frac_clamped": float((
                (g["TVT_pred_raw"].values <= g["typewell_TVT_min"].values - 50.0 + 0.5)
                | (g["TVT_pred_raw"].values >= g["typewell_TVT_max"].values + 50.0 - 0.5)
            ).mean()),
            # Покрытие структурной модели полных данных leave-one-well-out,
            # использованной для итогового рабочего CatBoost. Локальное покрытие
            # валидации по фолдам также выводится в журнал обучения.
            "structural_coverage": (
                float(g[structural_depth_columns].notna().to_numpy().mean())
                if structural_depth_columns else float("nan")
            ),
        }))
        .reset_index()
    )
    if report_out:
        per_well_report.to_csv(report_out, index=False)
        logger.info("Валидационный отчёт по скважинам сохранён в %s", report_out)
        importance_path = os.path.splitext(report_out)[0] + "_feature_importance.csv"
        pd.concat(
            [imp.assign(model=key) for key, imp in all_importances], ignore_index=True
        ).to_csv(importance_path, index=False)
        logger.info("Важности признаков по моделям сохранены в %s", importance_path)

        zone_summary_path = os.path.splitext(report_out)[0] + "_zone_summary.csv"
        zone_summary = pd.DataFrame(train_vs_oof_rows)
        zone_summary["train_oof_gap"] = zone_summary["oof_rmse_pooled"] - zone_summary["train_rmse"]
        zone_summary = zone_summary.sort_values("train_oof_gap", ascending=False).reset_index(drop=True)
        zone_summary.to_csv(zone_summary_path, index=False)
        logger.info("Сводка train-vs-OOF по зонам сохранена в %s", zone_summary_path)

    bundle.save(model_out)
    return per_well_report


# ---------------------------------------------------------------------------
# Инференс
# ---------------------------------------------------------------------------

def predict_single_well(
    horizontal_csv: str,
    typewell_csv: str,
    model_path: str,
    output_csv: str,
    config: Optional[FeatureConfig] = None,
    smoothing_window_ft: int = 9,
    structural_model_path: Optional[str] = None,
    drift_dampening_halflife_ft: Optional[float] = None,
) -> pd.DataFrame:
    """Применить обученный комплект к одной новой горизонтальной/опорной паре.

    Записать CSV с MD, TVT_pred и TVT_pred_smoothed, а при наличии истинной
    разметки, например в офлайн-валидации, также TVT_true и RMSE.
    """
    config = config or FeatureConfig()
    structural_model = None
    if structural_model_path:
        from structural_model import StructuralModel
        structural_model = StructuralModel.load(structural_model_path)

    feats = build_feature_table(horizontal_csv, typewell_csv, config, structural_model=structural_model)
    bundle = ModelBundle.load(model_path)

    global_model = bundle.models[GLOBAL_ZONE_KEY]
    missing = set(global_model.feature_columns) - set(feats.columns)
    if missing:
        raise ValueError(f"В таблице признаков нет ожидаемых моделью колонок: {missing}")

    feats["TVT_pred"] = bundle.predict_tvt(feats, drift_dampening_halflife_ft=drift_dampening_halflife_ft)
    feats["TVT_pred_smoothed"] = smooth_predictions(feats, "TVT_pred", smoothing_window_ft)

    out_cols = ["MD", "MD_from_PS", "row_index", "is_prediction_horizon", "TVT_pred", "TVT_pred_smoothed"]
    if GROUND_TRUTH_COLUMN in feats.columns and feats[GROUND_TRUTH_COLUMN].notna().any():
        feats["TVT_true"] = feats[GROUND_TRUTH_COLUMN]
        out_cols.append("TVT_true")
        rmse = rmse_dtvt(feats["TVT_true"].values, feats["TVT_pred_smoothed"].values)
        logger.info("RMSE(dTVT) относительно разметки этой скважины: %.2f фута", rmse)

    feats[out_cols].to_csv(output_csv, index=False)
    logger.info("Прогнозы сохранены в %s", output_csv)
    return feats[out_cols]


def predict_batch(
    data_dir: str,
    model_path: str,
    output_dir: str,
    config: Optional[FeatureConfig] = None,
    smoothing_window_ft: int = 9,
    combined_output: Optional[str] = None,
    submission_output: Optional[str] = None,
    sample_submission_path: Optional[str] = None,
    submission_value_col: str = "TVT_pred_smoothed",
    structural_model_path: Optional[str] = None,
    drift_dampening_halflife_ft: Optional[float] = None,
) -> pd.DataFrame:
    """Применить комплект ко всем найденным в каталоге парам скважин.

    Для каждой скважины, например из каталога `test`, в `output_dir` записывается
    отдельный CSV. Если истинного TVT нет, как обычно в скрытом тесте, RMSE не
    вычисляется.

    Для удобства возвращаются объединённые прогнозы с колонкой well_id. Также
    их можно сохранить как:
      * единый диагностический CSV через `combined_output` со всеми колонками
        признаков, полезный при отладке;
      * готовый к отправке CSV через `submission_output` с колонками id и tvt,
        необязательно проверенный и переупорядоченный по `sample_submission_path`.
    """
    pairs = discover_well_pairs(data_dir)
    logger.info("В %s найдено %d пар горизонтальных/опорных скважин", data_dir, len(pairs))
    os.makedirs(output_dir, exist_ok=True)

    all_frames = []
    for well_id, (h_path, t_path) in pairs.items():
        out_path = os.path.join(output_dir, f"{well_id}__predictions.csv")
        try:
            preds = predict_single_well(
                horizontal_csv=h_path,
                typewell_csv=t_path,
                model_path=model_path,
                output_csv=out_path,
                config=config,
                smoothing_window_ft=smoothing_window_ft,
                structural_model_path=structural_model_path,
                drift_dampening_halflife_ft=drift_dampening_halflife_ft,
            )
        except Exception as exc:  # noqa: BLE001 — продолжаем обработку остальных скважин
            logger.error("Не удалось получить прогноз скважины %s: %s", well_id, exc)
            continue
        preds = preds.copy()
        preds["well_id"] = well_id
        all_frames.append(preds)

    if not all_frames:
        raise RuntimeError("Не удалось успешно предсказать ни одну скважину")

    combined = pd.concat(all_frames, ignore_index=True)
    if combined_output:
        combined.to_csv(combined_output, index=False)
        logger.info("Объединённые прогнозы для %d скважин сохранены в %s", len(pairs), combined_output)

    if submission_output:
        submission = build_submission(combined, value_col=submission_value_col)
        if sample_submission_path:
            submission = validate_submission(submission, sample_submission_path)
        submission.to_csv(submission_output, index=False)
        logger.info("Файл отправки (%d строк) сохранён в %s", len(submission), submission_output)

    return combined


def build_submission(
    predictions: pd.DataFrame,
    value_col: str = "TVT_pred_smoothed",
) -> pd.DataFrame:
    """Преобразовать объединённые прогнозы в формат конкурсной отправки.

    Результат содержит две колонки: `id` (= "{well_id}_{row_index}") и `tvt`.
    Сама строка Prediction Start с is_prediction_horizon == 0 исключается, как
    в sample_submission.csv, где идентификаторы начинаются с ps_idx + 1.
    """
    horizon = predictions[predictions["is_prediction_horizon"] == 1].copy()
    horizon["id"] = horizon["well_id"].astype(str) + "_" + horizon["row_index"].astype(int).astype(str)
    horizon["tvt"] = horizon[value_col]
    return horizon[["id", "tvt"]].reset_index(drop=True)


def validate_submission(submission: pd.DataFrame, sample_submission_path: str) -> pd.DataFrame:
    """Сравнить собранную отправку с sample_submission.csv.

    Сообщить о пропущенных/лишних id и точно восстановить порядок id образца,
    требуемый большинством конкурсных проверок. Пропущенные id превращаются в
    NaN выровненного результата и записываются как предупреждение; перед отправкой
    их необходимо исследовать.
    """
    sample = pd.read_csv(sample_submission_path)
    sample_ids = sample["id"]

    built_ids = set(submission["id"])
    missing = sample_ids[~sample_ids.isin(built_ids)]
    extra = submission.loc[~submission["id"].isin(set(sample_ids)), "id"]

    if len(missing) > 0:
        logger.warning(
            "%d id из %s ОТСУТСТВУЮТ в собранной отправке (показано до 5): %s",
            len(missing), sample_submission_path, missing.head(5).tolist(),
        )
    if len(extra) > 0:
        logger.warning(
            "%d id из собранной отправки ОТСУТСТВУЮТ в %s (показано до 5): %s",
            len(extra), sample_submission_path, extra.head(5).tolist(),
        )
    if len(missing) == 0 and len(extra) == 0:
        logger.info("Идентификаторы отправки точно совпадают с sample_submission.csv (%d строк).", len(sample))

    aligned = sample[["id"]].merge(submission, on="id", how="left")
    return aligned


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_struct = sub.add_parser("build-structure", help="обучить межскважинную модель кровель формаций")
    p_struct.add_argument("--data-dir", required=True, help="каталог обучающих скважин с колонками ANCC..BUDA")
    p_struct.add_argument("--output", required=True, help="путь для сохранения обученной структурной модели .pkl")

    p_train = sub.add_parser("train", help="обучить модель с групповой кросс-валидацией на каталоге скважин")
    p_train.add_argument("--data-dir", required=True, help="каталог пар *__horizontal_well.csv / *__typewell.csv")
    p_train.add_argument("--model-out", required=True, help="каталог для сохранения комплекта моделей")
    p_train.add_argument("--report-out", default=None, help="необязательный путь к CSV валидационного отчёта по скважинам")
    p_train.add_argument("--n-splits", type=int, default=5, help="число частей GroupKFold по well_id в каждой зоне")
    p_train.add_argument("--n-zones", type=int, default=1, help="число пространственных зон; 1 — единая глобальная модель")
    p_train.add_argument("--min-wells-per-zone", type=int, default=15, help="зоны с меньшим числом скважин используют глобальную модель")
    p_train.add_argument(
        "--structural-model",
        default=None,
        help=(
            "Путь к structural_model.pkl полных данных для итоговой модели. "
            "OOF-валидация автоматически перестраивает IDW-поверхности без утечки по фолдам."
        ),
    )
    p_train.add_argument("--smoothing-window-ft", type=int, default=9)
    p_train.add_argument("--enable-gr-matching", action="store_true", default=False,
                          help="включить дорогой блок сопоставления формы GR; по умолчанию отключён")
    # Раньше гиперпараметры CatBoost были жёстко заданы внутри WellboreTVTModel
    # и не переопределялись через CLI. train_and_evaluate() принимала
    # catboost_params, но обработчик CLI их не передавал, поэтому изменения вне
    # тела класса не действовали. Значения ниже точно совпадают с прежними;
    # отсутствие флагов воспроизводит старое поведение.
    p_train.add_argument("--depth", type=int, default=8, help="глубина деревьев CatBoost")
    p_train.add_argument("--l2-leaf-reg", type=float, default=6.0, help="L2-регуляризация CatBoost")
    p_train.add_argument("--learning-rate", type=float, default=0.03, help="темп обучения CatBoost")
    p_train.add_argument("--iterations", type=int, default=4000,
                          help="максимум итераций на CV-фолд; ранняя остановка --od-wait задаёт фактическое "
                               "число, итоговое обучение использует медиану best_iteration фолдов, см. "
                               "_fit_and_evaluate_group)")
    p_train.add_argument("--od-wait", type=int, default=150, help="терпение ранней остановки CatBoost в раундах")
    p_train.add_argument("--loss-function", default="RMSE", choices=["RMSE", "MAE", "Huber"],
                          help="функция потерь; RMSE оптимизирует квадрат ошибки, но может переобучаться на "
                               "нескольких шумных выбросных скважинах. Huber или MAE стоит проверить, если "
                               "регуляризация --depth/--l2-leaf-reg почти не меняет общий RMSE. eval_metric "
                               "остаётся RMSE, поэтому ранняя остановка и отчёты сопоставимы между запусками.")
    p_train.add_argument("--huber-delta", type=float, default=5.0,
                          help="дельта Huber: остаток dTVT в футах, где квадратичная потеря становится линейной")
    p_train.add_argument("--drift-dampening-halflife-ft", type=float, default=None,
                          help="ЭКСПЕРИМЕНТАЛЬНО, по умолчанию отключено. Смешивает cumsum(dTVT) с устойчивым "
                               "TVT_baseline с весом 2**(-MD_from_PS/halflife), противодействуя дрейфу на "
                               "длинном горизонте. Проверьте 2000–5000 и сравните общий RMSE и худшие скважины.")

    p_predict = sub.add_parser("predict", help="предсказать TVT одной новой пары скважин")
    p_predict.add_argument("--horizontal", required=True)
    p_predict.add_argument("--typewell", required=True)
    p_predict.add_argument("--model", required=True, help="путь к каталогу обученного комплекта моделей")
    p_predict.add_argument("--output", required=True)
    p_predict.add_argument("--structural-model", default=None, help="необязательный путь к structural_model.pkl, совпадающей с обучением")
    p_predict.add_argument("--smoothing-window-ft", type=int, default=9)
    p_predict.add_argument("--enable-gr-matching", action="store_true", default=False,
                            help="должно совпадать с обучением, иначе схема признаков не совпадёт")
    p_predict.add_argument("--drift-dampening-halflife-ft", type=float, default=None,
                            help="для согласованного поведения должно совпадать с обучением")

    p_predict_batch = sub.add_parser("predict-batch", help="предсказать TVT всех пар скважин в каталоге, например test")
    p_predict_batch.add_argument("--data-dir", required=True, help="каталог пар *__horizontal_well.csv / *__typewell.csv")
    p_predict_batch.add_argument("--model", required=True, help="путь к каталогу обученного комплекта моделей")
    p_predict_batch.add_argument("--output-dir", required=True, help="каталог отдельных CSV-прогнозов по скважинам")
    p_predict_batch.add_argument("--combined-output", default=None, help="необязательный путь к объединённому диагностическому CSV")
    p_predict_batch.add_argument("--submission-output", default=None, help="необязательный путь к готовому CSV отправки с id и tvt")
    p_predict_batch.add_argument("--sample-submission", default=None, help="необязательный sample_submission.csv для проверки и сортировки")
    p_predict_batch.add_argument("--structural-model", default=None, help="необязательный путь к structural_model.pkl, совпадающей с обучением")
    p_predict_batch.add_argument("--smoothing-window-ft", type=int, default=9)
    p_predict_batch.add_argument("--enable-gr-matching", action="store_true", default=False,
                                  help="должно совпадать с обучением, иначе схема признаков не совпадёт")
    p_predict_batch.add_argument("--drift-dampening-halflife-ft", type=float, default=None,
                                  help="для согласованного поведения должно совпадать с обучением")

    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    if args.command == "build-structure":
        from structural_model import fit_structural_model_from_dir
        m = fit_structural_model_from_dir(args.data_dir)
        m.save(args.output)
    elif args.command == "train":
        loss_function = f"Huber:delta={args.huber_delta}" if args.loss_function == "Huber" else args.loss_function
        train_and_evaluate(
            data_dir=args.data_dir,
            model_out=args.model_out,
            report_out=args.report_out,
            n_splits=args.n_splits,
            n_zones=args.n_zones,
            min_wells_per_zone=args.min_wells_per_zone,
            structural_model_path=args.structural_model,
            smoothing_window_ft=args.smoothing_window_ft,
            config=FeatureConfig(enable_gr_matching=args.enable_gr_matching),
            drift_dampening_halflife_ft=args.drift_dampening_halflife_ft,
            catboost_params={
                "depth": args.depth,
                "l2_leaf_reg": args.l2_leaf_reg,
                "learning_rate": args.learning_rate,
                "iterations": args.iterations,
                "od_wait": args.od_wait,
                "loss_function": loss_function,
                "eval_metric": "RMSE",
            },
        )
    elif args.command == "predict":
        predict_single_well(
            horizontal_csv=args.horizontal,
            typewell_csv=args.typewell,
            model_path=args.model,
            output_csv=args.output,
            structural_model_path=args.structural_model,
            smoothing_window_ft=args.smoothing_window_ft,
            config=FeatureConfig(enable_gr_matching=args.enable_gr_matching),
            drift_dampening_halflife_ft=args.drift_dampening_halflife_ft,
        )
    elif args.command == "predict-batch":
        predict_batch(
            data_dir=args.data_dir,
            model_path=args.model,
            output_dir=args.output_dir,
            combined_output=args.combined_output,
            submission_output=args.submission_output,
            sample_submission_path=args.sample_submission,
            structural_model_path=args.structural_model,
            smoothing_window_ft=args.smoothing_window_ft,
            config=FeatureConfig(enable_gr_matching=args.enable_gr_matching),
            drift_dampening_halflife_ft=args.drift_dampening_halflife_ft,
        )


if __name__ == "__main__":
    main()
