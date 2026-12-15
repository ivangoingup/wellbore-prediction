"""
features.py — построение признаков для задачи прогноза геологии скважины (TVT).

По CSV одной горизонтальной скважины и соответствующей опорной вертикальной
скважины модуль строит таблицу признаков для каждой строки после точки
Prediction Start (PS) согласно подходу из разделов 6–7 architecture.md:

  1. Очищает значения гамма-каротажа (GR) и отмечает пропуски.
  2. Извлекает признаки траектории, включая наклон самого ствола.
  3. Оценивает устойчивый локальный базовый тренд TVT по калибровочному участку
     до PS и экстраполирует его за PS.
  4. Сопоставляет локальную форму GR горизонтальной скважины с кривой GR
     опорной скважины: оконное сопоставление формы, облегчённый вариант DTW,
     с полосой поиска, расширяющейся по мере удаления от PS. Результат —
     согласованный по GR кандидат TVT и оценка уверенности.
  5. Добавляет скользящие статистики GR как контекстные признаки.
  6. При необходимости присоединяет межскважинные структурные признаки из
     заранее обученной `StructuralModel`: интерполированную глубину каждой
     именованной кровли в координатах (X, Y) и смещение Z относительно этих
     поверхностей. Сигнал «восстановить структуру формации» поступает из сотен
     других скважин и содержит сведения о наклоне, недоступные по короткому
     собственному окну скважины до PS.
  7. Объединяет всё в одну таблицу. Основная цель обучения — `target_dTVT`,
     построчное изменение TVT; причины такого выбора вместо абсолютного TVT или
     остатка от базовой линии приведены в docstring файла model.py.
     `target_TVT` и `target_TVT_residual` сохраняются для диагностики.

Использование через CLI:
    python features.py \
        --horizontal 0a57a29c__horizontal_well.csv \
        --typewell   0a57a29c__typewell.csv \
        --output     0a57a29c__features.csv

Использование как библиотеки:
    from features import build_feature_table, FeatureConfig
    features_df = build_feature_table(horizontal_csv_path, typewell_csv_path)

    # с межскважинными структурными признаками:
    from structural_model import StructuralModel
    struct = StructuralModel.load("structural_model.pkl")
    features_df = build_feature_table(horizontal_csv_path, typewell_csv_path, structural_model=struct)
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

GEOLOGY_LAYERS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
ABOVE_TOP_LABEL = "ABOVE_TOP"


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

@dataclass
class FeatureConfig:
    """Настраиваемые параметры конвейера признаков. Все расстояния указаны в футах."""

    # Сопоставление формы GR: горизонтальное окно с кривой опорной скважины.
    #
    # ОТКЛЮЧЕНО ПО УМОЛЧАНИЮ после диагностики 773 скважин. Реальные данные
    # важности признаков показали, что всё семейство TVT_gr_match* / confidence /
    # GR_window_valid_fraction даёт лишь около 2–7% суммарной важности. Это
    # самые слабые признаки модели: 2,36% в глобальной модели и не более 6,98%
    # в лучшей зоне zone_1. При этом этап значительно дороже остальных:
    # около 3 секунд на скважину и O(n_rows × n_candidates) для жадного оконного
    # поиска кросс-корреляции. Это не настоящий DTW, поскольку между соседними
    # точками нет ограничения монотонности. Отключение существенно ускоряет
    # обучение при пренебрежимо малом ожидаемом изменении RMSE. Установите True,
    # чтобы воспроизвести прежнее поведение или повторить прямое сравнение.
    enable_gr_matching: bool = False
    match_window_ft: float = 20.0      # половина длины локального окна GR для сопоставления
    search_radius_ft: float = 40.0     # радиус поиска соответствия от базового TVT
    match_step_ft: float = 0.5         # шаг между центрами кандидатов
    min_valid_fraction: float = 0.3    # минимальная доля непустых отсчётов GR в окне
    confidence_update_threshold: float = 0.5  # минимальная корреляция для доверия и новой привязки
    search_radius_growth_per_ft: float = 0.02  # расширение полосы с ростом MD_from_PS
    max_search_radius_ft: float = 300.0        # жёсткий предел полосы для скорости и устойчивости

    # Базовый тренд TVT, обучаемый на калибровочном участке перед PS.
    baseline_fit_window_ft: float = 150.0
    baseline_slope_segment_ft: float = 20.0    # длина подокна для устойчивой медианной оценки наклона
    max_abs_baseline_slope: float = 0.5        # физически разумный предел экстраполируемого наклона

    # Скользящие статистики GR.
    rolling_windows_ft: Tuple[float, ...] = (10.0, 30.0, 60.0)

    # Многомасштабные тренды наклона траектории: dZ/dMD и другие производные,
    # усреднённые по окнам задержки указанной длины в дополнение к исходной
    # производной на шаге 1 фут. Диагностика важности на реальных 773 обучающих
    # скважинах показала, что исходный dZ_dMD — локальный наклон ствола — с
    # большим отрывом является сильнейшим отдельным предиктором dTVT: около 25%
    # общей важности, тогда как все признаки траектории дают около 62%. Это
    # физически обосновано: бурильщик активно управляет стволом вдоль структуры
    # коллектора. Производная на разрешении 1 фут действительно шумна и изменчива;
    # дело не только в шуме измерений, локальный наклон сильно меняется на коротких
    # участках. Усреднение того же сигнала по нескольким длинным окнам позволяет
    # модели видеть и текущее положение инструмента, и долгосрочный тренд структуры.
    trajectory_trend_windows_ft: Tuple[float, ...] = (10.0, 30.0, 60.0, 150.0, 300.0)

    # Интерполяция GR.
    gr_interp_limit_direction: str = "both"


# ---------------------------------------------------------------------------
# 1. Ввод-вывод
# ---------------------------------------------------------------------------

def load_horizontal_well(path: str) -> pd.DataFrame:
    """Загрузить файл `*_horizontal_well.csv` и отсортировать строки по MD."""
    df = pd.read_csv(path)
    required = {"MD", "X", "Y", "Z", "GR", "TVT_input"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"в файле горизонтальной скважины нет колонок: {sorted(missing)}")
    if "TVT" not in df.columns:
        # В тестовых скважинах нет истинного TVT — именно его нужно предсказать.
        # Добавляем колонку из NaN, чтобы все последующие функции, читающие
        # df["TVT"], работали без изменений. В target_TVT и target_TVT_residual
        # получатся NaN, которые predict_single_well() уже трактует как отсутствие разметки.
        df["TVT"] = np.nan
    df = df.sort_values("MD").reset_index(drop=True)
    # Позиция строки в отсортированном по MD файле. Именно этот индекс используется
    # в формате отправки: id = "{well_id}_{row_index}".
    df["row_index"] = df.index
    return df


def load_typewell(path: str) -> pd.DataFrame:
    """Загрузить файл `*_typewell.csv` и отсортировать строки по TVT."""
    df = pd.read_csv(path)
    required = {"TVT", "GR"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"в файле опорной скважины нет колонок: {sorted(missing)}")
    df = df.sort_values("TVT").reset_index(drop=True)
    return df


def find_prediction_start(df: pd.DataFrame) -> Tuple[float, int]:
    """Вернуть MD в Prediction Start и индекс строки PS.

    PS определяется последней строкой, где TVT_input не равен NaN. Всё после
    этой строки относится к горизонту прогнозирования.
    """
    valid = df.index[df["TVT_input"].notna()]
    if len(valid) == 0:
        raise ValueError("в TVT_input нет допустимых значений; точку PS определить невозможно")
    ps_idx = int(valid.max())
    md_ps = float(df.loc[ps_idx, "MD"])
    return md_ps, ps_idx


# ---------------------------------------------------------------------------
# 2. Очистка
# ---------------------------------------------------------------------------

def clean_gr(df: pd.DataFrame, config: FeatureConfig, column: str = "GR") -> pd.DataFrame:
    """Отметить пропуски GR и создать заполненную колонку для следующих этапов.

    `{column}_is_missing` сохраняет сведения о восстановленных значениях, чтобы
    модели могли снижать вес соответствий из окон с большой долей интерполяции.
    """
    df = df.copy()
    df[f"{column}_is_missing"] = df[column].isna().astype(int)
    df[f"{column}_filled"] = df[column].interpolate(
        method="linear", limit_direction=config.gr_interp_limit_direction
    )
    # Особый случай: начальные/конечные последовательности NaN, не заполняемые interpolate().
    df[f"{column}_filled"] = df[f"{column}_filled"].fillna(df[column].median())
    return df


def fill_geology_top(typewell_df: pd.DataFrame) -> pd.DataFrame:
    """Разметить интервал выше самой верхней именованной формации вместо NaN.

    В исходных данных у этого интервала нет значения Geology. Сама колонка
    `Geology` необязательна: она есть у обучающих опорных скважин, но отсутствует
    у тестовых, содержащих только TVT и GR. При отсутствии используется
    заполнитель, чтобы остальной конвейер не требовал отдельной ветви.
    Сейчас Geology_filled хранится только для проверки/отладки и не объединяется
    с признаками горизонтальной скважины, поэтому её отсутствие не влияет на модель.
    """
    df = typewell_df.copy()
    if "Geology" in df.columns:
        df["Geology_filled"] = df["Geology"].fillna(ABOVE_TOP_LABEL)
    else:
        df["Geology_filled"] = "UNKNOWN"
    return df


# ---------------------------------------------------------------------------
# 3. Признаки траектории
# ---------------------------------------------------------------------------

def compute_trajectory_features(df: pd.DataFrame, config: "FeatureConfig") -> pd.DataFrame:
    """Рассчитать локальные наклон и азимут ствола по XYZ относительно MD.

    Также рассчитывается тот же тренд наклона, усреднённый по нескольким более
    длинным окнам задержки из `trajectory_trend_windows_ft`. По диагностике
    важности на реальных данных это самое сильное семейство признаков.
    """
    df = df.copy()
    dMD = df["MD"].diff().replace(0, np.nan)
    df["dZ_dMD"] = df["Z"].diff() / dMD
    df["dX_dMD"] = df["X"].diff() / dMD
    df["dY_dMD"] = df["Y"].diff() / dMD
    df[["dZ_dMD", "dX_dMD", "dY_dMD"]] = df[["dZ_dMD", "dX_dMD", "dY_dMD"]].bfill()
    df["azimuth_deg"] = np.degrees(np.arctan2(df["dY_dMD"], df["dX_dMD"]))
    df["horizontal_dist_from_start"] = np.hypot(
        df["X"] - df["X"].iloc[0], df["Y"] - df["Y"].iloc[0]
    )

    # Многомасштабный тренд: средний наклон за последние w футов. Используется
    # только обратная задержка, соответствующая реальной доступности: измерения
    # траектории MWD, как и GR, непрерывно поступают во время бурения.
    for w_ft in config.trajectory_trend_windows_ft:
        w = max(int(round(w_ft)), 1)
        md_lag = df["MD"].shift(w)
        dmd = (df["MD"] - md_lag).replace(0, np.nan)
        for col, feat_prefix in (("Z", "dZ_dMD"), ("X", "dX_dMD"), ("Y", "dY_dMD")):
            trend = (df[col] - df[col].shift(w)) / dmd
            df[f"{feat_prefix}_{int(w_ft)}ft"] = trend.bfill()

    return df


# ---------------------------------------------------------------------------
# 4. Базовый тренд TVT
# ---------------------------------------------------------------------------

def _robust_median_slope(md: np.ndarray, tvt: np.ndarray, segment_ft: float) -> float:
    """Вернуть медиану локальных наклонов на сегментах заданной длины.

    Она значительно менее чувствительна к одной шумной или выбросной точке у
    края окна, чем OLS. Это особенно важно при коротком окне оценки, поскольку
    любой перекос экстраполируется на значительно более длинный горизонт в тысячи футов.
    """
    order = np.argsort(md)
    md, tvt = md[order], tvt[order]
    n = len(md)
    seg_slopes = []
    step = max(int(round(segment_ft)), 1)
    for i in range(0, n - step, max(step // 2, 1)):
        j = min(i + step, n - 1)
        dmd = md[j] - md[i]
        if dmd > 0:
            seg_slopes.append((tvt[j] - tvt[i]) / dmd)
    if not seg_slopes:
        # Резервный вариант — простой наклон по двум точкам.
        dmd = md[-1] - md[0]
        return (tvt[-1] - tvt[0]) / dmd if dmd > 0 else 0.0
    return float(np.median(seg_slopes))


def compute_baseline_trend(df: pd.DataFrame, ps_idx: int, config: FeatureConfig) -> pd.DataFrame:
    """Экстраполировать TVT за PS устойчивым локальным трендом.

    Тренд точно привязан к последнему известному TVT_input в PS, а не к обычной
    прямой OLS. Для длинных горизонтов важны три отличия от наивного `np.polyfit`:

      1. Наклон равен медиане множества локальных наклонов сегментов в окне, а
         не единственной оценке наименьших квадратов. Одна шумная или выбросная
         точка у края легко наклоняет OLS-прямую, после чего ошибка переносится
         на тысячи футов.
      2. Прямая принудительно проходит через (MD_ps, TVT_input[ps_idx]), а не
         через произвольную точку независимой OLS-оценки. Поэтому в начале
         горизонта нет искусственного скачка, который затем накапливался бы.
      3. Наклон ограничивается `max_abs_baseline_slope` как жёсткая защита от
         расходящейся экстраполяции, если даже устойчивая оценка слишком велика.
    """
    df = df.copy()
    md = df["MD"].values
    tvt_input = df["TVT_input"].values
    md_ps = md[ps_idx]
    tvt_ps = tvt_input[ps_idx]

    mask = (md <= md_ps) & (md >= md_ps - config.baseline_fit_window_ft) & ~np.isnan(tvt_input)
    if mask.sum() < 5:
        mask = ~np.isnan(tvt_input)
    if mask.sum() < 2:
        raise ValueError("недостаточно точек TVT_input для оценки базового тренда")

    slope = _robust_median_slope(md[mask], tvt_input[mask], config.baseline_slope_segment_ft)
    slope = float(np.clip(slope, -config.max_abs_baseline_slope, config.max_abs_baseline_slope))

    df["TVT_baseline"] = tvt_ps + slope * (md - md_ps)
    df["baseline_slope_ft_per_ft"] = slope
    return df


def add_structural_baseline_feature(
    df: pd.DataFrame, ps_idx: int, structural_model: "StructuralModel"
) -> pd.DataFrame:
    """Построить вторую, учитывающую геологию альтернативу TVT_baseline.

    Она формируется из смещений отдельных формаций структурной модели; перед
    вызовом должна быть выполнена add_structural_features из structural_model.py.

    Мотивация возникла после ручного анализа двух худших обучающих скважин
    1b1eba53 и 84c3b497, которым не помогли ни настройка гиперпараметров, ни
    наивное смешивание с базовой линией. TVT_baseline — прямая с привязкой в PS,
    поэтому она не описывает кривизну структурного наклона вдали от PS. Координата
    Z известна в каждой строке всей скважины, включая полный горизонт прогноза:
    измерения траектории не предсказываются. Следовательно, форму структурной
    поверхности между PS и любой последующей строкой можно заранее вычислить без
    интегрирования ML-прогнозов. Такой признак не подвержен накоплению смещения,
    характерному для суммы предсказанных dTVT.

    Для каждой формации f функция add_structural_features уже вычисляет
    `struct_{f}_offset` (= Z - struct_{f}_depth). Здесь добавляются:
        struct_{f}_baseline_delta = struct_{f}_offset - struct_{f}_offset[PS]
        TVT_structural_baseline_{f} = TVT_input[PS] + struct_{f}_baseline_delta
    и агрегированный `TVT_structural_baseline` — медиана по формациям. Она
    устойчива к локально плохой интерполяции одной формации; почти параллельные
    пласты должны в целом согласовываться. Разность от индивидуальной привязки PS,
    а не абсолютное смещение, также устраняет постоянную ошибку калибровки самой
    структурной модели: важна только *смена* формы структуры относительно PS.

    ВАЖНО: в отличие от прежнего эксперимента drift_dampening_halflife_ft в
    model.py, где итоговый прогноз принудительно смешивался с TVT_baseline и
    сильно ухудшался, здесь величина добавляется ТОЛЬКО как входной признак.
    CatBoost сам определяет её вес. На упомянутых двух скважинах эта привязка
    примерно вдвое уменьшает ошибку одной, но заметно уступает ML-линии на другой;
    поэтому нельзя применять её как жёсткую замену.
    """
    df = df.copy()
    offset_cols = [c for c in df.columns if c.startswith("struct_") and c.endswith("_offset")]
    baseline_deltas = []
    for col in offset_cols:
        formation = col[len("struct_"):-len("_offset")]
        anchor = df[col].iloc[ps_idx]
        delta_col = f"struct_{formation}_baseline_delta"
        if pd.isna(anchor):
            df[delta_col] = np.nan
            continue
        df[delta_col] = df[col] - anchor
        baseline_deltas.append(delta_col)

    tvt_ps = df["TVT_input"].iloc[ps_idx]
    if baseline_deltas:
        df["TVT_structural_baseline"] = tvt_ps + df[baseline_deltas].median(axis=1)
    else:
        # У скважины нет пригодных смещений формаций, например структурная модель
        # не покрывает окрестность (X, Y). Вместо NaN используем горизонтальную
        # линию на уровне PS, чтобы схема признаков была одинаковой для всех скважин.
        df["TVT_structural_baseline"] = tvt_ps
    return df


# ---------------------------------------------------------------------------
# 5. Скользящие статистики GR
# ---------------------------------------------------------------------------

def add_rolling_gr_features(df: pd.DataFrame, config: FeatureConfig, gr_col: str = "GR_filled") -> pd.DataFrame:
    df = df.copy()
    for w_ft in config.rolling_windows_ft:
        w = max(int(round(w_ft)), 1)
        roll = df[gr_col].rolling(window=w, center=True, min_periods=max(1, w // 3))
        df[f"GR_mean_{int(w_ft)}ft"] = roll.mean()
        df[f"GR_std_{int(w_ft)}ft"] = roll.std()
    df["GR_trend_10ft"] = df[gr_col].diff(10)
    return df


# ---------------------------------------------------------------------------
# 6. Сопоставление формы GR с кривой опорной скважины
# ---------------------------------------------------------------------------

def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sigma = np.nanstd(x)
    if not np.isfinite(sigma) or sigma == 0:
        return np.zeros_like(x)
    return (x - mu) / sigma


def _typewell_uniform_grid(typewell_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, float]:
    """Передискретизировать возможно нерегулярные TVT/GR опорной скважины на равномерную сетку."""
    tvt = typewell_df["TVT"].values.astype(float)
    gr = typewell_df["GR"].values.astype(float)
    gr = pd.Series(gr).interpolate(limit_direction="both").values
    step = float(np.median(np.diff(tvt)))
    grid = np.arange(tvt.min(), tvt.max(), step)
    gr_grid = np.interp(grid, tvt, gr)
    return grid, gr_grid, step


def match_gr_to_typewell(
    horizontal_df: pd.DataFrame,
    typewell_df: pd.DataFrame,
    ps_idx: int,
    config: FeatureConfig,
) -> pd.DataFrame:
    """Сопоставить каждую строку после PS с локальным окном GR опорной скважины.

    В полосе поиска вокруг базового TVT находится глубина, форма GR которой
    лучше всего коррелирует с локальной формой GR горизонтальной скважины.
    Радиус поиска расширяется с удалением от PS согласно
    `search_radius_growth_per_ft`, компенсируя накопление неопределённости
    базовой линии на длинном горизонте. При фиксированном радиусе истинная глубина
    полностью выпадает из поиска у скважин с наклоном больше предполагаемого,
    и признак становится бесполезным именно там, где особенно нужен.
    """
    df = horizontal_df
    tw_grid, tw_gr_grid, tw_step = _typewell_uniform_grid(typewell_df)

    half_len_samples = max(int(round(config.match_window_ft / tw_step)), 2)
    window_samples = 2 * half_len_samples + 1
    candidate_step_samples = max(int(round(config.match_step_ft / tw_step)), 1)

    md = df["MD"].values
    md_ps = md[ps_idx]
    gr_filled = df["GR_filled"].values
    gr_missing = df["GR_is_missing"].values
    baseline = df["TVT_baseline"].values

    n = len(df)
    matched_tvt = np.full(n, np.nan)
    match_conf = np.full(n, np.nan)
    match_valid_frac = np.full(n, np.nan)

    for i in range(ps_idx + 1, n):
        md_i = md[i]
        # Базовый тренд — устойчивая локальная оценка, но его ошибка растёт с
        # экстраполяцией от PS. Поэтому расширяем полосу, сохраняя достижимость
        # соответствия при отличии истинного наклона от базового.
        radius_ft = min(
            config.search_radius_ft + config.search_radius_growth_per_ft * (md_i - md_ps),
            config.max_search_radius_ft,
        )
        half_candidates = max(int(round(radius_ft / config.match_step_ft)), 1)

        row_mask = (md >= md_i - config.match_window_ft) & (md <= md_i + config.match_window_ft)
        n_valid_rows = int(row_mask.sum())
        if n_valid_rows < 3:
            continue

        valid_frac = 1.0 - gr_missing[row_mask].mean()
        match_valid_frac[i] = valid_frac
        if valid_frac < config.min_valid_fraction:
            continue

        h_window = gr_filled[row_mask]
        # Передискретизируем горизонтальное окно к числу отсчётов опорного окна,
        # чтобы сравнивать формы на общей шкале длины.
        h_resampled = np.interp(
            np.linspace(0.0, 1.0, window_samples),
            np.linspace(0.0, 1.0, n_valid_rows),
            h_window,
        )
        h_norm = _zscore(h_resampled)
        if not np.any(h_norm):
            continue

        center = baseline[i]
        center_idx = int(round((center - tw_grid[0]) / tw_step))
        lo_idx = center_idx - half_candidates * candidate_step_samples - half_len_samples
        hi_idx = center_idx + half_candidates * candidate_step_samples + half_len_samples + 1
        lo_idx = max(lo_idx, 0)
        hi_idx = min(hi_idx, len(tw_gr_grid))
        span = tw_gr_grid[lo_idx:hi_idx]
        if len(span) < window_samples:
            continue

        windows = sliding_window_view(span, window_samples)[::candidate_step_samples]
        mu = windows.mean(axis=1, keepdims=True)
        sigma = windows.std(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            windows_norm = (windows - mu) / sigma
        valid_rows_mask = np.isfinite(windows_norm).all(axis=1)
        if not valid_rows_mask.any():
            continue

        corr = windows_norm[valid_rows_mask] @ h_norm / window_samples
        best_local = int(np.argmax(corr))
        best_global_idx = np.nonzero(valid_rows_mask)[0][best_local]
        best_center_idx = lo_idx + half_len_samples + best_global_idx * candidate_step_samples

        matched_tvt[i] = tw_grid[best_center_idx]
        match_conf[i] = corr[best_local]

    out = df.copy()
    out["TVT_gr_match"] = matched_tvt
    out["TVT_gr_match_confidence"] = match_conf
    out["GR_window_valid_fraction"] = match_valid_frac
    out["TVT_gr_match_offset_from_baseline"] = out["TVT_gr_match"] - out["TVT_baseline"]
    return out


# ---------------------------------------------------------------------------
# 7. Сборка
# ---------------------------------------------------------------------------

def build_feature_table(
    horizontal_csv: str,
    typewell_csv: str,
    config: FeatureConfig | None = None,
    structural_model: Optional["StructuralModel"] = None,
) -> pd.DataFrame:
    """Выполнить полный конвейер и вернуть по строке признаков на каждое MD.

    Результат ограничен строками в точке Prediction Start и после неё, то есть
    фактическим горизонтом прогнозирования. Если передана `structural_model` из
    structural_model.py, присоединяются признаки межскважинных структурных
    поверхностей. Для итогового инференса она строится по всем обучающим
    скважинам; при групповой OOF-валидации в model.py используется локальная
    модель фолда без валидационных скважин, что предотвращает утечку.
    """
    config = config or FeatureConfig()

    logger.info("Загрузка %s и %s", horizontal_csv, typewell_csv)
    h = load_horizontal_well(horizontal_csv)
    t = load_typewell(typewell_csv)
    t = fill_geology_top(t)

    md_ps, ps_idx = find_prediction_start(h)
    logger.info("Prediction Start находится при MD=%.1f (строка %d из %d)", md_ps, ps_idx, len(h))

    h = clean_gr(h, config)
    h = compute_trajectory_features(h, config)
    h = compute_baseline_trend(h, ps_idx, config)
    h = add_rolling_gr_features(h, config)
    if config.enable_gr_matching:
        h = match_gr_to_typewell(h, t, ps_idx, config)
    else:
        logger.debug("Сопоставление GR отключено (config.enable_gr_matching=False); match_gr_to_typewell пропущена")

    if structural_model is not None:
        from structural_model import add_structural_features
        h = add_structural_features(h, structural_model)
        h = add_structural_baseline_feature(h, ps_idx, structural_model)

    h["MD_from_PS"] = h["MD"] - md_ps
    h["is_prediction_horizon"] = (h.index > ps_idx).astype(int)

    # Покрытие TVT самой опорной скважины задаёт жёсткую физически разумную границу:
    # на практике истинный TVT горизонтальной скважины почти всегда лежит внутри
    # её диапазона глубин или очень близко к нему. Минимум/максимум сохраняются как
    # признаки и далее используются в model.py для ограничения расходящихся
    # прогнозов — важной защиты от взрыва базовой экстраполяции на длинном горизонте.
    h["typewell_TVT_min"] = t["TVT"].min()
    h["typewell_TVT_max"] = t["TVT"].max()

    # Обучающие цели имеют смысл только при наличии истинного TVT, то есть для
    # обучающих скважин; у тестовых скважин остаётся NaN.
    #
    # `target_dTVT`, построчное изменение TVT, — ОСНОВНАЯ цель модели. Обоснование
    # приведено в model.py: величина хорошо масштабирована и сопоставима между
    # скважинами независимо от абсолютной глубины и качества их базовой линии.
    # При инференсе TVT восстанавливается накопленной суммой с привязкой к известному
    # TVT в PS. `target_TVT` и `target_TVT_residual` оставлены только для диагностики.
    h["target_TVT"] = h["TVT"]
    h["target_TVT_residual"] = h["TVT"] - h["TVT_baseline"]
    h["target_dTVT"] = h["TVT"].diff()

    feature_df = h[h.index >= ps_idx].reset_index(drop=True)
    logger.info(
        "Построена таблица признаков: %d строк горизонта прогнозирования, %d колонок",
        len(feature_df),
        feature_df.shape[1],
    )
    return feature_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizontal", required=True, help="путь к *_horizontal_well.csv")
    parser.add_argument("--typewell", required=True, help="путь к *_typewell.csv")
    parser.add_argument("--output", required=True, help="путь для записи CSV с таблицей признаков")
    parser.add_argument("--match-window-ft", type=float, default=FeatureConfig.match_window_ft)
    parser.add_argument("--search-radius-ft", type=float, default=FeatureConfig.search_radius_ft)
    parser.add_argument("--match-step-ft", type=float, default=FeatureConfig.match_step_ft)
    parser.add_argument("--enable-gr-matching", action="store_true", default=FeatureConfig.enable_gr_matching,
                         help="включить сопоставление формы GR (по умолчанию отключено; см. docstring FeatureConfig)")
    parser.add_argument("--structural-model", default=None, help="необязательный путь к обученной structural_model.pkl")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = FeatureConfig(
        match_window_ft=args.match_window_ft,
        search_radius_ft=args.search_radius_ft,
        match_step_ft=args.match_step_ft,
        enable_gr_matching=args.enable_gr_matching,
    )
    structural_model = None
    if args.structural_model:
        from structural_model import StructuralModel
        structural_model = StructuralModel.load(args.structural_model)
    feature_df = build_feature_table(args.horizontal, args.typewell, config, structural_model=structural_model)
    feature_df.to_csv(args.output, index=False)
    logger.info("Признаки сохранены в %s", args.output)


if __name__ == "__main__":
    main()
