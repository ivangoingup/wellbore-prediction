# Семейства признаков PF/XY и условная маршрутизация

Реализация закрывает три разрыва с первым местом:

1. Апостериор PF теперь входит в нейросеть двумя двумерными каналами до энкодера:
   `log1p(posterior * tvt_bins)` и
   `abs(candidate_TVT - PF_TVT) / tvt_radius`.
2. XY prior использует локальную модель поверхности
   `dTVT = a*dX + b*dY - dZ`: анизотропный KNN, IDW, гребневой WLS,
   проверку обусловленности, устойчивое перевзвешивание Тьюки и безопасный резерв.
3. Отдельный маршрутизатор выбирает общий набор или набор без XY по OOF-статистикам
   качества соседей и применяет разные фиксированные веса ансамбля.

Основной код находится в:

- `alignment_winner_features.py` — PF/XY-каналы и безопасные по фолдам кэши;
- `alignment_conditional_ensemble.py` — обучение маршрутизатора качества и инференс;
- `alignment_unet.py` — обучение и обычный инференс каждого семейства признаков.

## Семейства признаков

- `default`: прежние 18 каналов;
- `pf`: default + апостериор PF + расстояние до траектории PF;
- `xy`: default + предсказанный dTVT + накопленный TVT + расстояние до кандидата;
- `xy_pf`: объединение XY и PF каналов.

Опора суффикса XY для валидации берётся только из внешнего обучения. У обучающего
запроса собственный суффикс исключается, но видимый префикс разрешён. Prior
переходов PF также обучается только на внешнем обучении, а PF запускается без
нейросетевого управления, поэтому апостериор существует до прямого прохода ConvNeXt.

## Обучение семейства

Пример семейства XY+PF:

```bash
./venv/bin/python alignment_unet.py train \
  --data-dir train \
  --cache-dir alignment_cache \
  --winner-feature-cache-dir alignment_cache_winner \
  --output-dir alignment_runs/xy_pf_seed_42 \
  --architecture convnext_tiny \
  --feature-family xy_pf \
  --augmentation winner_lite \
  --seed 42 \
  --device cuda
```

Для остальных запусков меняются `--feature-family`, `--seed` и
`--output-dir`. Для шестисемейного ансамбля нужны две независимо обученные
`default`, одна `pf`, две `xy` и одна `xy_pf`. Нельзя подставлять одну и ту же
контрольную точку под два разных имени: смысл ансамбля — в независимости
ошибок.

Во время новых запусков по умолчанию используется EMA весов с коэффициентом
`0.999`. EMA обновляется после каждого шага оптимизатора; валидация, ранняя
остановка и `best.pt` используют именно сглаженную модель. Параметр
`--ema-decay 0` возвращает прежнее обучение без EMA. Старые контрольные точки
не меняются автоматически: для проверки EMA их нужно дообучить в новом
каталоге.

Полезные параметры PF-кэша:

```text
--pf-profiles stable,stable,recovery,recovery
--pf-particles 384
--pf-trajectories 48
--pf-block-bins 2
```

## Prior PF по полному обучающему набору

Для тестового инференса prior строится на всех обучающих скважинах:

```bash
./venv/bin/python alignment_particle_filter.py fit-prior \
  --cache-dir alignment_cache \
  --block-bins 2 \
  --output alignment_runs/full_transition_prior.npz
```

## Маршрутизатор качества

После полного CV XY/XY+PF кэши содержат
`fold_N/feature_quality_report.csv`. Маршрутизатор берёт только строки с
`role=validation`, то есть использует OOF-статистики:

- среднее расстояние до соседей;
- 10-й процентиль расстояния до соседей;
- отношение веса соседей видимого префикса;
- оценка радиальной экстраполяции;
- несогласованность траекторий (`1 - abs косинусного выравнивания`).

По умолчанию худшие 10% скважин направляются в ветвь `no_xy`:

```bash
./venv/bin/python alignment_conditional_ensemble.py fit-router \
  --feature-reports 'alignment_cache_winner_seed42/xy/fold_*/feature_quality_report.csv' \
  --unreliable-fraction 0.10 \
  --output alignment_runs/xy_routing_policy.json
```

Веса повторяют таблицу победителя:

- общий набор: default 0.07 + default 0.07 + XY 0.28 + XY 0.28 + XY/PF 0.28;
- без XY: default 0.40 + PF 0.20 + default 0.40.

Эти веса являются только исходной политикой. После обучения локальных семейств
их нужно заново подобрать по собственным OOF-прогнозам. Сначала сохраняются
компактные ожидаемые OOF-траектории; полные тепловые карты для этого не нужны,
поскольку ожидание смеси probability maps равно смеси ожидаемых траекторий:

```bash
./venv/bin/python alignment_conditional_ensemble.py collect-oof \
  --family-spec winner_family_spec.json \
  --output-dir alignment_runs/winner_oof_paths \
  --batch-size 2 \
  --device auto
```

Команда возобновляемая и сохраняет отдельный файл после каждого фолда. Затем
веса `general` и `no_xy` подбираются как неотрицательная смесь с суммой 1.
Честная итоговая метрика считается внешним cross-fit по пяти географическим
meta-фолдам, после чего финальные веса обучаются на всех OOF:

```bash
./venv/bin/python alignment_conditional_ensemble.py calibrate-weights \
  --family-spec winner_family_spec.json \
  --oof-dir alignment_runs/winner_oof_paths \
  --routing-policy alignment_runs/xy_routing_policy.json \
  --feature-reports 'alignment_cache_winner_seed42/xy/fold_*/feature_quality_report.csv' \
  --meta-fold-table alignment_runs/default_seed_42/spatial_folds.csv \
  --output alignment_runs/xy_routing_policy_calibrated.json
```

Рядом записываются `xy_routing_policy_calibrated.calibration.json` с весами и
сводными метриками и `xy_routing_policy_calibrated.oof_report.csv` с честным
cross-fit результатом каждой скважины.

До завершения полного OOF-инференса доступна консервативная политика
`alignment_runs/xy_routing_policy_pf_baseline.json`: обе ветви используют
только лучший локальный PF (`10.2603 ft`). Это не оценка потенциально более
сильной смеси, а безопасный рабочий baseline. Во время инференса код сначала
выбирает ветвь и не загружает семейства с нулевым весом.

## Дообучение PF с EMA

Поскольку PF сейчас является лучшим семейством, EMA разумно сначала проверить
на нём, не перезаписывая существующие веса:

```bash
./venv/bin/python alignment_unet.py train \
  --data-dir train \
  --cache-dir alignment_cache \
  --winner-feature-cache-dir alignment_cache_winner_seed42 \
  --output-dir alignment_runs/pf_seed_42_ema \
  --architecture convnext_tiny \
  --feature-family pf \
  --augmentation winner_lite \
  --seed 42 \
  --epochs 10 \
  --patience 4 \
  --learning-rate 5e-5 \
  --encoder-learning-rate-multiplier 0.1 \
  --ema-decay 0.999 \
  --init-checkpoint 'alignment_runs/pf_seed_42/fold_{fold}/best.pt' \
  --device auto
```

Новый PF+EMA следует добавить в спецификацию как отдельное семейство и только
после OOF-калибровки решать, заменяет ли он исходный PF.

## Условный инференс

Скопируйте `winner_family_spec.example.json`, укажите реальные шаблоны
контрольных точек и запустите:

```bash
./venv/bin/python alignment_conditional_ensemble.py predict \
  --horizontal test/WELL__horizontal_well.csv \
  --typewell test/WELL__typewell.csv \
  --xy-support-data-dir train \
  --transition-prior alignment_runs/full_transition_prior.npz \
  --family-spec winner_family_spec.json \
  --routing-policy alignment_runs/xy_routing_policy_calibrated.json \
  --output predictions/WELL.csv \
  --device auto
```

Пока полный cross-fit не завершён, в этой команде можно указать проверенную
базовую политику `alignment_runs/xy_routing_policy_pf_baseline.json`.

Рядом с CSV создаётся `*.routing.json`: ветвь, риск качества, порог и
фактически применённые веса. В CSV сохраняются итоговый прогноз и прогнозы
каждого семейства для аудита.

## Совместимость аугментаций

`winner_lite` теперь согласованно сдвигает апостериор PF по оси TVT и обновляет
каналы расстояния PF/XY до кандидата при сдвиге Z. Это предотвращает рассинхрон
между новой синтетической целью и заранее рассчитанными каналами prior.
