# ConvNeXt + фильтр частиц + FFBSi + CatBoost

## Что перенесено из решения победителя

Реализован вычислительно умеренный вариант тех частей `submission_model/решение.md`,
которые не требуют ансамбля из 90 ConvNeXt-моделей:

- фильтр частиц с обновлением по два бина выравнивания, то есть по 64 исходных
  отсчёта;
- тяжёлый хвост переходов и редкие большие скачки;
- наблюдение по откалиброванным GR горизонтальной/опорной скважин;
- FFBSi (прямая фильтрация и обратное моделирование), а не только прямой PF;
- ансамбль нескольких PF-конфигураций и апостериорная тепловая карта;
- физически правильное состояние `S_relative = TVT_relative + Z_offset`;
- фиксированный ансамбль ConvNeXt/PF;
- необязательный защищённый от утечки CatBoost над OOF-траекториями;
- сдвиг по Z с сохранением `TVT + Z`, аффинное преобразование GR, маскирование
  каналов/опорной скважины и обрезка хвоста для обучения ConvNeXt.

Важное уточнение: в опубликованном описании победителя финальный этап —
фиксированный взвешенный ансамбль шести семейств ConvNeXt. CatBoost там не
используется. CatBoost реализован здесь как отдельная проверяемая гипотеза.

Архив, добавленный в `submission_model`, не содержит исходные `seq_NN_cfg.py`,
`seq_NN_train.py` и PF-код. Обёртка ссылается на отсутствующие абсолютные
каталоги автора и ноутбук Kaggle. Поэтому заявленные автором `~7.4 ft` для
PF нельзя получить простым запуском приложенных файлов; текущая PF — независимая
реализация по описанию.

## Результат на сохранённом fold 0

Все значения ниже посчитаны на одних и тех же 91 скважине пространственной
валидации и 528 767 строках после PS. Prior переходов обучен только на остальных 682
скважинах.

| Ветка | Биновый RMSE, ft | Построчный RMSE, ft |
|---|---:|---:|
| ConvNeXt-Tiny, epoch 12 | 13.7378 | 13.7373 |
| стабильный PF + FFBSi | 15.7135 | 15.7125 |
| разнообразный PF (`stable ×2 + recovery ×2`) | 15.4230 | 15.4200 |
| ConvNeXt/stable PF, 50/50 | 10.7912 | 10.7911 |
| ConvNeXt/diverse PF, 50/50 | 10.6597 | 10.6588 |
| ConvNeXt/diverse PF, 60/40 | 10.6161 | 10.6155 |
| Кросс-валидированная поточечная поправка CatBoost | 10.7383 | 10.7343 |
| Кросс-валидированный шлюз смешивания CatBoost по скважинам | **10.4769** | **10.4757** |

PF пока не повторяет самостоятельный результат победителя: её объединённый RMSE ухудшают
редкие захваты неверной GR-моды. При этом PF лучше ConvNeXt на большинстве
скважин и даёт сильную независимую ошибку, поэтому ансамбль улучшил fold 0 на
`3.26 ft`. Recovery-профиль сам по себе слабее, но полезен как разнообразие.

Это всё ещё результат одного внешнего фолда. Вес `0.60` и CatBoost должны считаться
кандидатами, пока они не подтверждены на фолдах 1–4. Надёжный резервный вариант —
фиксированный ансамбль 50/50.

## Артефакты

- `alignment_runs/pf_ffbsi_diverse_convnext_fold0/summary.json` — метрики
  ConvNeXt, diverse PF и фиксированных весов;
- `alignment_runs/pf_ffbsi_diverse_convnext_fold0/predictions/*.npz` — траектории,
  неопределённость и тепловая карта PF;
- `alignment_runs/catboost_stacker_diverse_fold0/summary.json` — внутренняя
  пространственная кросс-валидация CatBoost;
- `alignment_runs/catboost_stacker_diverse_fold0/*.cbm` — пять поточечных и пять
  шлюзовых моделей по скважинам.

## Дообучение ConvNeXt с аугментациями

Самый дешёвый следующий GPU/MPS-эксперимент — продолжить сохранённый лучший
контрольную точку, а не обучать вторую сеть с нуля:

```bash
./venv/bin/python alignment_unet.py train \
  --data-dir train \
  --cache-dir alignment_cache \
  --output-dir alignment_runs/convnext_tiny_augmented \
  --architecture convnext_tiny \
  --augmentation winner_lite \
  --folds 0 \
  --epochs 15 \
  --patience 5 \
  --batch-size 2 \
  --learning-rate 5e-5 \
  --encoder-learning-rate-multiplier 0.1 \
  --init-checkpoint alignment_runs/convnext_tiny_pretrained/fold_{fold}/best.pt \
  --device auto
```

Эпоха 0 в новом каталоге является точным контрольным результатом исходной
контрольной точки. Валидационный набор не аугментируется.

## Повторная OOF-оценка PF/FFBSi

```bash
./venv/bin/python alignment_particle_filter.py evaluate \
  --cache-dir alignment_cache \
  --data-dir train \
  --fold-table alignment_runs/convnext_tiny_pretrained/spatial_folds.csv \
  --fold 0 \
  --output-dir alignment_runs/pf_ffbsi_diverse_convnext_fold0 \
  --neural-checkpoint alignment_runs/convnext_tiny_pretrained/fold_0/best.pt \
  --device auto \
  --profiles stable,stable,recovery,recovery \
  --particles 384 \
  --trajectories 64 \
  --block-bins 2 \
  --blend-weights 0.40,0.50,0.60,0.70 \
  --fallback-thresholds 20,30
```

PF работает на CPU; ConvNeXt строит probability maps один раз. Этот этап на
текущей машине занимает минуты, не GPU-часы.

## Cross-fit CatBoost

CatBoost не обучается на скважине, для которой строит OOF-предсказание. Внутри
внешнего фолда 0 создаются пять дополнительных географических фолдов.

```bash
./venv/bin/python alignment_catboost_stacker.py train \
  --cache-dir alignment_cache \
  --data-dir train \
  --fold-table alignment_runs/convnext_tiny_pretrained/spatial_folds.csv \
  --fold 0 \
  --prediction-dir alignment_runs/pf_ffbsi_diverse_convnext_fold0/predictions \
  --neural-map-dir alignment_runs/pf_ffbsi_diverse_convnext_fold0/neural_probability_maps \
  --output-dir alignment_runs/catboost_stacker_diverse_fold0 \
  --meta-folds 5
```

Поточечная поправка сейчас хуже фиксированного 60/40. Шлюз CatBoost по скважинам
лучше на фолде 0 и предсказывает один вес ConvNeXt/PF на скважину.

## Инференс новой скважины

Сначала prior переходов обучается на всех доступных обучающих скважинах:

```bash
./venv/bin/python alignment_particle_filter.py fit-prior \
  --cache-dir alignment_cache \
  --output alignment_runs/final_transition_prior.npz \
  --block-bins 2
```

ConvNeXt + PF/FFBSi + фиксированный ансамбль:

```bash
./venv/bin/python alignment_particle_filter.py predict \
  --horizontal test/WELL__horizontal_well.csv \
  --typewell test/WELL__typewell.csv \
  --checkpoints alignment_runs/convnext_tiny_pretrained/fold_*/best.pt \
  --transition-prior alignment_runs/final_transition_prior.npz \
  --output predictions/WELL.csv \
  --component-output predictions/WELL_components.npz \
  --probability-output predictions/WELL_probability.npz \
  --profiles stable,stable,recovery,recovery \
  --neural-weight 0.50 \
  --device auto
```

Для применения CatBoost сначала нужен кэш новой скважины, затем можно
получить сразу колонки fixed/stacked/gate. До полного OOF безопаснее выбирать
`--method fixed`; `--method gate` включает текущий CatBoost-кандидат.

```bash
./venv/bin/python alignment_unet.py cache \
  --data-dir test --cache-dir alignment_test_cache

./venv/bin/python alignment_catboost_stacker.py predict \
  --cache alignment_test_cache/WELL.npz \
  --horizontal test/WELL__horizontal_well.csv \
  --base-prediction predictions/WELL_components.npz \
  --neural-map predictions/WELL_probability.npz \
  --models-dir alignment_runs/catboost_stacker_diverse_fold0 \
  --method gate \
  --output predictions/WELL_catboost.csv
```

## Проверка

```bash
./venv/bin/python -m unittest -q test_alignment_pipeline.py
```

Проходят 18 тестов, включая апостериор PF/FFBSi, сохранение `TVT + Z` при
сдвиге Z, прямой/обратный проход ConvNeXt и исходные проверки утечки.
