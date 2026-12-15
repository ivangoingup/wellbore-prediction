# Двумерное выравнивание CatBoost

`catboost_alignment.py` заменяет независимую регрессию `dTVT -> cumsum`.
CatBoost оценивает состояния-кандидаты TVT для каждого горизонтального бина,
оценки образуют карту вероятностей, а итоговая кривая TVT декодируется как
связная траектория.

## Постановка

Один запрос ранжирования CatBoost соответствует одному бину горизонтальной
скважины. Документами служат кандидаты относительного TVT. Обучающий набор
кандидатов содержит:

- окрестность истинного TVT;
- сложные отрицательные примеры с малым поточечным разрывом GR;
- случайные глобальные отрицательные примеры.

Признаки включают существующие 18 каналов выравнивания с контролем утечки,
явные двумерные координаты, гипотезы тренда TVT только по префиксу и
совместимость мотивов GR при положительных, отрицательных и нулевых локальных
наклонах `dTVT/бин`. Поэтому остаются допустимыми возрастающие, убывающие,
постоянные траектории и смены направления.

При инференсе CatBoost оценивает все 420 кандидатов. Оценки нормализуются по
оси TVT, после чего полосовой декодер Витерби применяет стоимость наблюдения и
локальный штраф перехода. Глобального ограничения монотонности и накопленного
интегрирования предсказанных приращений нет.

## Граница утечки

Реализация использует `alignment_cache`, поэтому наследует ту же канонизацию
GR и границу утечки цели, что и `alignment_unet.py`. Во входных признаках
используется только `TVT_input` до Prediction Start. Скрытый `TVT` применяется
только для построения обучающей релевантности и валидационных метрик.

При сравнении моделей используйте точно ту же таблицу пространственных фолдов,
что и для U-Net.

## Ограниченный дымовой запуск

```bash
python catboost_alignment.py train \
  --data-dir train \
  --cache-dir alignment_cache \
  --fold-table alignment_runs/unet_groupnorm/spatial_folds.csv \
  --output-dir alignment_runs/catboost_2d_smoke \
  --fold 0 \
  --max-train-wells 8 \
  --max-val-wells 3 \
  --iterations 10 \
  --depth 4
```

Ограничения предназначены для отладки; такой запуск не является OOF-оценкой.

## Полная базовая модель фолда 0

```bash
python catboost_alignment.py train \
  --data-dir train \
  --cache-dir alignment_cache \
  --fold-table alignment_runs/unet_groupnorm/spatial_folds.csv \
  --output-dir alignment_runs/catboost_2d_v1 \
  --fold 0 \
  --iterations 1200 \
  --depth 8 \
  --candidates-per-bin 24
```

Результаты:

- `fold_0/model.cbm`;
- `fold_0/metadata.json`;
- `fold_0/validation_report.csv` с биновым и построчным RMSE;
- `spatial_folds.csv`.

Валидационное значение CatBoost `QuerySoftMax` не является RMSE TVT в футах.
После сохранения модели сравните оба доступных декодера траектории на полном
валидационном блоке:

```bash
python catboost_alignment.py evaluate \
  --model alignment_runs/catboost_2d_v1/fold_0/model.cbm \
  --data-dir train \
  --cache-dir alignment_cache \
  --fold-table alignment_runs/unet_groupnorm/spatial_folds.csv \
  --fold 0 \
  --decoder both \
  --output-dir alignment_runs/catboost_2d_v1/fold_0/full_evaluation
```

Команда записывает отдельные отчёты по скважинам для Витерби и апостериорного
ожидаемого TVT, а также `evaluation_summary.json` с объединённым биновым и
построчным RMSE.

## Инференс одной скважины

```bash
python catboost_alignment.py predict \
  --model alignment_runs/catboost_2d_v1/fold_0/model.cbm \
  --cache-example alignment_cache/000d7d20.npz \
  --horizontal train/000d7d20__horizontal_well.csv \
  --output alignment_predictions_catboost/000d7d20.csv \
  --probability-output alignment_predictions_catboost/000d7d20_map.npz
```

## Текущие данные

Сквозная реализация и тесты завершены, но первый ограниченный эксперимент пока
неконкурентоспособен. При 80 обучающих, 12 валидационных скважинах и 78
фактически построенных деревьях он дал около `17.86 ft` построчного RMSE. Это
диагностический запуск, а не полный OOF фолда 0. Признаки тренда только по
префиксу улучшили ту же ограниченную постановку примерно с `20.39 ft` до
`17.86 ft`, что показывает критическую важность информации о направлении и
prior. Следующий содержательный результат — полный запуск фолда 0, затем
калибровка декодера и локальные признаки структурного градиента.
