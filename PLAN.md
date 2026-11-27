# PLAN — Приложение «Подсчет упражнений с ограниченной подвижностью» (ViTPose + PyQt/PySide + Arduino)

Статус: **реализация завершена (20.10.2026), приложение работает end-to-end** (см. раздел 7). Осталось:
прогон на видео пользователя и калибровка порогов/«линии опоры», подключение Arduino Uno.
CV-ядро = вариант A (transformers + RT-DETR + ViTPose+); план пересобран по Clean Architecture (раздел 4.1);
venv Python 3.12.9; ключевые факты: камера-вебка на мониторе 1080p; один человек в кадре; отжимания —
человек **стоит у кровати** (руки связаны за спиной, упор в кровать, ноги на полу); присед — гибрид (c);
контур с `DONE` по обеим целям; Arduino Uno + arduino-cli; веса в `models/` проекта; MP4-режим для отладки.

## 7. Реализация: что сделано и важные факты (20.10.2026)

* Собраны все модули: `app/domain/*` (чистый домен), `app/adapters/*` (transformers,
  camera/MP4, drawing, QThread-воркер, PySide6 GUI, pyserial/arduino-cli), `main.py`
  (composition root), скетч `arduino/exercise_led/`, `tools/build_arduino.{bat,py}`, README.
* Тесты: 29/29 (домен) + смоук-тесты: конвейер на RTX 4090 (CUDA 13), GUI offscreen с MP4.
* Веса скачаны в `models/`: rtdetr_r50vd_coco_o365 (165 MB), vitpose-plus-base (479 MB).
* **Измерено**: ~55–63 мс/кадр на 1080p (RT-DETR 640 + ViTPose+ base, CUDA),
  загрузка моделей ~6–25 с. Реальная фотография: person conf 0.9+, ключевые точки
  conf 0.83–0.93, угол «стоя» 178.5°, джиттер One-Euro ±0.05° за 20 кадров.

### Подвохи transformers 5.20 (обойдены в `transformers_backend.py`)
1. `AutoModelForDetection`/`post_process_greedy_detection` больше нет —
   `AutoModelForObjectDetection` + `post_process_object_detection`.
2. **RTDetrImageProcessor 5.x не делает ImageNet-нормализацию** → детекция «слепнет».
   В бэкенде собственный letterbox 640×640 + нормализация + pad=114.
3. Пред-коробки RT-DETR нормализованы в 0..1 → `target_sizes=[(M, M)]`, M=max(h,w).
4. У PekingU-модели COCO head: **person = класс 0** (индекс берётся из `label2id`).
5. ViTPose: кропы и bbox в пикселях полного кадра → `target_sizes=None`
   (иначе координаты keypoints зумятся на коэффициент размеров кадра).
6. `post_process_pose_estimation` — метод `VitPoseImageProcessor`, не тоplevel-
   `PostProcessor`; результат: dict `keypoints/scores/labels` (тензоры, не список).
7. Нужен **scipy** (affine-warp кропов) — добавлен в requirements.
8. `vitpose-plus-*` — MoE: `pixel_values + dataset_index` (0=COCO, 5=OCHuman).

### Следующие шаги (вместе с пользователем)
1. Записать MP4 (приседания + отжимания у кровати, боковой ракурс) →
   калибровка: `support_line_frac`, пороги углов, `dataset_index`, `kp_conf`.
2. Подключить Uno: загрузить скетч (кнопка в настройках / `tools\build_arduino.bat COMx`),
   указать порт, проверить START/READY/DONE (LED 5 с).

### Калибровка по видеозаписи пользователя (22.10.2026) — РЕЦЕПТ, который работает
Видео `WIN_20261022_17_16_20_Pro.mp4` (1920×1080, 16.7 fps, 3 приседания в трёх
проекциях) в захламлённой комнате. Диагностика (визуальный разбор contact-sheet,
`tools/calib_out/`):
* RT-DETR человека ищет **верно** (верхний box 0.56–0.88 на человеке); проблема была
  в ViTPose: из-за aspect-расширения кропа (256×192, padding 1.25) в ROI попадали
  «человекоподобные» объекты фона (фигурка на полке, вешалки) — модель давала
  «кляксу» с conf>1 (raw-логиты) вне bbox.
* **Рецепт, который починил всё** (работает без пересъёмки):
  1. **`person_mask=True`** (дефолт): всё вне bbox человека +15% — чёрный. Полностью
     гасит фоновые «людей» (затемнение до 15% — недостаточно, нужно полное выключение).
  2. **`dataset_index=0` (COCO-эксперт)**, а не 5 (OCHuman): OCHuman обучен на
     перекрытых/множественных людях и на одном чётком человеке «кляксует»;
     COCO-эксперт на чистом маске-кропе работает хорошо.
  3. **`kp_conf=0.3`** (дефолт): на сложных позах (дно приседа, профиль) модель даёт
     hip/ankle с conf 0.4–0.5 — порог 0.5 превращал сигнал в «мигающий» None.
* **FSM: пауза не сбрасывает pending** (`fsm_max_pause_ms=2500`): модель периодически
  теряет сустав на сложной позе; короткие мигания сигнала теперь не убивают переход
  в работе (до этого 3-й присед терялся: на дне было 1 валидный кадр из ~80, а паузы
  сбрасывали 200-мс удержание). Длинная пауза (>2.5 с) pending сбрасывает.
* **Итог по видео**: `--ds 0 --kp-conf 0.3 --signal descent` → **squat 3/3**
  (репы t=12.70/19.59/30.38 с — ровно три приседания пользователя), state=ГОТОВО.
* Подсказка для пересъёмки (если качество снова ухудшится): вся голова в кадре,
  человек в центре на 2–3 м, чистый фон, 30 fps. Для светлых видео `--gamma` не нужен.
* Инструмент: `tools/calibrate_video.py` (дефолты уже: kp 0.3, person 0.3, маска вкл).
  `--signal descent` работает в любой проекции (лицом/боком/спиной) — 2D-углы «слепы»
  для фронтальных ракурсов.
* **Панель выбора камеры** (22.10.2026): индексы камер в Windows нестабильны;
  окно фоновым образом сканирует 0..7 (бюджет 3 с на бэкенд — «фантомные» камеры,
  чьи open()/read() блокируются на десятки секунд, читаются в daemon-потоке с
  тайм-аутом). Камера валидна только после первого реального кадра; есть «Превью»
  (live-окно) и выбор перетаскиванием в combo (сохраняется в config.json).
* Маска фона (`person_mask`) применяется **только если человек найден**: без человека
  показывается исходный кадр, а не чёрный экран (иначе предпросмотр «тёмный»).

### Временные характеристики
* На RTX 4090: 55–63 мс/кадр (1080p), т.е. реалтайм-резерв ~15× для 30 fps.
* Калибровка 583-кадрового видео: ~3–7 мин (CPU-части + буферизация).


---

## 1. Результаты исследования (проверено 19.10.2026)

### 1.1 Ключевой факт: ViTPose работает «из коробки» через `transformers`
- `transformers` **5.20.1** (актуальная версия, поддержка Python **3.10+**) содержит нативный класс
  `VitPoseForPoseEstimation` + `VitPoseImageProcessor` (модели введены в 4.46+, актуальны в 5.x —
  подтверждено документацией: https://huggingface.co/docs/transformers/model_doc/vitpose).
- Официальный пример документации — ровно наш пайплайн:
  **RT-DETR (детектор) → кропы людей → ViTPose → `post_process_pose_estimation`** (17 точек COCO,
  координаты в пикселях, confidence).
- Готовые веса (HuggingFace, скачиваются автоматически через `huggingface_hub` при первом запуске):
  - Детектор: **`PekingU/rtdetr_r50vd_coco_o365`** (RT-DETR, ~147k загрузок; label «person» = 0 в COCO).
  - Пosen-модели (usyd-community, порт ViTPose/ViTPose+):
    - `usyd-community/vitpose-plus-base` — ViTPose+ (MoE, 6 экспертов), 298k загрузок — **рекомендуемая**;
    - `usyd-community/vitpose-plus-large` — ViTPose+ Large (для RTX 3090 — с запасом);
    - `usyd-community/vitpose-base-simple` / `vitpose-base` — классический ViTPose (без MoE, проще API:
      не требуется `dataset_index`).
  - Внимание: MoE-модели (`plus-*`) требуют на вход тензор `dataset_index` (0..5; 0 = COCO, 5 = OCHuman —
    специалист по сильной окклюзии, полезен для «ляг-позы» и связанных рук).
  - Препроцессор сам делает: resize кропа к **192×256 (w×h)**, нормализацию (ImageNet mean/std),
    affine-трансформ по bbox (расширение по аспекту). Декодирование heatmaps тоже внутри — **писать
    декодер не нужно**.

### 1.2 mmpose (официальный путь) — проверенные факты
- **Последняя версия mmpose = 1.3.2** (PyPI и GitHub; ветка 2.x не публиковалась — проект в maintenance-режиме).
- ViTPose **есть** в mmpose 1.3.2 (model zoo): конфиги
  `configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-{small,base,large,huge}[-simple]_8xb64-210e_coco-256x192.py`.
- Конфиги используют backbone `mmpretrain.VisionTransformer` ⇒ **nужен `mmpretrain>=1.0`** (доп. зависимость).
- Проверенные URL весов (HTTP 200, размеры):
  - ViTPose-base (classic): `https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth` — 360 МБ
  - ViTPose-base-simple: `.../td-hm_ViTPose-base-simple_8xb64-210e_coco-256x192-0b8234ea_20230407.pth` — 343 МБ
  - ViTPose-large: `.../td-hm_ViTPose-large_8xb64-210e_coco-256x192-53609f55_20230314.pth` — 1.23 ГБ
  - RTMDet-S: `https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_s_8xb32-300e_coco/rtmdet_s_8xb32-300e_coco_20220905_161602-387a891e.pth` — 91 МБ
  - RTMDet-L: `https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_l_8xb32-300e_coco/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth` — 454 МБ
- Windows-колы **mmcv 2.1.0 и 2.2.0 существуют** для cu121/torch2.1.0 (py3.8–3.11, win_amd64):
  `pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html`
- Цепочка зависимостей варианта B: `torch 2.1.x+cu121 + torchvision + mmcv 2.1.0 + mmengine<1.0 + mmdet 3.x + mmpose 1.3.2 + mmpretrain 1.2.0` — работает, но хрупкая (пины, Windows).

### 1.3 ONNX-путь
- `onnxruntime-gpu`: на Py3.10 максимум **1.22.0** (CUDA 12, есть win_amd64 cp310); на Py3.11/3.12 — до 1.24.4;
  свежие 1.31 требуют Py3.11+ и тянут CUDA 13-зависимости (нестабильно).
- ONNX-версии ViTPose на HF: `onnx-community/vitpose-plus-base-ONNX` и др. — это **автоматические
  конвертации для transformers.js без Python-документации**: писать собственный препроцесс (bbox2roi-affine)
  и декодер 48-токен heatmaps `(N,17,4,8,6)` пришлось бы с нуля. Отсюда — вариант C наименее привлекателен.
- RTMDet в готовом ONNX на HF практически отсутствует (пара неофициальных репо).

### 1.4 GUI / serial / другое
- **PySide6 6.12.0** (Py 3.10–3.15) и **PyQt6 6.11.0** (Py 3.10+) — оба в актуальном состоянии; для
  официального Qt-for-Python PySide6 чуть предпочтительнее (решилось голосованием: см. вопрос 8).
- **pyserial 3.5** — стандарт, ничего特殊; обработка `SerialException`/`PortNotOpenError` при выдергивании USB.
- **One-Euro Filter** — 30-строчная реализация (lowpass + производная, `min_cutoff`, `beta`, `d_cutoff`);
  зависимостей не требует.
- **venv** — по требованию: всё устанавливается в `.venv` проекта, никаких глобальных пакетов.

### 1.5 Производительность на RTX 3090/4090 (оценка)
- RT-DETR R50-VD (вход 1280×720): ~20–40 мс; ViTPose+ base (кроп 192×256): ~10–20 мс/чел.
- Цикл «кадр → 2 этапа» → реалистично **15–30 FPS** (достаточно для FSM с One-Euro).
- Память: < 6 ГБ из 24 ГБ — запас большой.

> ⚠️ Локальная проверка окружения (19.10.2026): машина — **RTX 4090 24GB** (в ТЗ было 3090), драйвер
> **596.36 (CUDA 13.2)**, Python в PATH — **3.10.11** (также установлены 3.11/3.12/3.14 через py launcher),
> в системе есть `torch 2.12.0+cu130` (не используем — всё ставим в venv). Драйвер 596.x совместим с
> torch из PyPI (cu12x/cu13x) — отдельные index-url не нужны.

---

## 2. Варианты реализации CV-ядра

| | **A. transformers (HF)** ✅ **ВЫБРАНО** | **B. mmpose+mmdet (официальный)** — резерв | **C. ONNX-гибрид** — резерв |
|---|---|---|---|
| Модель | RT-DETR (PekingU) + **ViTPose+** (usyd) | RTMDet (mmdet) + ViTPose (mmpose 1.3.2) | YOLO (ultralytics) + ViTPose ONNX (onnxruntime-gpu) |
| pip-зависимости | `torch cu12x, transformers, opencv, PySide6, pyserial, numpy, pillow` | + `mmcv, mmengine, mmdet, mmpose, mmpretrain` (точные пины, Windows-колы) | + `onnxruntime-gpu (пин по Py-версии), ultralytics` |
| Сложность установки | **минимальная** (чистый pip) | высокая (цепочка OpenMMLab, хрупкая на Windows) | средняя |
| Декодирование точек | **делает transformers** | делает mmpose | **писать самому** (affine + 48-токен heatmaps) |
| Качество под окклюзии | **ViTPose+ (MoE, есть OCHuman-эксперт)** | ViTPose (classic) | ViTPose+ (ONNX) |
| Риски | скачивание весов ~0.5–1 ГБ с HF при 1-м запуске; MoE-нюанс `dataset_index` (закрыт в коде) | старый стек (1.3.2 — финальный релиз, проект в maintenance), мигrenы с версиями | двойной бэкенд (torch для YOLO + onnxruntime), кастомный код |

**Рекомендация: вариант A** как основной — он и «ViTPose» (даже улучшенный ViTPose+), и «самый простой и
стабильный способ инференса» из ТЗ. CV-слой выносится за интерфейс `PoseBackend`, чтобы в будущем можно
было подставить вариант B/C без переписывания GUI и FSM.

✅ **Пользователь утвердил вариант A (19.10.2026).** Варианты B/C — только задокументированные резервные
пути; их код не пишется (YAGNI), в дереве проекта `mmpose_backend.py` отсутствует.

---

## 3. Уточняющие вопросы (ответы нужны до написания кода)

1. **Python и CUDA на машине:** ✅ **проверено локально** (19.10.2026): в PATH — Python 3.10.11;
   через py launcher доступны 3.11/3.12/3.14; GPU — RTX 4090, драйвер 596.36 (CUDA 13.2);
   torch из PyPI (cu13x) с таким драйвером работает. Остается только выбрать интерпретатор для venv → в.11.
2. **Камера:** USB-вебкамера (индекс в `cv2.VideoCapture`)? Кадр 640×480/1280×720? ✅ **ОТВЕТ: 1080p (1920×1080).**
3. **География отжиманий:** ✅ **ОТВЕТы:** камера — вебкамера **на мониторе** (1080p, фронтально, уровень
   головы/монитора). Поза: человек **СТОИТ у кровати** (не лежит!), руки связаны за спиной, отжимание —
   упор в кровать (плоскость матраса/борта), ноги на полу. Т.е. опора — **кровать, а не пол**: «проекция
   на пол» из ТЗ в этой позе **не используется**.
   Угол: дефолт **Плечо–Локоть–Таз** (таз — стабильная точка, линия сцены не нужна); опция —
   Плечо–Локоть–**«линия опоры»** (плоскость кровати, ручная калибровка по кадру). Пороги (>160°/<90°
   из ТЗ) — настраиваемые; **калибруем по MP4-записи пользователя («отладим позу потом»).**
4. **Приседания:** ✅ **ОТВЕТ: (c) ГИБРИД.** Считаем ОБА угла: (a) Таз–Колено–Лодыжка (приоритет,
   «биомеханический» угол колена) и (b) Плечо–Таз–Колено (резерв, только точки из белого списка Правилa 1).
   Логика: пока лодыжка валидна (conf ≥ порога) → угол (a) и его пороги; лодыжка потеряна/
   галлюцинирует → автоматический fallback на (b) с **своими** порогами (геометрия другая: торс
   наклонен → угол искажается, пороги настраиваются отдельно в settings). FSM при переключении угла
   не сбрасывается — только «качество» измеряемого угла меняется. Это закрывает противоречие ТЗ
   (Правило 1 vs FSM с лодыжкой) и страхует от галлюцинаций под окклюзией (Правило 3).
5. **Режим упражнений:** ✅ **ОТВЕТ: «контур» — оба счетчика активны одновременно**; `DONE` шлется
   **один раз**, когда достигнуты **обе** цели. Реализация: `tracker` каждый кадр прогоняет ОБЕ FSM
   (присед и отжимания) на одних и тех же ключевых точках; счетчики независимы; флаг `done_sent` —
   edge-trigger (повторных отправок нет). FSM, чья цель уже достигнута, переводится в состояние
   `COMPLETE` (перестает считать, но не мешает другой FSM).
6. **Количество людей:** ✅ **ОТВЕТ: один человек в кадре** → берем крупнейший bbox по площади;
   треккер/ассоциация людей не нужны (упрощает `transformers_backend`).
7. **Arduino:** ✅ **Плата: Arduino Uno** (FQBN `arduino:avr:uno`); ✅ **arduino-cli:**
   `I:\Arduino\arduino-cli_1.5.2-rc.1_Windows_64bit\arduino-cli.exe` — компиляцию/загрузку скетча
   вызываем из Python через `subprocess` (кнопка «Собрать и загрузить» в настройках + батник).
   Дефолты (поменять в settings): пин LED — **D13** (свободен; на Uno там же onboard-индикатор),
   скорость — **115200**. Дефолты приняты (возражений не было). Примечание: 1.5.2-rc.1 — release-candidate;
   для compile/upload достаточно, при сюрпризах — берем stable 1.5.x.
8. **GUI-фреймворк:** ✅ **PySide6** (дефолт; ответа не последовало — взят рекомендованный вариант).
9. **Скачивание весов:** ✅ **ОТВЕТ: допустимо, складываем в папку проекта** (не в системный кэш HF).
   Реализация: `huggingface_hub.snapshot_download(repo_id, local_dir="models/<имя>")` при первом запуске
   (`models/rtdetr_r50vd/`, `models/vitpose_plus_base/`); при последующих запусках — `local_files_only`/
   оффлайн (скачанное не перечитывается). В settings — переключатель «оффлайн: использовать локальные веса».
   Размер: RT-DETR ~200 МБ + ViTPose+ base ~430 МБ (large — ~1.1 ГБ).
10. **Разработка:** ✅ **ОТВЕТ: да** — в настройках источник: «камера (индекс)» или «файл-видео (MP4)».
    Реализация: один и тот же абстрактивный источник кадра `FrameSource` (камера/файл), цикл для файла —
    loop/stop-на-конце, скорость воспроизведения = реальная; на MP4 можно отлаживать FSM без железа.
    FPS-метрика для файла — по реальным мс инференса (не по таймкоду).
11. **Виртуальное окружение:** ✅ **ОТВЕТ: «на каком хочешь» → выбран Python 3.12** (C:\Python312;
    максимум совместимости кол torch/PySide6/opencv; 3.14 — слишком свежий, 3.10 — старый LTS).
    **venv создан: 19.10.2026** (`.venv/`, Python 3.12.9, pip 24.3.1).

---

## 4. Архитектура приложения (независима от варианта CV)

Слои по Clean Architecture (подробная рецензия — §4.1). Правило зависимости: **adapters → domain**,
`domain/` не импортирует torch/cv2/PySide6/serial/onnx (контролируется тестом `tests/test_dependency_rule.py`).

```
BondageFitnesViTPose/
├── main.py                  # composition root: сборка backend/tracker/worker/arduino + MainWindow
├── requirements.txt
├── README.md                # venv, установка, запуск, ссылка на скетч
├── .venv/                   # venv Python 3.12.9 (создан) — не коммитим
├── models/                  # веса RT-DETR + ViTPose+ (snapshot_download при 1-м запуске, ~650 МБ)
├── tests/                   # юнит-тесты домена (без GPU/Qt): FSM, One-Euro, protocol, dependency-rule
├── arduino/
│   └── exercise_led.ino     # скетч: START\n → READY\n; DONE\n → LED 5 c (стиль nogasm.ino)
├── tools/
│   ├── build_arduino.bat    # обертка: arduino-cli compile/upload (путь к CLI — из конфига)
│   └── build_arduino.py     # то же из Python (кнопка в settings_dialog)
└── app/
    ├── domain/              # ЧИСТЫЙ домен: только stdlib + numpy
    │   ├── dto.py           # Keypoint, PersonPose, FrameStats, ExerciseEvent, AppConfig
    │   ├── geometry.py      # angle_at_vertex, dist, проекция точки на линию
    │   ├── one_euro.py      # OneEuroFilter (lowpass + производная, min_cutoff/beta/d_cutoff)
    │   ├── fsm.py           # SquatFSM, PushupFSM: состояния, переходы, гистерезис, hold, COMPLETE
    │   ├── tracker.py       # RestrictedExerciseTracker: PersonPose → сглаживание → углы → FSM → события
    │   └── protocol.py      # Arduino-протокол: чистая строковая машина START/READY/DONE
    └── adapters/            # внешние миры: Qt, OpenCV, torch/transformers, pyserial, subprocess
        ├── pose_backend.py            # ABC (Input Port): detect(frame_bgr) -> list[PersonPose]
        ├── transformers_backend.py    # (A) RT-DETR + VitPoseForPoseEstimation (CUDA), кэш в models/
        ├── frame_source.py            # FrameSource: камера 1080p / MP4-файл (loop), единый интерфейс
        ├── video_worker.py            # QThread-«насос»: кадр → backend → tracker → Qt-сигналы (тонкий!)
        ├── drawing.py                 # скелет (только используемые суставы/связи) + HUD на кадр
        ├── arduino.py                 # ArduinoManager (QThread): pyserial + arduino-cli (subprocess)
        ├── main_window.py             # GUI: видео QLabel, счетчики, статус, Старт/Стоп
        └── settings_dialog.py         # диалог настроек → AppConfig (цели, камера/файл, COM, пороги, FQBN)
```

### 4.1 Рецензия по Clean Architecture (skill clean-architecture, 19.10.2026)

**Итог: Good** — каркас плана был уже чистым (порты, DTO, раздельные потоки); в первоначальной
черновике найдено 6 структурных нарушений — все устранены в структуре выше.

**Правило зависимости (adapters → domain):**
1. `one_euro`/`tracker` лежали в плоском `app/` рядом с Qt-модулями — ничего не мешало домену
   подтянуть Qt/torch → выделен подпакет `domain/` + тест-«сторож» импортов.
2. `video_worker` мешал захват + оркестрацию алгоритмов → превращен в тонкий «насос»;
   весь алгоритмический конвейер (сглаживание → углы → FSM) живет в `domain/tracker`.
3. `arduino.py` миксовал протокол (домен) с pyserial/subprocess (инфраструктура) →
   `domain/protocol.py` (чистая машина строк, тестируется без железа) + `adapters/arduino.py` (транспорт).
4. `stats_dict` — неконстрактный dict на границе с GUI → dataclass `FrameStats` + `ExerciseEvent`.
5. `main.py` «QApplication → MainWindow» без сборки зависимостей → честный composition root:
   единственное место, знающее конкретные классы (backend A, PySide6-окно).
6. `mmpose_backend.py` «на всякий случай» → удален (YAGNI; пользователь выбрал A);
   ABC `PoseBackend` сохранен как единственная точка подмены.

**SOLID:** SRP — worker/трекер/рисовалка/протокол не пересекаются; OCP — новый бэкенд (B/C)
= новый файл в adapters; LSP — контракт `PoseBackend` строг (список DTO; ошибка → пустой список,
а не исключение) ⇒ реализации взаимозаменяемы; ISP — `detect()` один метод; DIP — конкретный
бэкенд инжектится только из `main.py`.

**Анти-оверинжиниринг (по замечаниям скилла):** Presenter/Repository для одного GUI-окна не
создаем; One-Euro — конкретный класс без интерфейса; абстракция FrameSource — 2 реализации
(камера/файл), абстракция оправдана.

**Практическая выгода:** домен (FSM/One-Euro/protocol) тестируется на CPU без GPU и Qt;
смена CV-бэкенда — один конструктор в `main.py`; отсутствие Arduino/камеры не ломает ни домен, ни GUI.

### Поток данных и треды
- Разрешение камеры: **1080p (1920×1080)**. Конвейер: захват 1920×1080 → RT-DETR на даунскейле
  1280×720 (×0.6667, 16:9 — без искажений, множитель координат bbox = 1.5 обратно) → кропы ViTPose
  вырезаются **из полного 1080p кадра** (точнее точки) → One-Euro → FSM.
- **Main Thread:** только GUI (QLabel pixmap, счетчики, статус).
- **VideoWorker (QThread, тонкий «насос»):** `FrameSource` (камера 1080p или MP4) → RT-DETR (1280×720) →
  масштабирование bbox ×1.5 → ViTPose по кропам с полного кадра → **`tracker.process(pose)`**
  (сглаживание One-Euro + FSM + счетчики — в домене) → `Qt signal: frame_ready(frame_bgr, FrameStats)` → GUI.
  Worker не знает, какой угол и какое FSM — он только качает кадры и пересылает DTO.
- **ArduinoManager (QThread):** pyserial: пишет `START\n` на старт, читает `READY\n` (парсинг —
  `domain.protocol`), при событии `goal_achieved` (оба счетчика) шлет `DONE\n`; `SerialException` →
  сигнал `port_lost` → GUI «Arduino отключен», без краха. Сборка/загрузка скетча — arduino-cli
  (subprocess, таймаут ~60 c, лог в GUI).
- Границы: модели живут в VideoWorker (CUDA-контекст в его потоке); GUI не трогает OpenCV/torch напрямую.

### Правила из ТЗ (зашиты в `domain/tracker.py`)
- Используются только: `shoulders, elbows, hips, knees, ankles`. Wrists/глаза/уши/нос **не читаются
  и не рисуются** (рисуются только связи, задействованные в логике).
- **Присед (гибрид, в.4):** угол (a) таз–колено–лодыжка, пока лодыжка валидна; fallback на
  (b) плечо–таз–колено; у каждого угла — свои настраиваемые пороги (СТОЯ >160°, СЕД <90° — дефолты).
- **Отжимания (геометрия — по ответу на в.3):** дефолт — плечо–локоть–проекция_на_пол
  (линия пола: авто по нижней точке bbox или ручная в settings); альтернатива — плечо–локоть–таз.
  ВВЕРХ >160° → ВНИЗ <90° → ВВЕРХ (дефолты, настраиваются).
- **Контур (в.5):** обе FSM активны одновременно; `DONE` — один раз при достижении ОБЕИХ целей;
  FSM с достигнутой целью уходит в `COMPLETE` (не считает, не мешает).
- One-Euro на координаты **до** расчета углов; `min_cutoff≈1.0`, `beta≈0.5` (настраивается в settings).
- Точка валидна только при `conf ≥ 0.5` (настраивается); потерянные ключи → FSM в паузе, цикл не
  сбрасывается, но и не продвигается.
- Счетчик +1 **только** после полного цикла FSM с гистерезисом порогов и минимальным временем
  удержания состояния (анти-дребезг).

### Сигналы Arduino (протокол)
- Python → Arduino: `START\n` (на старт сессии), `DONE\n` (обе цели выполнены).
- Arduino → Python: `READY\n` (подтверждение старта); на `DONE\n` — LED на 5 сек (скетч ниже).
- Интеграция с железом: `arduino-cli` (`I:\Arduino\arduino-cli_1.5.2-rc.1_Windows_64bit\arduino-cli.exe`):
  - `arduino-cli compile --FQBN <fqbn> --input-dir arduino exercise_led.ino`
  - `arduino-cli upload --FQBN <fqbn> --port <COMx> --input-dir arduino exercise_led.ino`
  - вызов в отдельном потоке (subprocess, таймаут ~60 c), лог — в GUI; отсутствие CLI/порта →
    понятное сообщение, GUI не падает.

```cpp
// exercise_led.ino — базовый скетч (финальная версия — в arduino/)
const int LED_PIN = 13;        // ← уточнить (вопрос 7)
const long LED_ON_MS = 5000;
unsigned long ledUntil = 0;
String line;

void setup() {
  Serial.begin(115200);        // ← уточнить (вопрос 7)
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line.trim(); line.toLowerCase();
      if (line == "start") { Serial.println("READY"); }   // handshake
      else if (line == "done") { ledUntil = millis() + LED_ON_MS; }
      line = "";
    } else if (c != '\r') line += c;
  }
  if (millis() >= ledUntil) digitalWrite(LED_PIN, LOW);
  else digitalWrite(LED_PIN, HIGH);
}
```

---

## 5. Команды установки (черновик, финализируются после ответа на вопрос 1)

### Вариант A (выбран, готов к установке)
```bat
:: Windows, в корне проекта
py -3.12 -m venv .venv            :: если решим на 3.10 — py -3.10
.venv\Scripts\activate

pip install --upgrade pip
pip install torch torchvision          :: из PyPI: cu13x-кол, совместим с драйвером 596.36 (проверено)
pip install transformers huggingface_hub opencv-python numpy pillow PySide6 pyserial

python -c "import torch; print(torch.cuda.is_available())"   :: должен вывести True
:: модели (RT-DETR + ViTPose+) скачаются в .\models\ при первом запуске (~650 МБ)
python main.py
```

### Вариант B (mmpose) — НЕ реализуется (YAGNI), оставлен только как документ резервного пути

---

## 6. План работ (после утверждения ответов)
1. Структура проекта + venv + `requirements.txt` + README (0.5 ч)
2. `one_euro_filter.py` + `drawing.py` (утилиты)
3. `transformers_backend.py` (RT-DETR + ViTPose, кэш моделей, логирование ошибок)
4. `tracker.py` — углы, FSM, счетчики, пауза на окклюзии
5. `arduino.py` (QThread, handshake, обработка обрыва)
6. `video_worker.py` (поток, захват камера/файл, backpressure)
7. `main_window.py` + `settings_dialog.py`
8. `main.py`, скетч Arduino, README; прогон на тестовом видео, калибровка порогов
## 7. Камера: что было сломано и что сделано (27.11.2026)

Симптомы: «чёрный экран» 10–20 с при старте, «счёт отстаёт», «камера пропала»,
приложение исчезало без объяснений. Разбор — замерами, а не догадками.

1. **Режим не выбирался явно** → драйвер брал YUY2: 720p = 10.4 fps,
   1080p = 5.3 fps (замер в этом venv). С явным MJPG: 19–25 fps и 22.6 fps,
   открытие 0.5 с вместо 11.7 с. `open_capture()` просит W/H/FOURCC одним списком
   параметров `open()`; FPS не запрашивается, если режим согласован при открытии
   (`set(CAP_PROP_FPS)` в DSHOW пересобирает поток и сбрасывает MJPG).
2. **MSMF был первым в порядке bэкендов** и на этой машине для c922 не отдаёт
   кадров вовсе (read() = 10 с блокировки, 0 кадров, даже с
   `...MSMF_ENABLE_HW_TRANSFORMS=0`) → минус 10 с на каждый старт. Порядок теперь
   DSHOW → MSMF; подсказка прошлой сессии — только в конце списка; явный выбор в
   настройках = только этот бэкенд (ориентация кадра).
3. **Параллельные открытия камер**: `tools/list_cameras.py` сканировал индексы в
   8 потоках, проба шла в QThread, пока конвейер читал свою камеру. Это
   access violation внутри OpenCV/DirectShow. Введена `CAMERA_LOCK` (одна
   «камерная» нить за раз), скан — последовательный.
4. **Идентификация камеры**: было WinRT-сопоставление «N рабочих индексов ↔ N имён
   по порядку» → при виртуальных фильтрах имена терялись или присваивались не тем
   камерам. Стало: DirectShow-перечисление категории VideoInput (тот же механизм,
   что задаёт индексы `cv2.VideoCapture(..., CAP_DSHOW)`), в `config.json` хранится
   `camera_path` (PnP, VID/PID) — индекс и имя могут меняться, путь нет.
5. **«Камера перестала отдавать кадры»** убивало сессию по счётчику 30 пустых
   `read()`. Теперь: молчание = 15 пустых `read()` подряд, один `revive_if_silent()`
   (перекрытие устройства), сообщение с реальными причинами. Порог по попыткам, а не
   по времени: загрузка моделей ~120 с без чтений раньше выглядела как смерть камеры
   (живой прогон это и показал — 127 с «молчания»).
6. **Падения без следа**: логи шли только в консоль, Qt-фаталы терялись. Добавлены
   `crash_guard` (sys.excepthook/unraisablehook), `faulthandler` → `logs/fault.log`,
   `qInstallMessageHandler` → `logs/app.log`; `closeEvent`/`detach` гасят QThread
   через `_shutdown_thread` (живой QThread, удалённый вместе с обёрткой, = qFatal).
7. **UX**: превью камеры до загрузки моделей, статус прямо в области видео,
   подсказка «в кадре ни одного человека», в списке камер — bэкенд/FOURCC/fps и
   «кадр чёрный / кадр неподвижный», в настройках — `Кадры/с`, `Бэкенд`,
   `MSMF: аппаратные преобразования` и показ сохранённого PnP-пути.

Проверено живым прогоном (offscreen): `камера 1: ok (DSHOW, 1280x720, MJPG)` через
1.4 с после старта, далее `поток: 8.3–9.0 fps, людей в кадре: 1`, `fault.log` пуст,
исключений в логе нет. Тесты: **105 passed** (добавлены `test_camera_names.py`,
`test_capture_mode.py`, `test_dshow_names.py`, `test_frame_source.py`).
