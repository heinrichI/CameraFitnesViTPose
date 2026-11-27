"""Юнит-тесты домена: geometry, one_euro, fsm, protocol, tracker.

Запуск:  .venv/Scripts/python -m pytest tests/ -v
(только stdlib — GPU и Qt не требуются)
"""
import math
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest

from app.domain.geometry import angle_at_vertex, dist
from app.domain.one_euro import OneEuroFilter
from app.domain.fsm import AngleCycleFSM, STATE_HIGH, STATE_LOW, STATE_COMPLETE
from app.domain.protocol import ArduinoProtocol
from app.domain.dto import AppConfig, Keypoint, PersonPose, EVENT_REP, EVENT_GOAL
from app.domain.tracker import RestrictedExerciseTracker


# ---------------------------------------------------------------- geometry
def test_angle_straight_line():
    assert angle_at_vertex((0, 0), (10, 0), (20, 0)) == pytest.approx(180.0, abs=1e-6)


def test_angle_right_angle():
    # вершина (10,0); A прямо выше, C прямо справа
    assert angle_at_vertex((10, -10), (10, 0), (20, 0)) == pytest.approx(90.0, abs=1e-6)


def test_angle_degenerate_returns_180():
    assert angle_at_vertex((5, 5), (5, 5), (10, 0)) == 180.0


def test_dist():
    assert dist((0, 0), (3, 4)) == pytest.approx(5.0)


# ---------------------------------------------------------------- one_euro
def test_one_euro_constant_signal_is_constant():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    out = f.update(100.0, 0.0)
    for i in range(1, 30):
        out = f.update(100.0, i / 30.0)
    assert out == pytest.approx(100.0, abs=1e-6)


def test_one_euro_reduces_noise_variance():
    """Постоянный сигнал + шум: дисперсия сглаженного < дисперсии исходного."""
    import random
    random.seed(42)
    f = OneEuroFilter(min_cutoff=2.0, beta=0.0, d_cutoff=1.0)
    raw, smooth = [], []
    for i in range(120):
        t = i / 30.0
        x = 1000.0 + random.uniform(-15, 15)
        raw.append(x)
        smooth.append(f.update(x, t))

    def var(a, start=30):
        m = sum(a[start:]) / len(a[start:])
        return sum((x - m) ** 2 for x in a[start:]) / len(a[start:])
    assert var(smooth) < var(raw) * 0.5   # фильтр должен заметно «усушить» шум


def test_one_euro_reset():
    f = OneEuroFilter()
    f.update(10.0, 0.0)
    f.reset()
    assert f.last is None


# ---------------------------------------------------------------- fsm
def make_fsm(goal=3, high=160.0, low=90.0, hold_ms=0.0):
    return AngleCycleFSM("squat", "СТОЯ", "СЕД", high, low, hold_ms=hold_ms, goal=goal)


def test_fsm_first_valid_fixes_start_state():
    fsm = make_fsm()
    assert fsm.update(170.0, 0) is None          # старт: СТОЯ
    assert fsm.state == STATE_HIGH
    assert fsm.update(170.0, 100) is None


def test_fsm_full_cycle_counts_rep():
    fsm = make_fsm()
    fsm.update(175.0, 0)                          # СТОЯ
    assert fsm.update(60.0, 100) is None          # -> СЕД
    assert fsm.state == STATE_LOW
    assert fsm.count == 0
    assert fsm.update(175.0, 200) is True         # -> СТОЯ = реп
    assert fsm.count == 1


def test_fsm_hysteresis_dead_zone():
    fsm = make_fsm()
    fsm.update(175.0, 0)                          # СТОЯ
    fsm.update(120.0, 100)                        # мёртвая зона (90..160)
    assert fsm.state == STATE_HIGH
    fsm.update(125.0, 200)
    assert fsm.state == STATE_HIGH


def test_fsm_hold_prevents_bounce():
    fsm = make_fsm(hold_ms=500)
    fsm.update(175.0, 0)                          # СТОЯ
    fsm.update(60.0, 100)                         # начало удержания СЕД
    assert fsm.state == STATE_HIGH
    fsm.update(60.0, 400)                         # ещё < 500 мс
    assert fsm.state == STATE_HIGH
    fsm.update(60.0, 700)                         # >= 500 мс -> СЕД
    assert fsm.state == STATE_LOW


def test_fsm_hold_cancelled_by_return():
    fsm = make_fsm(hold_ms=500)
    fsm.update(175.0, 0)                          # СТОЯ
    fsm.update(60.0, 100)                         # старт удержания СЕД
    fsm.update(175.0, 300)                        # вернулись в HIGH до 500 мс
    assert fsm.state == STATE_HIGH
    fsm.update(60.0, 400)                         # новый цикл удержания
    assert fsm.state == STATE_HIGH
    fsm.update(60.0, 950)                         # 550 мс удержания -> СЕД
    assert fsm.state == STATE_LOW


def test_fsm_pause_freezes_but_does_not_reset():
    fsm = make_fsm(goal=5)
    fsm.update(175.0, 0)
    fsm.update(60.0, 100)                         # СЕД
    fsm.update(None, 200)                         # пауза
    assert fsm.state == STATE_LOW
    fsm.update(None, 300)
    assert fsm.state == STATE_LOW
    assert fsm.update(175.0, 400) is True         # после паузы цикл завершается
    assert fsm.count == 1


def test_fsm_short_pause_keeps_pending_transition():
    # Модель «мигает» (теряет сустав) посреди удержания порога: pending
    # должен пережить короткую паузу, и переход подтверждается по
    # накопленному времени удержания (реальный кейс: дно приседа, локти/
    # лодыжки с conf<0.5). Время паузы входит в hold (wall-clock).
    fsm = AngleCycleFSM("squat", "СТОЯ", "СЕД", 160.0, 90.0,
                        hold_ms=200.0, goal=3)   # max_pause_ms=2500 по умолчанию
    fsm.update(175.0, 0)                          # СТОЯ
    fsm.update(60.0, 100)                         # старт удержания СЕД
    assert fsm.state == STATE_HIGH
    fsm.update(None, 150)                         # короткая пауза (мигание)
    fsm.update(None, 300)
    assert fsm.state == STATE_HIGH
    assert fsm.update(60.0, 400) is None          # 400-100=300 мс >= 200 -> СЕД
    assert fsm.state == STATE_LOW
    fsm.update(175.0, 500)                        # старт удержания СТОЯ
    assert fsm.update(175.0, 750) is True         # 250 мс >= 200 -> СТОЯ, реп
    assert fsm.count == 1


def test_fsm_long_pause_resets_pending():
    # Длинная пауза (человек ушёл с камеры) — переход в работе сбрасывается,
    # чтобы «замороженный» pending не дал ложного репа при возврате.
    fsm = AngleCycleFSM("squat", "СТОЯ", "СЕД", 160.0, 90.0,
                        hold_ms=200.0, goal=3, max_pause_ms=500.0)
    fsm.update(175.0, 0)                          # СТОЯ
    fsm.update(60.0, 100)                         # старт удержания СЕД
    fsm.update(None, 600)                         # начало паузы
    fsm.update(None, 1200)                        # пауза 600 мс > 500 -> сброс pending
    assert fsm.state == STATE_HIGH
    assert fsm._pending is None
    assert fsm.update(60.0, 1300) is None         # заново: старт удержания СЕД
    assert fsm.state == STATE_HIGH
    assert fsm.update(60.0, 1600) is None         # 300 мс >= 200 -> СЕД (без репа)
    assert fsm.state == STATE_LOW
    assert fsm.count == 0


def test_fsm_goal_complete():
    fsm = make_fsm(goal=2)
    fsm.update(175.0, 0)
    for i in range(1, 10):
        fsm.update(60.0, i * 100)
        fsm.update(175.0, i * 100 + 50)
    assert fsm.count >= 2
    assert fsm.state == STATE_COMPLETE
    assert fsm.update(60.0, 5000) is None         # в COMPLETE не считаем
    assert fsm.update(175.0, 5100) is None


def test_fsm_display_state():
    fsm = make_fsm()
    assert fsm.display_state(paused=False) == "—"      # UNKNOWN
    fsm.update(175.0, 0)
    assert fsm.display_state(paused=False) == "СТОЯ"
    assert fsm.display_state(paused=True) == "ПАУЗА"


# ---------------------------------------------------------------- protocol
def test_protocol_parses_ready():
    p = ArduinoProtocol()
    assert p.feed("READY\n") == ["READY"]


def test_protocol_crlf_and_split_chunks():
    p = ArduinoProtocol()
    assert p.feed("REA") == []
    assert p.feed("DY\r\n") == ["READY"]


def test_protocol_ignores_garbage():
    p = ArduinoProtocol()
    assert p.feed("\x00\x01garbage\n\n") == []


def test_protocol_commands():
    assert ArduinoProtocol.cmd_start() == "START\n"
    assert ArduinoProtocol.cmd_done() == "DONE\n"


# ---------------------------------------------------------------- tracker
def make_cfg(**kw):
    base = dict(
        pushup_goal=2, squat_goal=2,
        kp_conf=0.5,
        one_euro_min_cutoff=25.0,   # «прозрачный» фильтр для детерминированных тестов
        one_euro_beta=0.0, one_euro_d_cutoff=1.0,
        squat_signal="angle",       # старые тесты — на 2D-углах
        squat_angle_mode="hybrid",
        squat_stand_deg=160.0, squat_sit_deg=90.0,
        squat_stand_frac=0.80, squat_sit_frac=0.55,
        pushup_angle_mode="hip",
        pushup_up_deg=160.0, pushup_down_deg=90.0,
        fsm_hold_ms=0,
    )
    base.update(kw)
    return AppConfig(**base)


def mk_pose(pts: dict):
    """pts: {name: (x, y, conf)}"""
    kps = {n: Keypoint(n, x, y, c) for n, (x, y, c) in pts.items()}
    return PersonPose(bbox=(0, 0, 100, 100), area=1e4, keypoints=kps)


def feed(tr, pose, t, n=8, dt=33.0):
    """Прогнать n кадров с одной позой (One-Euro успевает сойтись)."""
    evs = []
    for i in range(n):
        evs += tr.process(pose, 1080, t + i * dt)
    return evs


def reps(events):
    return [e for e in events if e.kind == EVENT_REP]


def test_tracker_squat_hybrid_counts_and_goal():
    tr = RestrictedExerciseTracker(make_cfg())
    # (a) таз-колено-лодыжка: таз (100,100), колено (100,200)
    straight = mk_pose({
        "left_hip": (100, 100, 0.9), "left_knee": (100, 200, 0.9),
        "left_ankle": (100, 300, 0.9), "left_shoulder": (100, 50, 0.9),
    })
    # лодыжка (100,120) — между коленем и тазом: угол ~0° => СЕД
    deep = mk_pose({
        "left_hip": (100, 100, 0.9), "left_knee": (100, 200, 0.9),
        "left_ankle": (100, 120, 0.9), "left_shoulder": (100, 50, 0.9),
    })
    assert feed(tr, straight, 0) == []                # СТОЯ
    assert feed(tr, deep, 300) == []                  # СЕД
    ev = feed(tr, straight, 600)                      # СТОЯ -> реп
    assert [e.exercise for e in reps(ev)] == ["squat"]
    feed(tr, deep, 900)
    ev = feed(tr, straight, 1200)                     # 2-й реп -> цель приседа
    kinds = {e.kind for e in ev}
    assert EVENT_REP in kinds
    # goal ещё не глобальный: отжимания не сделаны
    assert EVENT_GOAL not in kinds
    # доводим отжимания до цели
    up = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                  "left_elbow": (150, 100, 0.9)})
    down = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                    "left_elbow": (150, 200, 0.9)})
    feed(tr, up, 1500)
    feed(tr, down, 1800)
    feed(tr, up, 2100)                                # отжимание 1
    feed(tr, down, 2400)
    ev = feed(tr, up, 2700)                           # отжимание 2 -> ВСЕ цели
    assert any(e.kind == EVENT_GOAL for e in ev)
    assert feed(tr, up, 3000) == []                   # goal повторяется один раз


def test_tracker_squat_fallback_shoulders_when_ankle_lost():
    tr = RestrictedExerciseTracker(make_cfg(squat_angle_mode="hybrid"))
    straight = mk_pose({
        "left_hip": (100, 100, 0.9), "left_knee": (100, 200, 0.9),
        "left_shoulder": (100, 50, 0.9),
    })  # лодыжки нет: (b) плечо-таз-колено: v1=(0,-50), v2=(0,100) -> 180°
    deep = mk_pose({
        "left_hip": (100, 100, 0.9), "left_knee": (100, 200, 0.9),
        "left_shoulder": (180, 140, 0.9),
    })  # (b): v1=(80,40), v2=(0,100): cos=4000/(89.4*100)=0.447 -> 63.4° < 90
    assert feed(tr, straight, 0) == []
    assert feed(tr, deep, 300) == []
    ev = feed(tr, straight, 600)
    assert [e.exercise for e in reps(ev)] == ["squat"]

def test_tracker_pushup_hip_counts():
    tr = RestrictedExerciseTracker(make_cfg())
    # (a) плечо-локоть-таз: таз (200,100), плечо (100,100)
    up = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                  "left_elbow": (150, 100, 0.9)})          # прямой: 180°
    down = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                    "left_elbow": (150, 200, 0.9)})        # cos=0.6 -> 53.1° < 90
    assert feed(tr, up, 0) == []
    assert feed(tr, down, 300) == []
    ev = feed(tr, up, 600)
    assert [e.exercise for e in reps(ev)] == ["pushup"]


def test_tracker_pushup_support_line_mode():
    # режим «линия опоры»: якорь строго ВНИЗ от локтя (линия ниже локтя),
    # поэтому угол несёт ориентация плечо-локоть относительно вертикали:
    # рука вдоль вертикали вниз (прямая) -> угол ~180; рука почти горизонтальна
    # (согнута к телу) -> угол ~90. Пороги: >160 ВВЕРХ, <100 ВНИЗ.
    tr = RestrictedExerciseTracker(make_cfg(
        pushup_angle_mode="support_line", support_line_frac=0.9,
        pushup_up_deg=160.0, pushup_down_deg=100.0))
    # y_line = 0.9*1080 = 972
    up = mk_pose({"left_shoulder": (100, 500, 0.9), "left_elbow": (130, 640, 0.9)})
    # v1=(-30,-140) |v1|=143.2, cos=(500-640)/143.2=-0.977 -> 167.6° > 160 ВВЕРХ
    down = mk_pose({"left_shoulder": (100, 500, 0.9), "left_elbow": (210, 510, 0.9)})
    # v1=(-110,-10) |v1|=110.45, cos=-10/110.45=-0.0906 -> 95.2° < 100 ВНИЗ
    assert feed(tr, up, 0) == []
    assert feed(tr, down, 300) == []
    ev = feed(tr, up, 600)
    assert [e.exercise for e in reps(ev)] == ["pushup"]


def test_tracker_pause_none_pose():
    tr = RestrictedExerciseTracker(make_cfg())
    up = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                  "left_elbow": (150, 100, 0.9)})
    down = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                    "left_elbow": (150, 200, 0.9)})
    feed(tr, up, 0)
    feed(tr, None, 300)                              # пауза
    st = tr.stats_snapshot(None, 15.0)
    assert not st.person_found
    assert st.exercises["pushup"].state == "ПАУЗА"
    # после паузы FSM не сломан:
    feed(tr, down, 600)
    ev = feed(tr, up, 900)
    assert [e.exercise for e in reps(ev)] == ["pushup"]


def test_tracker_invalid_keypoints_ignored():
    tr = RestrictedExerciseTracker(make_cfg(kp_conf=0.5))
    low = mk_pose({
        "left_hip": (100, 100, 0.2), "left_knee": (100, 200, 0.2),
        "left_ankle": (100, 300, 0.2), "left_shoulder": (100, 50, 0.2),
        "left_elbow": (150, 100, 0.2),
    })
    assert tr.process(low, 1080, 0) == []
    st = tr.stats_snapshot(mk_pose({"left_hip": (100, 100, 0.9)}), 10.0)
    assert st.person_found
    # валидных углов нет -> состояние остаётся «—» (UNKNOWN), репов нет
    assert st.exercises["squat"].count == 0


def test_tracker_stats_snapshot_fields():
    tr = RestrictedExerciseTracker(make_cfg(pushup_goal=5, squat_goal=7))
    st = tr.stats_snapshot(None, 24.0)
    assert st.fps == pytest.approx(24.0)
    assert not st.person_found
    assert not st.goal_achieved
    assert set(st.exercises) == {"squat", "pushup"}
    assert st.exercises["squat"].title == "Приседания"
    assert st.exercises["squat"].goal == 7
    assert st.exercises["pushup"].title == "Отжимания"
    assert st.exercises["pushup"].goal == 5


def test_tracker_reset_new_session():
    tr = RestrictedExerciseTracker(make_cfg())
    up = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                  "left_elbow": (150, 100, 0.9)})
    down = mk_pose({"left_hip": (200, 100, 0.9), "left_shoulder": (100, 100, 0.9),
                    "left_elbow": (150, 200, 0.9)})
    feed(tr, up, 0)
    feed(tr, down, 300)
    feed(tr, up, 600)                                # 1 отжимание
    assert tr.fsms["pushup"].count == 1
    tr.reset()
    assert tr.fsms["pushup"].count == 0
    assert not tr.done_sent


# ------------------------------------------------- tracker: descent-сигнал
# Таз (y=100 стоя), лодыжка y=400: спуск стоя = 300 (базовый), сидя (таз y=250)
# спуск = 150 -> доля 0.5 < 0.55 (СЕД); стоя 1.0 > 0.8 (СТОЯ).

def _squat_poses_descent():
    stand = {"left_hip": (100, 100, 0.9), "left_ankle": (100, 400, 0.9),
             "right_hip": (110, 100, 0.9), "right_ankle": (110, 400, 0.9)}
    sit = {"left_hip": (100, 250, 0.9), "left_ankle": (100, 400, 0.9),
           "right_hip": (110, 250, 0.9), "right_ankle": (110, 400, 0.9)}
    return mk_pose(stand), mk_pose(sit)


def test_tracker_squat_descent_counts_reps():
    tr = RestrictedExerciseTracker(make_cfg(squat_signal="descent"))
    stand, sit = _squat_poses_descent()
    feed(tr, stand, 0, n=40)          # 30 кадров калибровки + СТОЯ
    feed(tr, sit, 1500)               # СЕД (0.5 < 0.55)
    ev = feed(tr, stand, 3000)        # СТОЯ (1.0 > 0.8) -> реп
    assert [e.exercise for e in reps(ev)] == ["squat"]
    assert tr.fsms["squat"].count == 1


def test_tracker_squat_descent_calibration_and_base_grow():
    tr = RestrictedExerciseTracker(make_cfg(squat_signal="descent"))
    stand, sit = _squat_poses_descent()
    # первые 30 кадров: калибровка, сигналов в FSM нет
    evs = feed(tr, stand, 0, n=30)
    assert evs == []
    # базовое расстояние = медиана замеров = 300
    assert tr._descent_base.get("squat") == 300.0
    # «камера подошла»: масштаб вырос (спуск 600 > базы 300) -> база растёт
    feed(tr, stand, 2000, n=5)        # stand: спуск 300 < 600? нет — см. ниже
    # увеличенный «стоя»: лодыжка y=700 -> спуск 600
    stand_big = mk_pose({"left_hip": (100, 100, 0.9), "left_ankle": (100, 700, 0.9),
                         "right_hip": (110, 100, 0.9), "right_ankle": (110, 700, 0.9)})
    feed(tr, stand_big, 3000, n=5)
    # One-Euro чуть отстаёт на ступеньке: база выросла до ~600 (но не выше)
    assert tr._descent_base["squat"] == pytest.approx(600.0, abs=0.05)
    # после роста базы «сидя» (спуск 300) -> доля 0.5 < 0.55 -> СЕД засчитывается
    sit_big = mk_pose({"left_hip": (100, 400, 0.9), "left_ankle": (100, 700, 0.9),
                       "right_hip": (110, 400, 0.9), "right_ankle": (110, 700, 0.9)})
    feed(tr, sit_big, 4000)
    ev = feed(tr, stand_big, 5000)
    assert [e.exercise for e in reps(ev)] == ["squat"]


def test_tracker_squat_descent_one_side_and_reset():
    tr = RestrictedExerciseTracker(make_cfg(squat_signal="descent"))
    stand = mk_pose({"left_hip": (100, 100, 0.9), "left_ankle": (100, 400, 0.9)})
    sit = mk_pose({"left_hip": (100, 250, 0.9), "left_ankle": (100, 400, 0.9)})
    feed(tr, stand, 0, n=40)
    feed(tr, sit, 1500)
    ev = feed(tr, stand, 3000)
    assert [e.exercise for e in reps(ev)] == ["squat"]
    tr.reset()                                    # новая сессия: калибровка заново
    assert tr._descent_base == {}
    assert tr._descent_buf == {}
    st = tr.stats_snapshot(stand, 15.0)
    assert st.exercises["squat"].unit == "×"
    st2 = tr.stats_snapshot(None, 15.0)
    assert st2.exercises["pushup"].unit == "°"


# --- замок «присед vs отжимания» -------------------------------------------
# Присед с руками за спиной: таз опускается -> угол Плечо-Локоть-Таз меняется
# (сгибание рук при приседе), и FSM отжиманий без замка засчитал бы присед
# как повторение. Во время приседа (спуск ниже порога «СЕД») в FSM отжиманий
# подаётся None — локотей не видно, репов нет.

def _squat_pushup_poses():
    """standing/sit × arms-up/arms-down на одном человеке."""
    hip_y, sh_y = (100, 100)          # таз и плечо на одной высоте
    return {
        "stand_up": mk_pose({"left_hip": (100, hip_y, 0.9), "left_ankle": (100, 400, 0.9),
                             "left_shoulder": (50, sh_y, 0.9), "left_elbow": (75, sh_y, 0.9)}),
        "stand_down": mk_pose({"left_hip": (100, hip_y, 0.9), "left_ankle": (100, 400, 0.9),
                               "left_shoulder": (50, sh_y, 0.9), "left_elbow": (75, sh_y + 100, 0.9)}),
        "sit_down": mk_pose({"left_hip": (100, 250, 0.9), "left_ankle": (100, 400, 0.9),
                             "left_shoulder": (50, 250, 0.9), "left_elbow": (75, 350, 0.9)}),
    }


def test_tracker_squat_does_not_count_pushup():
    """Присед (спуск 150/300 = 0.5 < 0.55) НЕ засчитывается как отжимание."""
    tr = RestrictedExerciseTracker(make_cfg(squat_signal="descent"))
    p = _squat_pushup_poses()
    feed(tr, p["stand_up"], 0, n=40)        # калибровка: таз→лодыжка = 300
    feed(tr, p["sit_down"], 2000, n=8)      # присед, руки согнуты — отжимания gated
    ev = feed(tr, p["stand_up"], 3000, n=8) # встал
    assert [e.exercise for e in reps(ev)] == ["squat"]
    assert tr.fsms["squat"].count == 1
    assert tr.fsms["pushup"].count == 0


def test_tracker_pushup_counts_when_standing():
    """Настоящее отжимание стоя (таз НЕ опустился) по-прежнему засчитывается."""
    tr = RestrictedExerciseTracker(make_cfg(squat_signal="descent"))
    p = _squat_pushup_poses()
    feed(tr, p["stand_up"], 0, n=40)
    feed(tr, p["stand_down"], 2000, n=8)    # таз на месте (спуск 1.0) — замок не срабатывает
    ev = feed(tr, p["stand_up"], 3000, n=8)
    assert [e.exercise for e in reps(ev)] == ["pushup"]
    assert tr.fsms["pushup"].count == 1
    assert tr.fsms["squat"].count == 0