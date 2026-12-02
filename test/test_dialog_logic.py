"""Unit tests for the turn-based interaction state machine."""

from ur3_face_pick.dialog_logic import (
    STRANGER, Action, DialogConfig, DialogManager as DM, FaceObservation,
)

CFG = DialogConfig(known_frames=3, unknown_frames=4, leave_timeout=3.0)
SON = FaceObservation(True, 'p1', 'Sơn', 'janitor', 'lao công')
THIEN = FaceObservation(True, 'p2', 'Thiện', 'boss', 'sếp')
STRANGER_FACE = FaceObservation(True)
NOBODY = FaceObservation()
DT = 0.1


def feed(dm, obs, seconds, t0=0.0):
    out, t = [], t0
    for _ in range(int(round(seconds / DT))):
        t += DT
        out += dm.update(t, obs)
    return out, t


def kinds(actions):
    return [a for a, _ in actions]


def test_stranger_enrol_then_served_immediately():
    dm = DM(CFG)
    out, t = feed(dm, STRANGER_FACE, 0.4)
    assert kinds(out) == [Action.ENROLL] and dm.state == DM.TALKING
    out = dm.enrolled(t, SON)
    assert out == [(Action.GREET, SON)] and dm.state == DM.TALKING
    out = dm.greeted(t, 'pick:red')
    assert out == [(Action.TASK, 'pick:red')] and dm.state == DM.BUSY
    dm.task_finished(t, True)
    out, t = feed(dm, SON, 10.0, t)                 # same turn: not served again
    assert out == [] and dm.state == DM.SCANNING


def test_declined_stranger_waits_for_a_new_turn():
    dm = DM(CFG)
    _, t = feed(dm, STRANGER_FACE, 0.4)
    dm.enroll_cancelled(t)
    out, t = feed(dm, STRANGER_FACE, 10.0, t)
    assert out == []
    _, t = feed(dm, NOBODY, 3.5, t)                 # out of view > leave_timeout
    assert not dm.in_turn(STRANGER)
    out, _ = feed(dm, STRANGER_FACE, 0.4, t)
    assert kinds(out) == [Action.ENROLL]


def test_boss_greeting_wave_and_new_turn():
    dm = DM(CFG)
    out, t = feed(dm, THIEN, 0.3)
    assert out == [(Action.GREET, THIEN)]
    assert dm.greeted(t, 'wave') == [(Action.TASK, 'wave')]
    out, t = feed(dm, THIEN, 5.0, t)                # nothing new while busy
    assert out == []
    dm.task_finished(t, True)
    _, t = feed(dm, NOBODY, 3.5, t)                 # leaves ...
    out, _ = feed(dm, THIEN, 0.3, t)                # ... comes back: new turn
    assert out == [(Action.GREET, THIEN)]


def test_greeting_without_task_returns_to_scanning():
    dm = DM(CFG)
    _, t = feed(dm, THIEN, 0.3)
    assert dm.greeted(t, '') == [] and dm.state == DM.SCANNING


def test_brief_dropout_does_not_end_the_turn():
    dm = DM(CFG)
    _, t = feed(dm, SON, 0.3)
    dm.greeted(t, '')
    _, t = feed(dm, NOBODY, 1.0, t)                 # detector misses the face for 1 s
    out, _ = feed(dm, SON, 2.0, t)
    assert out == []


def test_two_people_have_separate_turns():
    dm = DM(CFG)
    _, t = feed(dm, SON, 0.3)
    dm.greeted(t, '')
    out, _ = feed(dm, THIEN, 0.3, t)
    assert out == [(Action.GREET, THIEN)]


def test_looking_away_during_the_task_does_not_start_a_new_turn():
    dm = DM(CFG)
    _, t = feed(dm, THIEN, 0.3)
    dm.greeted(t, 'wave')
    _, t = feed(dm, NOBODY, 20.0, t)                # watches the robot instead of the camera
    out, t = feed(dm, THIEN, 1.0, t)
    assert out == []                                # still busy, same turn
    dm.task_finished(t, True)
    out, t = feed(dm, THIEN, 5.0, t)                # task done, still there: not greeted again
    assert out == []
    _, t = feed(dm, NOBODY, 3.5, t)                 # really leaves
    out, _ = feed(dm, THIEN, 0.3, t)
    assert out == [(Action.GREET, THIEN)]


def test_stranger_turn_survives_a_long_enrolment_conversation():
    dm = DM(CFG)
    _, t = feed(dm, STRANGER_FACE, 0.4)
    _, t = feed(dm, NOBODY, 10.0, t)                # looks away while answering
    dm.enroll_cancelled(t)
    out, _ = feed(dm, STRANGER_FACE, 1.0, t)        # same turn: not asked again
    assert out == []
