"""
Interaction state machine (ROS-independent, unit-testable).

Turns ("lượt"): a person's turn starts when their face appears and ends when it has been out of
view for more than `leave_timeout` seconds. The robot serves each person at most once per turn;
leaving and coming back starts a new turn. While the robot is talking to or working for someone,
their turn never ends (they may look away at the robot), so they are not served twice.

    SCANNING --stranger seen steadily--> TALKING (voice: name + job title)
                                              |-- enrolled --> TALKING (greet by job title)
    SCANNING --known person seen steadily--> TALKING (greet by job title; asks the title if unknown)
    TALKING --greeted, task (wave / pick:<colour>)--> BUSY --task finished--> SCANNING
    TALKING --greeted, no task / enrolment declined--> SCANNING

The node feeds one FaceObservation per camera frame plus conversation / task results, and
executes the returned actions (the voice conversations and robot tasks run outside this class).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

COLOR_NAMES_VI = {
    'red': 'đỏ',
    'green': 'xanh lá',
    'blue': 'xanh dương',
    'yellow': 'vàng',
}

STRANGER = '__stranger__'


def color_vi(color: str) -> str:
    return COLOR_NAMES_VI.get(color, color)


@dataclass
class FaceObservation:
    present: bool = False
    person_id: Optional[str] = None   # None = stranger (or nobody if present is False)
    name: str = ''
    role: str = ''                    # role key ('' = not asked yet)
    title: str = ''                   # spoken job title


@dataclass
class DialogConfig:
    known_frames: int = 8         # consecutive frames of the same person before greeting
    unknown_frames: int = 15      # consecutive stranger frames before getting acquainted
    leave_timeout: float = 3.0    # out of view this long = the person left, their turn ends [s]


class Action:
    SAY = 'say'          # payload: text
    ENROLL = 'enroll'    # payload: None -> voice conversation: name + job title
    GREET = 'greet'      # payload: FaceObservation -> greet by job title (asks it if unknown)
    TASK = 'task'        # payload: 'wave' | 'pick:<colour>'


class DialogManager:
    SCANNING = 'SCANNING'
    TALKING = 'TALKING'
    BUSY = 'BUSY'

    def __init__(self, cfg: Optional[DialogConfig] = None):
        self.cfg = cfg or DialogConfig()
        self.state = self.SCANNING
        self.t_state = 0.0
        self._streak_key: Optional[str] = None
        self._streak = 0
        self._last_seen: Dict[str, float] = {}   # key -> last time seen (person_id or STRANGER)
        self._served: Set[str] = set()           # keys already served during their current turn
        self.current: Optional[FaceObservation] = None
        self.current_task = ''
        self._active_key: Optional[str] = None   # person being talked to / served right now

    def _goto(self, state: str, t: float) -> None:
        self.state = state
        self.t_state = t
        if state == self.SCANNING:
            # Their turn continues from now: it ends leave_timeout after they are last seen
            if self._active_key is not None and self._active_key in self._last_seen:
                self._last_seen[self._active_key] = max(self._last_seen[self._active_key], t)
            self._active_key = None

    def in_turn(self, key: str) -> bool:
        return key in self._last_seen

    def served(self, key: str) -> bool:
        return key in self._served

    # ------------------------------------------------------------------ per frame
    def update(self, t: float, face: FaceObservation) -> List[Tuple[str, object]]:
        key = None
        if face.present:
            key = face.person_id or STRANGER
            self._last_seen[key] = t

        # End the turn of everyone who has been out of view long enough (never the person the
        # robot is busy with)
        for k in [k for k, seen in self._last_seen.items()
                  if t - seen > self.cfg.leave_timeout and k != self._active_key]:
            del self._last_seen[k]
            self._served.discard(k)

        if key is None:
            self._streak_key, self._streak = None, 0
            return []
        if key == self._streak_key:
            self._streak += 1
        else:
            self._streak_key, self._streak = key, 1

        if self.state != self.SCANNING or key in self._served:
            return []

        if key == STRANGER and self._streak >= self.cfg.unknown_frames:
            self._served.add(STRANGER)
            self._active_key = STRANGER
            self._goto(self.TALKING, t)
            return [(Action.ENROLL, None)]
        if key != STRANGER and self._streak >= self.cfg.known_frames:
            self._served.add(key)
            self.current = face
            self._active_key = key
            self._goto(self.TALKING, t)
            return [(Action.GREET, face)]
        return []

    # ------------------------------------------------------------------ conversation results
    def enrolled(self, t: float, face: FaceObservation) -> List[Tuple[str, object]]:
        """A stranger told their name and job title: serve them right away."""
        self._served.add(face.person_id)
        self._last_seen[face.person_id] = t
        self.current = face
        self._active_key = face.person_id
        self._goto(self.TALKING, t)
        return [(Action.GREET, face)]

    def enroll_cancelled(self, t: float) -> List[Tuple[str, object]]:
        """Declined or not understood: do not ask this stranger again until they leave."""
        self._goto(self.SCANNING, t)
        return []

    def greeted(self, t: float, task: str) -> List[Tuple[str, object]]:
        """Greeting said; run the job-title task if there is one."""
        if self.state != self.TALKING:
            return []
        if task:
            self.current_task = task
            self._goto(self.BUSY, t)
            return [(Action.TASK, task)]
        self._goto(self.SCANNING, t)
        return []

    def task_finished(self, t: float, ok: bool) -> List[Tuple[str, object]]:
        if self.state != self.BUSY:
            return []
        self.current_task = ''
        self._goto(self.SCANNING, t)
        return []
