#!/usr/bin/env python3
"""
Face Interaction Node (voice only, no keyboard / mouse).

- Recognises faces (OpenCV YuNet detector + SFace embeddings) against a local database.
- Stranger: the robot asks by voice for their name (confirmed) and job title ("chức vụ"),
  stores face embeddings + name + title, then serves them straight away.
- Known person, once per turn: greets them by job title and runs the task of that title
  (config/roles.yaml), e.g. boss -> "Chào sếp Thiện!" + wave, janitor -> hand over the
  cleaning tool (red block), customer -> hand over the company product (blue block).
  A turn ends when the person has been out of view for leave_timeout seconds.
- Tasks go to the robot on /robot_task; /robot_task_status (busy / giving / done / failed)
  drives what the robot says while handing things over.

Voice conversations run in a worker thread so face tracking continues while the robot talks.

Key (camera window, for testing): r = reset, forget everybody and start again from scratch.
"""

import os
import queue
import threading
import time
from collections import deque
from dataclasses import replace
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory

from ur3_face_pick.dialog_logic import Action, DialogConfig, DialogManager, FaceObservation
from ur3_face_pick.face_db import SFACE_COSINE_THRESHOLD, FaceDatabase
from ur3_face_pick.roles import OTHER, RoleBook
from ur3_face_pick.speech_parse import parse_name, parse_yes_no
from ur3_face_pick.voice import Listener, Speaker

FONT_PATH = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
ROLE_BGR = {'boss': (0, 200, 255), 'janitor': (40, 40, 220), 'customer': (220, 120, 40)}
YES_NO_HINT = 'Có. Không. Vâng. Đúng rồi. Không phải.'
# Vosk grammar for yes/no questions (fast, restricted vocabulary)
YES_NO_GRAMMAR = ['có', 'có ạ', 'dạ có', 'vâng', 'vâng ạ', 'ừ', 'đúng', 'đúng rồi', 'đúng vậy', 'phải',
                  'được', 'ok', 'không', 'không phải', 'không đúng', 'không muốn', 'sai', 'sai rồi',
                  'thôi', 'chưa']
ROLE_PREFIX_WORDS = ['tôi là', 'mình là', 'em là', 'tôi làm', 'chức vụ của tôi là', 'chức vụ là', 'là']
NAME_HINT = 'Tôi tên là'
ROLE_HINT = 'Chức vụ của tôi là sếp. Lao công. Khách hàng.'


class _Aborted(Exception):
    """The conversation was cancelled by a reset."""


def share_path(*parts: str) -> str:
    """File from the source tree (symlink install) or the package share directory."""
    for base in (os.path.join(os.path.dirname(__file__), '..'), get_package_share_directory('ur3_face_pick')):
        path = os.path.join(base, *parts)
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(os.path.join(*parts))


class InteractionNode(Node):

    def __init__(self):
        super().__init__('interaction_node')
        p = self.declare_parameter
        p('camera_id', 0, ParameterDescriptor(dynamic_typing=True))
        p('frame_width', 640)
        p('frame_height', 480)
        p('rate', 15.0)
        p('db_dir', '~/.ros/ur3_face_pick')
        p('roles_file', '')
        p('match_threshold', SFACE_COSINE_THRESHOLD)
        p('min_face_size', 60)
        p('known_frames', 8)
        p('unknown_frames', 15)
        p('leave_timeout', 3.0)
        p('ask_consent', False)
        p('tts_voice', '')                  # Piper .onnx voice; '' = bundled vi_VN-vais1000-medium
        p('tts_length_scale', 1.0)          # >1 speaks slower
        p('tts_fallback_command', ['spd-say', '-l', 'vi'])
        p('whisper_model', 'small')
        p('mic_device', 'default')
        p('speech_threshold', 400.0)
        p('end_silence', 0.7)
        p('vosk_model', '')                  # '' = bundled models/asr/vosk-model-small-vn-0.4
        p('answer_wait', 7.0)

        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.min_face = int(g('min_face_size'))
        self.answer_wait = float(g('answer_wait'))
        self.ask_consent = bool(g('ask_consent'))

        self.db = FaceDatabase(g('db_dir'), float(g('match_threshold')))
        self.roles = RoleBook.load(g('roles_file') or share_path('config', 'roles.yaml'))
        self.dialog_cfg = DialogConfig(
            known_frames=int(g('known_frames')),
            unknown_frames=int(g('unknown_frames')),
            leave_timeout=float(g('leave_timeout')),
        )
        self.dialog = DialogManager(self.dialog_cfg)
        self.generation = 0          # bumped by a reset: results of older conversations are ignored
        self._job_gen = 0

        self.width, self.height = int(g('frame_width')), int(g('frame_height'))
        self.detector = cv2.FaceDetectorYN.create(
            share_path('models', 'face_detection_yunet_2023mar.onnx'), '', (self.width, self.height), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(share_path('models', 'face_recognition_sface_2021dec.onnx'), '')

        log = self.get_logger().info
        voice = g('tts_voice')
        if not voice:
            try:
                voice = share_path('models', 'tts', 'vi_VN-vais1000-medium.onnx')
            except FileNotFoundError:
                voice = ''
        self.speaker = Speaker(voice, list(g('tts_fallback_command')), float(g('tts_length_scale')), log)
        vosk = g('vosk_model')
        if not vosk:
            try:
                vosk = share_path('models', 'asr', 'vosk-model-small-vn-0.4')
            except FileNotFoundError:
                vosk = ''
        self.listener = Listener(str(g('whisper_model')), str(g('mic_device')),
                                 float(g('speech_threshold')), float(g('end_silence')), log, vosk)
        self.role_grammar = sorted(set(self.roles.keywords() + ROLE_PREFIX_WORDS))

        cam = g('camera_id')
        self.cap = cv2.VideoCapture(int(cam), cv2.CAP_V4L2) if isinstance(cam, int) else cv2.VideoCapture(cam)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open camera {cam}')

        self.font = ImageFont.truetype(FONT_PATH, 20)
        self.font_small = ImageFont.truetype(FONT_PATH, 14)
        self.robot_line = ('', 0.0)    # (text, shown until)
        self.human_line = ('', 0.0)
        self.recent_embeddings: deque = deque(maxlen=30)

        # Worker thread: runs voice conversations / speech; results come back through a queue
        self.jobs: queue.Queue = queue.Queue()      # (kind, payload, generation)
        self.results: queue.Queue = queue.Queue()   # (kind, payload, generation)
        threading.Thread(target=self._worker, daemon=True).start()

        self.task_pub = self.create_publisher(String, '/robot_task', 10)
        self.create_subscription(String, '/robot_task_status', self._on_task_status, 10)
        self.create_timer(1.0 / float(g('rate')), self._step)
        self.get_logger().info(f'Face interaction ready: {len(self.db.people)} known people in {self.db.db_dir}')

    # ------------------------------------------------------------------ voice helpers (worker thread)
    def _check_abort(self) -> None:
        if self._job_gen != self.generation:
            raise _Aborted()

    def _say(self, text: str) -> None:
        self._check_abort()
        if not text:
            return
        self.get_logger().info(f'ROBOT: {text}')
        self.robot_line = (text, time.monotonic() + 8.0)
        self.speaker.say(text)

    def _hear(self, hint: str, grammar=None, whisper_fallback: bool = True, accept=None) -> str:
        self._check_abort()
        text = self.listener.listen(hint, self.answer_wait, grammar, whisper_fallback, accept)
        self._check_abort()
        self.get_logger().info(f'NGƯỜI: {text or "(không nghe rõ)"}')
        self.human_line = (text or '(không nghe rõ)', time.monotonic() + 6.0)
        return text

    def _ask_yes_no(self, question: str, tries: int = 2) -> Optional[bool]:
        self._say(question)
        for i in range(tries):
            answer = parse_yes_no(self._hear(YES_NO_HINT, YES_NO_GRAMMAR, whisper_fallback=False))
            if answer is not None:
                return answer
            if i < tries - 1:
                self._say('Mình chưa nghe rõ. Bạn trả lời có hoặc không nhé.')
        return None

    def _ask_name(self) -> Optional[str]:
        """Ask once; ask again only if nothing usable was heard (no confirmation question)."""
        self._say('Bạn tên là gì?')
        for i in range(2):
            name = parse_name(self._hear(NAME_HINT))
            if name:
                return name
            if i == 0:
                self._say('Tôi chưa nghe rõ, bạn nói lại tên giúp tôi nhé.')
        return None

    def _ask_role(self):
        """(role key, title) or (None, None). No confirmation question."""
        self._say('Chức vụ của bạn là gì?')
        for i in range(2):
            key, title = self.roles.parse(self._hear(
                ROLE_HINT, self.role_grammar,
                accept=lambda t: self.roles.parse(t)[0] not in (None, OTHER)))
            if key is not None:
                return key, title
            if i == 0:
                self._say('Tôi chưa nghe rõ, bạn nói lại chức vụ giúp tôi nhé.')
        return None, None

    def _conversation_enroll(self) -> None:
        """Stranger: name, then job title, then straight to the job-title greeting / task."""
        self.listener.wait_ready()
        if self.ask_consent:
            ok = self._ask_yes_no('Xin chào! Bạn có đồng ý cho tôi ghi nhớ khuôn mặt, tên và chức vụ '
                                  'để lần sau chào bạn không?')
            if not ok:
                self._say('Không sao, tôi sẽ không lưu gì cả.')
                self._result(('enroll_cancelled', None))
                return
        name = self._ask_name()
        key, title = self._ask_role() if name else (None, None)
        if key is None:
            self._say('Tôi chưa nghe rõ, hẹn gặp bạn lần sau.')
            self._result(('enroll_cancelled', None))
            return
        self._result(('enroll_done', (name, key, title)))

    def _conversation_greet(self, face: FaceObservation) -> None:
        if not face.role:
            # Known face from an older database without a job title: ask for it now
            key, title = self._ask_role()
            if key is None:
                self._say(f'Chào {face.name}.')
                self._result(('greeted', ''))
                return
            face = replace(face, role=key, title=title)
            self._result(('role_set', face))
        self._say(self.roles.greet(face.role, face.title, face.name))
        self._result(('greeted', self.roles.task(face.role)))

    def _result(self, item) -> None:
        self.results.put((item[0], item[1], self._job_gen))

    def _worker(self) -> None:
        while True:
            kind, payload, gen = self.jobs.get()
            self._job_gen = gen
            if gen != self.generation:
                continue
            try:
                if kind == 'say':
                    self._say(payload)
                elif kind == 'enroll':
                    self._conversation_enroll()
                elif kind == 'greet':
                    self._conversation_greet(payload)
            except _Aborted:
                continue
            except Exception as e:  # never leave the dialog stuck in TALKING
                self.get_logger().error(f'Conversation error: {e}')
                if kind == 'enroll':
                    self._result(('enroll_cancelled', None))
                elif kind == 'greet':
                    self._result(('greeted', ''))

    # ------------------------------------------------------------------ perception (timer thread)
    def _largest_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        return face if min(face[2], face[3]) >= self.min_face else None

    def _observe(self, frame: np.ndarray, face: Optional[np.ndarray]) -> FaceObservation:
        if face is None:
            return FaceObservation()
        emb = self.recognizer.feature(self.recognizer.alignCrop(frame, face)).reshape(-1).copy()
        person, _ = self.db.match(emb)
        if person is None:
            self.recent_embeddings.append(emb)   # kept for enrolment during the conversation
            return FaceObservation(present=True)
        return FaceObservation(True, person.person_id, person.name, person.role, person.title)

    # ------------------------------------------------------------------ actions / events
    def _execute(self, actions) -> None:
        for action, payload in actions:
            if action == Action.SAY:
                self.jobs.put(('say', payload, self.generation))
            elif action == Action.ENROLL:
                self.jobs.put(('enroll', None, self.generation))
            elif action == Action.GREET:
                self.db.mark_seen(payload.person_id)
                self.jobs.put(('greet', payload, self.generation))
            elif action == Action.TASK:
                self.get_logger().info(f'Robot task: {payload}')
                self.task_pub.publish(String(data=str(payload)))

    def _on_task_status(self, msg: String) -> None:
        self.results.put(('task_status', msg.data.split(':')[0], self.generation))

    def _handle_results(self, now: float) -> None:
        while not self.results.empty():
            kind, payload, gen = self.results.get()
            if gen != self.generation:
                continue                             # from before a reset
            face = self.dialog.current
            if kind == 'enroll_done':
                name, key, title = payload
                embs = list(self.recent_embeddings)
                if not embs:
                    self._execute(self.dialog.enroll_cancelled(now))
                    continue
                idx = np.linspace(0, len(embs) - 1, min(10, len(embs))).astype(int)
                person = self.db.add_person(name, key, title, [embs[i] for i in idx])
                self.recent_embeddings.clear()
                self.get_logger().info(f'Enrolled {person.name} ({person.person_id}): {title} [{key}]')
                new_face = FaceObservation(True, person.person_id, person.name, key, title)
                self._execute(self.dialog.enrolled(now, new_face))
            elif kind == 'enroll_cancelled':
                self.recent_embeddings.clear()
                self._execute(self.dialog.enroll_cancelled(now))
            elif kind == 'role_set':
                self.db.set_role(payload.person_id, payload.role, payload.title)
                self.dialog.current = payload
            elif kind == 'greeted':
                self._execute(self.dialog.greeted(now, payload))
            elif kind == 'task_status' and face is not None:
                if payload == 'giving':
                    self._execute([(Action.SAY, self.roles.give(face.role, face.title, face.name))])
                elif payload == 'done':
                    self._execute([(Action.SAY, self.roles.done(face.role, face.title, face.name))])
                    self._execute(self.dialog.task_finished(now, True))
                elif payload == 'failed':
                    self._execute([(Action.SAY, 'Xin lỗi, mình chưa làm được việc này.')])
                    self._execute(self.dialog.task_finished(now, False))

    def _reset(self) -> None:
        """Forget everybody and start from scratch (testing)."""
        self.generation += 1
        while not self.jobs.empty():
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.db.clear()
        self.dialog = DialogManager(self.dialog_cfg)
        self.recent_embeddings.clear()
        self.human_line = ('', 0.0)
        self.get_logger().info('RESET: all people forgotten, starting from scratch')
        self.jobs.put(('say', 'Mình đã quên hết mọi người, bắt đầu lại từ đầu nhé.', self.generation))

    # ------------------------------------------------------------------ main loop
    def _step(self) -> None:
        ok, frame = self.cap.read() if self.cap.isOpened() else (False, None)
        if not ok or frame is None:
            return
        frame = cv2.flip(frame, 1)
        now = time.monotonic()
        self._handle_results(now)
        face = self._largest_face(frame)
        obs = self._observe(frame, face)
        self._execute(self.dialog.update(now, obs))
        self._draw(frame, face, obs)

    def _draw(self, frame: np.ndarray, face, obs: FaceObservation) -> None:
        view = frame.copy()
        label = None
        if face is not None:
            x, y, w, h = [int(v) for v in face[:4]]
            color = ROLE_BGR.get(obs.role, (60, 180, 60)) if obs.person_id else (0, 200, 255)
            cv2.rectangle(view, (x, y), (x + w, y + h), color, 3)
            if obs.person_id:
                text = f'{obs.name} · {obs.title}' if obs.title else obs.name
            else:
                text = 'Người lạ'
            label = ((x, max(30, y - 30)), text)

        img = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        if label:
            (lx, ly), text = label
            draw.rectangle([lx, ly, lx + draw.textlength(text, font=self.font) + 10, ly + 28], fill=(0, 0, 0))
            draw.text((lx + 5, ly + 3), text, font=self.font, fill=(255, 255, 255))

        status = {DialogManager.SCANNING: 'Đang quan sát', DialogManager.TALKING: 'Đang trò chuyện',
                  DialogManager.BUSY: f'Robot đang làm: {self.dialog.current_task}'}[self.dialog.state]
        draw.rectangle([0, 0, img.width, 26], fill=(0, 0, 0))
        draw.text((8, 5), f'[{self.dialog.state}] {status}   (r: reset)', font=self.font_small, fill=(0, 255, 255))
        if self.listener.listening:
            level = min(1.0, self.listener.level / 3000.0)
            draw.text((img.width - 190, 5), 'ĐANG NGHE', font=self.font_small, fill=(255, 80, 80))
            draw.rectangle([img.width - 100, 8, img.width - 100 + int(90 * level), 20], fill=(255, 80, 80))

        now = time.monotonic()
        lines = []
        if self.human_line[0] and now < self.human_line[1]:
            lines.append(('Bạn: ' + self.human_line[0], (150, 255, 150)))
        if self.robot_line[0] and now < self.robot_line[1]:
            lines.append(('Robot: ' + self.robot_line[0], (255, 255, 255)))
        y = img.height - 6
        for text, fill in reversed(lines):
            for chunk in reversed(self._wrap(draw, text, img.width - 16)):
                y -= 26
                draw.rectangle([0, y - 2, img.width, y + 24], fill=(0, 0, 0))
                draw.text((8, y), chunk, font=self.font, fill=fill)
        cv2.imshow('UR3 Face Pick', cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        if (cv2.waitKey(1) & 0xFF) == ord('r'):
            self._reset()

    def _wrap(self, draw, text: str, width: int):
        out, line = [], ''
        for word in text.split():
            trial = f'{line} {word}'.strip()
            if draw.textlength(trial, font=self.font) > width and line:
                out.append(line)
                line = word
            else:
                line = trial
        return out + [line] if line else out

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = InteractionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
