"""
Vietnamese speech in and out.

Speaker:  Piper neural TTS with a Vietnamese voice (natural, offline), played with aplay.
          Falls back to espeak-ng (spd-say) if Piper or the voice model is missing.
          say() blocks until the audio has finished, so the microphone never hears the robot.
Listener: arecord (16 kHz mono) + energy-based voice activity detection to cut one utterance.
          Short answers with a known vocabulary (yes/no, job titles) are recognised by Vosk with a
          grammar: ~50 ms after the person stops talking. Free answers (names, unknown titles) go
          to faster-whisper: more accurate on open vocabulary but ~10 s on a laptop CPU, because
          Whisper always processes a 30 s window.
"""

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import Callable, List, Optional

import numpy as np

from ur3_face_pick.speech_parse import is_hallucination

SAMPLE_RATE = 16000
CHUNK = 480  # 30 ms


class Speaker:

    def __init__(self, piper_model: str = '', fallback_command: Optional[List[str]] = None,
                 length_scale: float = 1.0, log: Callable[[str], None] = print):
        self.log = log
        self.voice = None
        self.syn_config = None
        if piper_model and os.path.exists(piper_model):
            try:
                from piper import PiperVoice, SynthesisConfig
                self.voice = PiperVoice.load(piper_model)
                self.syn_config = SynthesisConfig(length_scale=length_scale)
                log(f'Robot voice: Piper ({os.path.basename(piper_model)})')
            except Exception as e:
                log(f'Piper unavailable ({e}), falling back to espeak-ng')
        self.command = list(fallback_command or ['spd-say', '-l', 'vi'])
        self.fallback_ok = shutil.which(self.command[0]) is not None
        if self.voice is None and not self.fallback_ok:
            log('No text-to-speech available: robot speech is shown as subtitles only')
        self._wav = os.path.join(tempfile.gettempdir(), f'ur3_face_pick_tts_{os.getpid()}.wav')

    def say(self, text: str) -> None:
        """Speak and block until finished."""
        try:
            if self.voice is not None:
                with wave.open(self._wav, 'wb') as w:
                    self.voice.synthesize_wav(text, w, syn_config=self.syn_config)
                subprocess.run(['aplay', '-q', self._wav], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=60)
            elif self.fallback_ok:
                subprocess.run(self.command + ['-w', text], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=60)
            else:
                time.sleep(0.05 * len(text))   # roughly the time it would take to say it
        except (OSError, subprocess.TimeoutExpired) as e:
            self.log(f'TTS failed: {e}')


class Listener:

    def __init__(self, model_size: str = 'small', mic_device: str = 'default',
                 speech_threshold: float = 400.0, end_silence: float = 0.7,
                 log: Callable[[str], None] = print, vosk_model: str = ''):
        self.model_size = model_size
        self.mic_device = mic_device
        self.speech_threshold = speech_threshold
        self.end_silence = end_silence
        self.log = log
        self.model = None
        self.listening = False      # for the GUI microphone indicator
        self.level = 0.0            # current input RMS, for the GUI
        self._loaded = threading.Event()
        self.vosk = None
        if vosk_model and os.path.isdir(vosk_model):
            try:
                from vosk import Model, SetLogLevel
                SetLogLevel(-1)
                self.vosk = Model(vosk_model)
                log(f'Fast recogniser ready (Vosk {os.path.basename(vosk_model)})')
            except Exception as e:
                log(f'Vosk unavailable ({e}): every answer goes to Whisper (slow)')
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            from faster_whisper import WhisperModel
            t0 = time.time()
            self.model = WhisperModel(self.model_size, device='cpu', compute_type='int8')
            self.log(f'Speech recogniser ready (whisper {self.model_size}, {time.time() - t0:.1f} s)')
        except Exception as e:
            self.log(f'Could not load faster-whisper: {e}')
        finally:
            self._loaded.set()

    def wait_ready(self, timeout: float = 120.0) -> bool:
        return self._loaded.wait(timeout) and self.model is not None

    # ------------------------------------------------------------------ recording
    def record(self, wait_for_speech: float = 7.0, max_utterance: float = 8.0) -> Optional[np.ndarray]:
        """Record one utterance; None if nobody starts speaking within wait_for_speech seconds."""
        proc = subprocess.Popen(
            ['arecord', '-q', '-D', self.mic_device, '-f', 'S16_LE', '-r', str(SAMPLE_RATE),
             '-c', '1', '-t', 'raw'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.listening = True
        chunks: List[np.ndarray] = []
        preroll: List[np.ndarray] = []
        noise = []
        speaking, loud_run, quiet_time = False, 0, 0.0
        t_start = time.time()
        try:
            while True:
                raw = proc.stdout.read(CHUNK * 2)
                if not raw or len(raw) < CHUNK * 2:
                    return None
                x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(x * x)))
                self.level = rms
                elapsed = time.time() - t_start
                if elapsed < 0.3:                       # calibrate background noise
                    noise.append(rms)
                    continue
                threshold = max(self.speech_threshold, 3.0 * float(np.median(noise)))
                if not speaking:
                    preroll = (preroll + [x])[-10:]     # keep 0.3 s before speech onset
                    loud_run = loud_run + 1 if rms > threshold else 0
                    if loud_run >= 3:
                        speaking = True
                        chunks = list(preroll)
                    elif elapsed > wait_for_speech:
                        return None
                    continue
                chunks.append(x)
                quiet_time = quiet_time + CHUNK / SAMPLE_RATE if rms < threshold else 0.0
                if quiet_time >= self.end_silence or len(chunks) * CHUNK / SAMPLE_RATE > max_utterance:
                    break
        finally:
            self.listening = False
            self.level = 0.0
            proc.terminate()
            proc.wait(timeout=2)
        return np.concatenate(chunks) / 32768.0

    # ------------------------------------------------------------------ recognition
    def transcribe(self, audio: np.ndarray, hint: str = '') -> str:
        if self.model is None:
            return ''
        segments, _ = self.model.transcribe(
            audio.astype(np.float32), language='vi', beam_size=3, vad_filter=True,
            condition_on_previous_text=False, initial_prompt=hint or None)
        text = ' '.join(s.text for s in segments if s.no_speech_prob < 0.6).strip()
        return '' if is_hallucination(text) else text

    def recognize_grammar(self, audio: np.ndarray, phrases: List[str]) -> str:
        """Vosk restricted to the given phrases; '' if nothing in the list was said."""
        if self.vosk is None:
            return ''
        from vosk import KaldiRecognizer
        rec = KaldiRecognizer(self.vosk, SAMPLE_RATE, json.dumps(list(phrases) + ['[unk]'], ensure_ascii=False))
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        rec.AcceptWaveform(pcm)
        text = json.loads(rec.FinalResult()).get('text', '')
        return ' '.join(w for w in text.split() if w != '[unk]').strip()

    def listen(self, hint: str = '', wait_for_speech: float = 7.0,
               grammar: Optional[List[str]] = None, whisper_fallback: bool = True,
               accept: Optional[Callable[[str], bool]] = None) -> str:
        """
        Record one answer and return its text ('' if silence or not understood).
        With a grammar, Vosk answers almost instantly; Whisper is used when there is no grammar,
        or as a fallback when the answer is not in the grammar (if whisper_fallback). `accept`
        decides whether a grammar result is usable (e.g. it must contain a job title).
        """
        if grammar and self.vosk is not None:
            audio = self.record(wait_for_speech)
            if audio is None:
                return ''
            t0 = time.time()
            text = self.recognize_grammar(audio, grammar)
            self.log(f'Vosk: "{text}" ({(time.time() - t0) * 1000:.0f} ms)')
            usable = bool(text) and (accept is None or accept(text))
            if usable or not whisper_fallback:
                return text if usable else ''
        else:
            if not self.wait_ready():
                return ''
            audio = self.record(wait_for_speech)
            if audio is None:
                return ''
        if not self.wait_ready():
            return ''
        t0 = time.time()
        text = self.transcribe(audio, hint)
        self.log(f'Whisper: "{text}" ({time.time() - t0:.1f} s)')
        return text
