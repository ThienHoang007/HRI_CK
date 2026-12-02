#!/usr/bin/env bash
# Download the models used by ur3_face_pick into models/ (they are not stored in git).
#   - YuNet face detector + SFace face recognizer (OpenCV Zoo)
#   - Piper Vietnamese voice vi_VN-vais1000-medium (robot speech)
#   - Vosk small Vietnamese model (fast speech recognition)
# The Whisper model (names) is downloaded automatically by faster-whisper on first use.
set -euo pipefail
cd "$(dirname "$0")/../models"

fetch() {  # fetch <url> <file>
  if [ -s "$2" ]; then echo "ok      $2"; return; fi
  echo "tải     $2"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

fetch https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
      face_detection_yunet_2023mar.onnx
fetch https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx \
      face_recognition_sface_2021dec.onnx

mkdir -p tts
PIPER=https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium
fetch "$PIPER/vi_VN-vais1000-medium.onnx"      tts/vi_VN-vais1000-medium.onnx
fetch "$PIPER/vi_VN-vais1000-medium.onnx.json" tts/vi_VN-vais1000-medium.onnx.json

mkdir -p asr
if [ -d asr/vosk-model-small-vn-0.4 ]; then
  echo "ok      asr/vosk-model-small-vn-0.4"
else
  fetch https://alphacephei.com/vosk/models/vosk-model-small-vn-0.4.zip asr/vosk-vn.zip
  python3 -m zipfile -e asr/vosk-vn.zip asr/ && rm asr/vosk-vn.zip
fi
echo "Xong. Nhớ build lại: cd ~/ros2_ws && colcon build --packages-select ur3_face_pick --symlink-install"
