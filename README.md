# ur3_face_pick — Robot UR3 nhận diện người, hỏi chức vụ và phục vụ bằng giọng nói

Đây là đề tài **tương tác người – robot (HRI)** chạy trên ROS 2 Humble. Cánh tay **UR3e** dùng camera để **nhận diện khuôn mặt**
và **nói chuyện bằng tiếng Việt**. Khi gặp người lạ, robot hỏi tên và chức vụ rồi ghi nhớ. Từ đó robot **phục vụ đúng theo
chức vụ**: chào sếp kèm vẫy tay, đưa dụng cụ vệ sinh cho lao công, đưa sản phẩm cho khách hàng. Toàn bộ chạy được trên mô phỏng
**Gazebo Classic**. Robot gắp vật **hoàn toàn bằng vật lý**, chuyển động **có kiểm tra va chạm bằng MoveIt**, và mọi thứ chạy
**offline** (không gửi ảnh hay giọng nói ra Internet).

## Robot làm gì

| Người đứng trước camera | Robot nói | Robot làm |
| :--- | :--- | :--- |
| **Người lạ** | "Bạn tên là gì?" → "Chức vụ của bạn là gì?" | Ghi nhớ khuôn mặt, tên, chức vụ, rồi phục vụ ngay như dưới |
| **Sếp** | "Chào sếp *Thiện*." | Vẫy tay chào |
| **Lao công** | "Tôi sẽ lấy dụng cụ vệ sinh cho bạn." → "Dụng cụ vệ sinh của bạn đây." | Gắp **khối đỏ** và đưa cho người |
| **Khách hàng** | "Tôi sẽ lấy sản phẩm cho bạn." → "Sản phẩm mà bạn đã đặt đây." | Gắp **khối xanh** và đưa cho người |

- Mỗi người được phục vụ **một lần mỗi lượt**. Lượt kết thúc khi người đó rời khỏi camera quá 3 giây; quay lại là lượt mới.
- Giao tiếp hoàn toàn bằng giọng nói. Phím duy nhất là **`r`** trên cửa sổ camera, dùng để **reset** khi test (xoá mọi người đã nhớ).
- Câu nói, từ khoá và việc làm của từng chức vụ nằm trong `config/roles.yaml`; thêm chức vụ mới không cần sửa code.

## Kiến trúc

```
Webcam ─► interaction_node ──/robot_task (wave | pick:<màu>)──► pick_node ──► MoveIt (OMPL + đường thẳng, tránh va chạm)
 Micro ─►  │ YuNet + SFace: nhận diện khuôn mặt                   │        ├─► joint_trajectory_controller (UR3e)
 Loa  ◄──  │ FaceDatabase: tên + chức vụ (~/.ros/ur3_face_pick)    │        └─► gripper_effort_controller (tay kẹp)
           │ RoleBook (roles.yaml) · DialogManager (lượt)         │
           │ Piper (nói) · Vosk + Whisper (nghe)                   │
           ◄──────/robot_task_status (busy/giving/done/failed)────┘
```

| Thành phần | Công nghệ |
| :--- | :--- |
| Nhận diện khuôn mặt | OpenCV **YuNet** (phát hiện) + **SFace** (vector 128 chiều, so khớp cosine ≥ 0.363) |
| Robot nói | **Piper** giọng `vi_VN-vais1000-medium` (offline, tự nhiên) |
| Robot nghe | **Vosk** cho có/không và chức vụ (~0.05 s); **faster-whisper** cho tên (từ vựng mở) |
| Chuyển động | **MoveIt 2**: planner OMPL cho quãng dài, đường Descartes khi hạ và nhấc khối, có sàn trong môi trường lập kế hoạch |
| Mô phỏng | **Gazebo Classic 11** (ODE), UR3e + tay kẹp song song 2 ngón điều khiển bằng lực |
| Kẹp vật | Thuần vật lý: ngón kẹp ép 20 N, khối 50 g được giữ bằng ma sát; cánh tay điều khiển bằng vận tốc |

## Yêu cầu

- Ubuntu 22.04, **ROS 2 Humble** (bản Desktop)
- Webcam, micro và loa
- Máy chỉ có CPU vẫn chạy được (đã thử trên Ryzen 5 3500U)

## Cài đặt

### 1. Gói ROS 2 (cần sudo)
```bash
sudo apt update
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros2-control \
  ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-moveit \
  ros-humble-ur-description ros-humble-ur-moveit-config ros-humble-xacro \
  python3-pip alsa-utils git curl
```

### 2. Workspace và mã nguồn
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/ThienHoang007/HRI_CK.git ur3_face_pick
git clone -b humble https://github.com/PickNikRobotics/ros2_robotiq_gripper.git   # mô tả tay kẹp Robotiq
```

### 3. Thư viện Python
```bash
pip3 install --user -r ~/ros2_ws/src/ur3_face_pick/requirements.txt
```

### 4. Tải model (khoảng 150 MB; không lưu trong git)
```bash
~/ros2_ws/src/ur3_face_pick/scripts/download_models.sh
```
Script tải YuNet, SFace, giọng Piper và model Vosk tiếng Việt vào `models/`. Model Whisper `small` (khoảng 480 MB) được
faster-whisper **tự tải ở lần chạy đầu tiên**.

### 5. Build
```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select robotiq_description ur3_face_pick --symlink-install
source install/setup.bash
```

### 6. Micro
Kiểm tra micro không bị tắt tiếng và âm lượng thu đủ lớn:
```bash
pactl set-source-mute @DEFAULT_SOURCE@ 0 && pactl set-source-volume @DEFAULT_SOURCE@ 70%
```

## Chạy

Mở 2 terminal, mỗi terminal chạy `source ~/ros2_ws/install/setup.bash` trước:

```bash
# Terminal 1: Gazebo Classic + MoveIt + RViz + UR3e + 4 khối màu
ros2 launch ur3_face_pick sim_classic.launch.py
```
```bash
# Terminal 2 (khi robot đã về tư thế sẵn sàng): camera + giọng nói + nhiệm vụ robot
ros2 launch ur3_face_pick face_pick.launch.py
```

Rồi đứng trước camera. Trả lời khi màn hình hiện **ĐANG NGHE**, nói rõ và ngắn ("Thiện", "Lao công"...).
Bấm **`r`** trên cửa sổ camera để quên mọi người và test lại từ đầu.

Tuỳ chọn:
- `sim_classic.launch.py gazebo_gui:=false`: không mở cửa sổ Gazebo, chỉ xem trên RViz (nhẹ hơn).
- `sim_classic.launch.py world_file:=face_pick_dart.world`: dùng engine vật lý DART (chậm hơn khoảng 3 lần).
- Chỉ thử robot, không cần camera:
  ```bash
  ros2 topic pub --once /robot_task std_msgs/msg/String "{data: wave}"       # hoặc pick:red, pick:blue
  ```

## Cấu hình

| File | Nội dung |
| :--- | :--- |
| `config/roles.yaml` | Chức vụ: từ khoá nhận diện, câu chào, việc làm (`wave`, `pick:<màu>`), câu nói khi đưa đồ |
| `config/face_pick_params.yaml` | Camera, ngưỡng nhận diện, thời gian lượt, giọng nói, tốc độ robot, lực kẹp, độ cao gắp |
| `config/blocks.yaml` | Vị trí các khối màu (hệ `base_link`) |

Một số tham số hay chỉnh: `leave_timeout` (giây rời camera thì hết lượt), `ask_consent` (hỏi xin phép trước khi ghi nhớ khuôn
mặt), `tts_length_scale` (tốc độ nói), `speech_threshold` (độ nhạy micro), `grip_force` (lực kẹp), `velocity_scaling` (tốc độ robot).

## Robot thật

1. Chạy `ur_robot_driver` và `ur_moveit_config` thay cho `sim_classic.launch.py`.
2. Chạy `face_pick.launch.py use_sim_time:=false`.
3. Trong `face_pick_params.yaml`, đặt:
   - `gripper_mode: action`, `gripper_closed: 0.79`, `grasp_offset: 0.16` (Robotiq 2F-85)
   - `restock_blocks: false`, `sim_backend: ""`
4. Đo lại vị trí các khối trong `config/blocks.yaml`.

**Luôn có người cầm nút dừng khẩn cấp (E-Stop) khi chạy robot thật.**

## Xử lý lỗi thường gặp

| Hiện tượng | Cách xử lý |
| :--- | :--- |
| `gzserver` thoát ngay (exit code 255), "Entity ur already exists" | Còn Gazebo cũ chạy ngầm: `pkill -9 gzserver; pkill -9 gzclient` rồi chạy lại |
| Bộ điều khiển không lên ("Could not contact service /controller_manager") | Xem log `gazebo_ros2_control`. Chú thích trong URDF/SRDF **không được có dấu `: `** vì ROS đọc mô tả robot như YAML |
| Robot không nghe thấy gì | Micro đang tắt tiếng hoặc chọn sai thiết bị: kiểm tra `pactl`, tham số `mic_device`, `speech_threshold` |
| Gazebo Classic khởi động rất lâu | Máy không có mạng mà world gọi model online; world của project đã khai báo sẵn mặt sàn và ánh sáng |
| `pytest` lỗi `_pytest.scope` | Plugin `anyio` không tương thích; `setup.cfg` đã tắt bằng `-p no:anyio` |

## Cấu trúc thư mục

```
ur3_face_pick/
├── ur3_face_pick/            # mã nguồn Python
│   ├── interaction_node.py   # camera, nhận diện, hội thoại
│   ├── pick_node.py          # nhiệm vụ robot (vẫy tay, gắp và đưa đồ), MoveIt
│   ├── dialog_logic.py       # máy trạng thái lượt
│   ├── roles.py              # chức vụ → câu nói và việc làm
│   ├── face_db.py            # cơ sở dữ liệu khuôn mặt
│   ├── voice.py              # Piper / Vosk / Whisper
│   ├── speech_parse.py       # hiểu câu trả lời tiếng Việt
│   └── spawn_blocks.py       # tạo khối màu trong Gazebo
├── launch/                   # sim_classic, face_pick, sim (Gazebo Fortress)
├── config/                   # roles, tham số, bộ điều khiển, khối
├── urdf/  srdf/  worlds/  rviz/
├── models/                   # model tải bằng scripts/download_models.sh
├── scripts/download_models.sh
├── test/                     # unit test (pytest)
└── requirements.txt
```

## Test
```bash
cd ~/ros2_ws/src/ur3_face_pick && python3 -m pytest test -v
```

## Quyền riêng tư
Robot chỉ lưu **vector đặc trưng khuôn mặt** (không lưu ảnh), tên và chức vụ, trên máy tại `~/.ros/ur3_face_pick`.
Bấm `r` hoặc xoá thư mục đó để xoá toàn bộ. Đặt `ask_consent: true` để robot hỏi xin phép trước khi ghi nhớ một người mới.

## Giấy phép
Apache-2.0
