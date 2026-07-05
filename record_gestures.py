"""
record_gestures.py

说明：使用摄像头 + MediaPipe Hands 录制手势关键点。按键操作：
- r : 开始/停止录制当前样本
- s : 保存当前样本为 .npz（包含 frames 列表与 label）
- q : 退出

保存格式：dataset_npz/<label>_<timestamp>_<idx>.npz
每个样本保存 keys: frames (list of T arrays), label (string)
每帧的数组为固定 2 x 21 x 3，按 x 坐标排序（左手、右手），若某手不存在则全 0 填充。
"""

import cv2, os, time
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

OUT_DIR = "dataset_npz"
os.makedirs(OUT_DIR, exist_ok=True)

label = input("Label for this recording session (e.g. thumbs_up): ").strip()
sample_idx = 0

cap = cv2.VideoCapture(0)
recording = False
frames = []

print("Controls: r start/stop recording sample, s save sample, q quit")

while True:
    ret, img = cap.read()
    if not ret:
        break
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    # prepare per-frame fixed shape 2 x 21 x 3
    frame_arr = np.zeros((2,21,3), dtype=np.float32)
    if res.multi_hand_landmarks:
        # collect landmarks and handedness
        hands_list = []
        for i, lm in enumerate(res.multi_hand_landmarks):
            arr = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            hands_list.append(arr)
            mp_drawing.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)
        # sort by mean x to have deterministic order (left then right in image coords)
        hands_list = sorted(hands_list, key=lambda x: x[:,0].mean())
        for i, h in enumerate(hands_list[:2]):
            frame_arr[i] = h

    if recording:
        frames.append(frame_arr)

    cv2.putText(img, f"Recording: {recording} Frames: {len(frames)}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0) if recording else (0,0,255), 2)
    cv2.imshow("cam", img)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('r'):
        recording = not recording
        if not recording:
            print("Stopped. Frames collected:", len(frames))
    elif k == ord('s'):
        if len(frames) == 0:
            print("No frames to save.")
            continue
        fname = f"{label}_{int(time.time())}_{sample_idx}.npz"
        np.savez(os.path.join(OUT_DIR, fname), frames=frames, label=label)
        print("Saved", fname)
        sample_idx += 1
        frames = []
    elif k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
