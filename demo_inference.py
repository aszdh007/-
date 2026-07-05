"""
demo_inference.py

实时摄像头推理示例：使用 MediaPipe 提取手关键点并调用训练好的 PyTorch 模型进行分类。
要求：已训练并保存 gesture_lstm.pt
"""
import cv2, numpy as np, torch
import mediapipe as mp
from model import GestureLSTM

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# num_classes unknown at this point; we'll load state and infer
state = torch.load('gesture_lstm.pt', map_location=device)
# try to infer num_classes from state keys for fc final layer
# fallback to 5
num_classes = state[list(state.keys())[-1]].shape[0] if False else None

# Instead, user should set the number of classes in code or load a model built same way
# For simplicity we assume 5 classes here; change if needed.
NUM_CLASSES = 5
model = GestureLSTM(input_size=126, num_classes=NUM_CLASSES).to(device)
try:
    model.load_state_dict(state)
except Exception as e:
    print('Failed to load state directly, ensure model num_classes matches. Error:', e)
model.eval()

cap = cv2.VideoCapture(0)
seq = []  # rolling buffer of frames
MAX_LEN = 64

def frame_to_array(res):
    arr = np.zeros((2,21,3), dtype=np.float32)
    if res.multi_hand_landmarks:
        hands_list = []
        for lm in res.multi_hand_landmarks:
            a = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            hands_list.append(a)
        hands_list = sorted(hands_list, key=lambda x: x[:,0].mean())
        for i,h in enumerate(hands_list[:2]):
            arr[i] = h
    return arr

while True:
    ret, img = cap.read()
    if not ret:
        break
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)
    a = frame_to_array(res)
    seq.append(a)
    if len(seq) > MAX_LEN:
        seq.pop(0)

    display = img.copy()
    if res.multi_hand_landmarks:
        for lm in res.multi_hand_landmarks:
            mp_drawing.draw_landmarks(display, lm, mp_hands.HAND_CONNECTIONS)

    # when buffer full, run inference
    if len(seq) == MAX_LEN:
        s = np.stack(seq)  # T x 2 x 21 x 3
        # normalize similar to preprocess
        s = s - s[:,:,0:1,:]
        # scale
        d = np.linalg.norm(s.reshape(s.shape[0], -1), axis=1).max()
        if d < 1e-6: d = 1.0
        s = s / d
        s = s.reshape(1, MAX_LEN, -1).astype('float32')
        x = torch.from_numpy(s).to(device)
        with torch.no_grad():
            out = model(x)
            pred = out.argmax(dim=1).item()
        cv2.putText(display, f'Pred: {pred}', (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)

    cv2.imshow('demo', display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
