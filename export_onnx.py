"""
export_onnx.py
示例：把训练好的模型导出为 ONNX（需已训练并存在 gesture_lstm.pt）
"""
import torch
from model import GestureLSTM

model = GestureLSTM(input_size=126, num_classes=5)  # num_classes 仅为示例，请改为实际
state = torch.load('gesture_lstm.pt', map_location='cpu')
model.load_state_dict(state)
model.eval()

dummy = torch.randn(1, 64, 126)
torch.onnx.export(model, dummy, 'gesture.onnx', input_names=['input'], output_names=['output'], opset_version=11)
print('Exported gesture.onnx')
