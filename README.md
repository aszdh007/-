# 手势识别（MediaPipe + PyTorch）

本仓库实现一个基于摄像头与 MediaPipe 手关键点的手势识别端到端工程，包含数据采集、预处理、训练、导出和实时推理示例，默认支持双手（最多 2 只手）。

主要文件
- record_gestures.py：使用摄像头 + MediaPipe 录制并保存关键点样本（支持双手，保存为 .npz）。
- preprocess.py：把录制的原始 frames (.npz) 填充、归一化并重采样为固定长度序列，输出 dataset_preprocessed/*.npz。
- dataset.py：PyTorch Dataset 与 DataLoader 支持。
- model.py：Bi-LSTM 时序分类器（双向 LSTM）。
- train.py：训练与验证脚本，按 dataset 自动构建类别。
- export_onnx.py：示例导出 ONNX。
- demo_inference.py：实时摄像头推理示例（MediaPipe + PyTorch 模型）。
- Dockerfile：可选的容器构建脚本。
- requirements.txt：依赖列表（见 README 中关于 torch 的安装说明）。
- README.md：本文件（中文），包含运行说明。

快速开始（本地 Python）
1. 克隆仓库并进入目录
   git clone https://github.com/aszdh007/-
   cd '-'

2. 建议创建虚拟环境并安装依赖（注意 PyTorch 需按你的 CUDA/CPU 环境选择安装命令，下面示例为 CPU）：
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   # CPU 版 PyTorch（示例，可能需要根据你的环境到 https://pytorch.org 取准确命令）
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

3. 采集数据（按提示录制样本）
   python record_gestures.py

4. 预处理（生成 dataset_preprocessed）
   python preprocess.py

5. 训练
   python train.py

6. 实时演示（需训练/下载好模型 gesture_lstm.pt）
   python demo_inference.py

关于 PyCharm 导入
- File -> Get from VCS -> 输入仓库 URL -> 选择本地目录（可选放到非 C: 磁盘）
- 或先在命令行 git clone 到目标目录再用 File -> Open 打开
- 在 PyCharm 中创建/选择 Python 解释器（建议新建 venv）并安装 requirements.txt

Docker
- 构建： docker build -t gesture:latest .
- 运行（Linux）： docker run --device=/dev/video0 -v $(pwd):/workspace -it gesture:latest

License: MIT
