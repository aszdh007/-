"""
preprocess.py

把 dataset_npz/*.npz (原始 frames 列表) 转换为固定长度的序列并保存到 dataset_preprocessed/.
每个保存文件包含 keys: seq (L x 2 x 21 x 3), label (str)
"""
import numpy as np
import os, glob

IN_DIR = "dataset_npz"
OUT_DIR = "dataset_preprocessed"
os.makedirs(OUT_DIR, exist_ok=True)

L = 64  # 统一长度

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d['frames'], d['label'].item()

def fill_missing(frames):
    # frames: list of arrays shape (2,21,3)
    # no None expected as record script always saves arrays, but keep safety
    out = []
    last = np.zeros((2,21,3), dtype=np.float32)
    for f in frames:
        if f is None:
            out.append(last.copy())
        else:
            last = f
            out.append(f)
    return np.stack(out)

def normalize(landmarks):
    # landmarks: T x 2 x 21 x 3
    # subtract wrist (landmark 0) of each hand, scale by max norm across both hands
    wrist = landmarks[:,:,:, :].copy()
    # compute relative coords per hand
    rel = landmarks.copy()
    # subtract wrist for each hand if present
    rel = rel - rel[:,:,0:1,:]
    # compute scale
    d = np.linalg.norm(rel.reshape(rel.shape[0], -1), axis=1).max()
    if d < 1e-6:
        d = 1.0
    return rel / d

def resample_sequence(seq, L=64):
    T = seq.shape[0]
    if T == L:
        return seq
    xs = np.linspace(0, T-1, num=L)
    out = np.zeros((L, seq.shape[1], seq.shape[2], seq.shape[3]), dtype=seq.dtype)
    for h in range(seq.shape[1]):
        for i in range(seq.shape[2]):
            for j in range(seq.shape[3]):
                out[:,h,i,j] = np.interp(xs, np.arange(T), seq[:,h,i,j])
    return out

for path in glob.glob(os.path.join(IN_DIR, "*.npz")):
    frames, label = load_npz(path)
    seq = fill_missing(list(frames))  # T x 2 x 21 x 3
    seq = normalize(seq)
    seq = resample_sequence(seq, L=L)
    np.savez(os.path.join(OUT_DIR, os.path.basename(path)), seq=seq, label=label)
    print("Preprocessed", os.path.basename(path))
