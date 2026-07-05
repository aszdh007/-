"""
dataset.py

PyTorch Dataset for preprocessed sequences (seq: T x 2 x 21 x 3)
Returns: seq flattened to T x (2*21*3) and label index
"""
import numpy as np
from torch.utils.data import Dataset

class GestureDataset(Dataset):
    def __init__(self, files, label_encoder):
        self.files = files
        self.label_encoder = label_encoder

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = np.load(self.files[idx], allow_pickle=True)
        seq = d['seq'].astype('float32')  # T x 2 x 21 x 3
        T = seq.shape[0]
        seq = seq.reshape(T, -1)  # T x (2*21*3)
        label = d['label'].item()
        label_idx = self.label_encoder.transform([label])[0]
        return seq, label_idx
