"""
train.py

训练脚本：自动搜寻 dataset_preprocessed/*.npz，按 70/15/15 划分并训练模型。
"""
import glob, os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, random_split
import torch, torch.nn as nn, torch.optim as optim
from dataset import GestureDataset
from model import GestureLSTM

DATA_DIR = "dataset_preprocessed"
files = glob.glob(os.path.join(DATA_DIR, "*.npz"))
if len(files) == 0:
    raise SystemExit("No preprocessed files found in dataset_preprocessed/. Run preprocess.py first.")

# labels
labels = [np.load(f, allow_pickle=True)['label'].item() for f in files]
le = LabelEncoder()
le.fit(labels)
num_classes = len(le.classes_)
print("Found classes:", list(le.classes_))

# shuffle and split
np.random.shuffle(files)
n = len(files)
train_files = files[:int(0.7*n)]
val_files = files[int(0.7*n):int(0.85*n)]
test_files = files[int(0.85*n):]

train_ds = GestureDataset(train_files, le)
val_ds = GestureDataset(val_files, le)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GestureLSTM(input_size=126, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=1e-3)

best_val = 0.0
for epoch in range(1, 31):
    model.train()
    total_loss = 0.0
    for x,y in train_loader:
        x = x.to(device); y = y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    print(f"Epoch {epoch} train loss {total_loss/len(train_loader):.4f}")

    # val
    model.eval()
    correct=0; total=0
    with torch.no_grad():
        for x,y in val_loader:
            x=x.to(device); y=y.to(device)
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred==y).sum().item(); total+=y.size(0)
    acc = correct/total if total>0 else 0.0
    print(f"Val acc {acc:.4f}")
    if acc > best_val:
        best_val = acc
        torch.save(model.state_dict(), 'gesture_lstm.pt')
        print("Saved best model (gesture_lstm.pt)")

print("Training finished. Best val acc:", best_val)
