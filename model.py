import torch
import torch.nn as nn

class GestureLSTM(nn.Module):
    def __init__(self, input_size=126, hidden_size=128, num_layers=2, num_classes=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size*2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x: B x T x input_size
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)
