"""Defense CNN-SE-LSTM model; input [B,2,128] must already be complex-RMS normalized.

The four classes below are copied verbatim from the original main.py.
Use build_proposed() rather than instantiating PaperCNN directly: its temporary
flattened classifier is replaced by TemporalHead, matching the original factory.
Importing this module does not load data, load weights, or start training.
"""
import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, inputs, channels, kernel, pool):
        super().__init__()
        layers = [nn.Conv2d(inputs, channels, kernel, stride=1, padding="same"),
                  nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d((2, 1), stride=(2, 1)))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)



class SEBlock(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, channels // 16), nn.ReLU(inplace=True),
            nn.Linear(channels // 16, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(self.pool(x)).view(x.shape[0], x.shape[1], 1, 1)



class PaperCNN(nn.Module):
    """原串行主干；工厂函数将原FC头替换为已经验证的序列读出头。"""
    def __init__(self, classes=6):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, (3, 3), True), ConvBlock(32, 64, (5, 1), True),
            ConvBlock(64, 128, (3, 1), False),
        )
        self.se = SEBlock(128)
        # 保留旧脚本的初始化顺序。此临时FC头随后替换，不进入最终模型参数。
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(8192, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, classes),
        )

    def forward(self, x):
        x = self.features(x.transpose(1, 2).unsqueeze(1))  # [B,128,32,2]
        return self.classifier(self.se(x))



class TemporalHead(nn.Module):
    def __init__(self, use_lstm, classes=6):
        super().__init__()
        self.use_lstm = use_lstm
        # 与旧版相同的初始化顺序，保证读出对照共享主干与最终分类器初值。
        pool = nn.Sequential(nn.Linear(256, 512), nn.ReLU(inplace=True),
                             nn.Linear(512, 128), nn.ReLU(inplace=True))
        lstm = nn.LSTM(256, 128, num_layers=1, batch_first=True,
                       bidirectional=False, dropout=0.0)
        self.readout = lstm if use_lstm else pool
        self.output_classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(128, classes),
        )

    def forward(self, x):
        sequence = x.permute(0, 2, 1, 3).reshape(x.shape[0], 32, 256)
        if self.use_lstm:
            _, (hidden, _) = self.readout(sequence)
            representation = hidden[-1]
        else:
            representation = self.readout(sequence.mean(dim=1))
        return self.output_classifier(representation)



def build_proposed(classes=6):
    """Construct the defense model; existing experiment weights require classes=6."""
    model = PaperCNN(classes=classes)
    model.classifier = TemporalHead(use_lstm=True, classes=classes)
    return model
