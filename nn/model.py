from typing import Tuple
import torch
import torch.nn as nn

from config import PLANES, BOARD_SIZE, POLICY_SIZE, CHANNELS, RES_BLOCKS


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class PolicyValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, CHANNELS, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.resblocks = nn.Sequential(*[ResidualBlock(CHANNELS) for _ in range(RES_BLOCKS)])

        # Policy head
        self.policy_conv = nn.Sequential(
            nn.Conv2d(CHANNELS, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, POLICY_SIZE)

        # Value head
        self.value_conv = nn.Sequential(
            nn.Conv2d(CHANNELS, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(BOARD_SIZE * BOARD_SIZE, CHANNELS)
        self.value_fc2 = nn.Linear(CHANNELS, 1)
        self.value_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.stem(x)
        out = self.resblocks(out)

        p = self.policy_conv(out)
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)

        v = self.value_conv(out)
        v = v.view(v.size(0), -1)
        v = torch.relu(self.value_fc1(v))
        v = self.value_fc2(v)
        v = self.value_tanh(v)
        return p, v.squeeze(-1)
