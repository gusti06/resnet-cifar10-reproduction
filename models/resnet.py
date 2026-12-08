import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, residual=True):
        super().__init__()
        self.residual = residual
        self.stride = stride
        self.in_channels = in_channels
        self.channels = channels
        self.conv1 = nn.Conv2d(
            in_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def _shortcut(self, x):
        if self.stride == 2:
            x = x[:, :, ::2, ::2]
        channel_padding = self.channels - self.in_channels
        if channel_padding > 0:
            left = channel_padding // 2
            right = channel_padding - left
            x = F.pad(x, (0, 0, 0, 0, left, right))
        return x

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self._shortcut(x)
        return F.relu(out, inplace=True)


class CifarResNet(nn.Module):
    def __init__(self, depth, residual=True, num_classes=10):
        super().__init__()
        assert depth >= 8 and (depth - 2) % 6 == 0, "depth must be 6n+2 (n >= 1)"
        blocks_per_stage = (depth - 2) // 6
        self.residual = residual
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.in_channels = 16
        self.layer1 = self._make_layer(16, blocks_per_stage, stride=1)
        self.layer2 = self._make_layer(32, blocks_per_stage, stride=2)
        self.layer3 = self._make_layer(64, blocks_per_stage, stride=2)
        self.fc = nn.Linear(64, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                nn.init.zeros_(module.bias)

    def _make_layer(self, channels, blocks, stride):
        layers = []
        for block_index in range(blocks):
            block_stride = stride if block_index == 0 else 1
            layers.append(
                BasicBlock(
                    self.in_channels, channels, stride=block_stride, residual=self.residual
                )
            )
            self.in_channels = channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, kernel_size=out.size(3))
        out = out.view(out.size(0), -1)
        return self.fc(out)


def resnet(depth):
    return CifarResNet(depth, residual=True)


def plainnet(depth):
    return CifarResNet(depth, residual=False)
