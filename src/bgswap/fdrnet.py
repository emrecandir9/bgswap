"""FDRNet shadow detector (Zhu et al., ICCV 2021), inference only.

Adapted from https://github.com/rayleizhu/FDRNet (networks/fdrnet.py). Layer names are unchanged, so
the published checkpoints load as they are. Training-only parts are removed, and the feature hooks
write to the instance instead of a module-level list.

MIT License

Copyright (c) 2023 ZHU Lei

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet


class ConstantNormalize(nn.Module):
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / (self.std + 1e-5)


class Conv1x1(nn.Sequential):
    def __init__(self, in_planes, out_planes=16):
        super().__init__(nn.Conv2d(in_planes, out_planes, 1, bias=False), nn.BatchNorm2d(out_planes), nn.ReLU())


class ResBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_planes, out_planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)


class FRUnit(nn.Module):
    """Factorisation and reweighting: splits features into intensity-invariant and -variant parts."""

    def __init__(self, channels=32):
        super().__init__()
        self.inv_conv = ResBlock(channels, channels)
        self.var_conv = ResBlock(channels, channels)

    def forward(self, feat):
        return F.normalize(self.inv_conv(feat)), F.normalize(self.var_conv(feat))


class FDRNet(nn.Module):
    """The configuration of the published checkpoints: EfficientNet-B3, normalised features, mu = 0.4."""

    def __init__(self, backbone="efficientnet-b3", proj_planes=16, pred_planes=32, mu=0.4):
        super().__init__()
        self.mu = mu
        self.feat_net = EfficientNet.from_name(backbone)  # weights come from the checkpoint
        self.feat_net._avg_pooling = self.feat_net._dropout = self.feat_net._fc = None

        self._features = []
        in_planes = []
        for idx in range(0, len(self.feat_net._blocks), 2):
            self.feat_net._blocks[idx].register_forward_hook(lambda m, i, out: self._features.append(out))
            in_planes.append(self.feat_net._blocks[idx]._bn2.num_features)

        self.norm = ConstantNormalize()
        self.proj_convs = nn.ModuleList([Conv1x1(ip, proj_planes) for ip in in_planes])
        self.stem_conv = Conv1x1(proj_planes * len(in_planes), pred_planes)
        self.fr = FRUnit(pred_planes)
        self.fc = nn.Linear(pred_planes, 1)  # training only, kept so the checkpoint loads strictly
        self.pred_conv = nn.Sequential(nn.Conv2d(pred_planes, 1, 1))

    def forward(self, x):
        """x: Bx3xHxW RGB in [0, 1]. Returns shadow logits, Bx1xHxW."""
        h, w = x.shape[2:]
        self._features = []
        self.feat_net.extract_features(self.norm(x))
        size = self._features[0].shape[2:]
        proj = [F.interpolate(conv(f), size=size, mode="bilinear") for conv, f in zip(self.proj_convs, self._features)]
        self._features = []
        inv_feat, var_feat = self.fr(self.stem_conv(torch.cat(proj, dim=1)))
        mix = self.mu * var_feat + (1 - self.mu) * inv_feat
        return F.interpolate(self.pred_conv(mix), size=(h, w), mode="bilinear")
