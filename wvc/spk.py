# WeSpeaker SimAM-ResNet34-ASP speaker encoder (adapted from wenet-e2e/wespeaker, Apache-2.0)
import torch
import torch.nn as nn
import torchaudio


class SimAMBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.downsample = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.simam(out)
        out += self.downsample(x)
        return self.relu(out)

    def simam(self, X, lambda_p=1e-4):
        n = X.shape[2] * X.shape[3] - 1
        d = (X - X.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = d.sum(dim=[2, 3], keepdim=True) / n
        return X * self.sigmoid(d / (4 * (v + lambda_p)) + 0.5)


class ResNet(nn.Module):
    def __init__(self, in_planes=64, num_blocks=(3, 4, 6, 3)):
        super().__init__()
        self.in_planes = in_planes
        self.conv1 = nn.Conv2d(1, in_planes, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make(in_planes, num_blocks[0], 1)
        self.layer2 = self._make(in_planes * 2, num_blocks[1], 2)
        self.layer3 = self._make(in_planes * 4, num_blocks[2], 2)
        self.layer4 = self._make(in_planes * 8, num_blocks[3], 2)

    def _make(self, planes, n, stride):
        layers = []
        for s in [stride] + [1] * (n - 1):
            layers.append(SimAMBasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class ASP(nn.Module):
    def __init__(self, in_planes=64, acoustic_dim=80, hidden_dim=128):
        super().__init__()
        self.feature_dim = in_planes * 8 * (acoustic_dim // 8)
        self.out_dim = self.feature_dim * 2
        self.attention = nn.Sequential(
            nn.Conv1d(self.feature_dim, hidden_dim, 1), nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim), nn.Conv1d(hidden_dim, self.feature_dim, 1),
            nn.Softmax(dim=2))

    def forward(self, x):
        x = x.reshape(x.size(0), -1, x.size(-1))
        w = self.attention(x)
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-5))
        return torch.cat([mu, sg], dim=1)


class SimAM_ResNet34_ASP(nn.Module):
    def __init__(self, in_planes=64, embed_dim=256, acoustic_dim=80):
        super().__init__()
        self.front = ResNet(in_planes)
        self.pooling = ASP(in_planes, acoustic_dim)
        self.bottleneck = nn.Linear(self.pooling.out_dim, embed_dim)

    def forward(self, x):  # x: (B, T, 80)
        x = self.front(x.permute(0, 2, 1).unsqueeze(1))
        return self.bottleneck(self.pooling(x))


class SpeakerEncoder:
    def __init__(self, ckpt):
        self.model = SimAM_ResNet34_ASP()
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("projection")}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not missing, missing
        self.model.eval()

    @torch.no_grad()
    def embed(self, wav16k: torch.Tensor) -> torch.Tensor:
        """wav16k: 1-D float tensor in [-1,1] at 16 kHz -> (256,)"""
        feats = torchaudio.compliance.kaldi.fbank(
            wav16k.unsqueeze(0) * (1 << 15), num_mel_bins=80, frame_length=25,
            frame_shift=10, dither=0.0, sample_frequency=16000, window_type="hamming",
            use_energy=False)
        feats = feats - feats.mean(dim=0, keepdim=True)  # CMN, as in wespeaker
        return self.model(feats.unsqueeze(0))[0]
