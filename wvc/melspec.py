"""HiFi-GAN (jik876) V1 style mel: 22.05 kHz, n_fft 1024, hop 256, win 1024, 80 mels."""
import torch, torch.nn.functional as F, librosa

_B = {}


def mel_spectrogram(y, sr=22050, n_fft=1024, hop=256, win=1024, n_mels=80, fmin=0, fmax=8000):
    key = (sr, n_fft, n_mels, fmin, fmax)
    if key not in _B:
        _B[key] = torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)).float()
    y = torch.as_tensor(y).float().view(1, 1, -1)
    y = F.pad(y, ((n_fft - hop) // 2, (n_fft - hop) // 2), mode="reflect").view(1, -1)
    spec = torch.stft(y, n_fft, hop, win, window=torch.hann_window(win), center=False, return_complex=True)
    spec = torch.sqrt(spec.abs() ** 2 + 1e-9)
    return torch.log(torch.clamp(_B[key] @ spec, min=1e-5))  # (1, 80, T)
