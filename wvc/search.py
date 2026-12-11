"""Grid-search the uncertain graph choices by matching our coarse mel M_c to the official outputs' mel."""
import glob, itertools, os, sys
import torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import WhisperVC, Opts
from melspec import mel_spectrogram

torch.set_num_threads(os.cpu_count())
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
items = []
for p in sorted(glob.glob(os.path.join(ROOT, "cache", "*.pt"))):
    b = os.path.basename(p)[:-3]
    c = torch.load(p, weights_only=False)
    y, _ = sf.read(os.path.join(ROOT, "demo", "cn_w2n", "ours", b + "_gen.wav"))
    c["ref"] = mel_spectrogram(y)
    items.append(c)
print("items", len(items), "gate probs", [round(c["gate"], 2) for c in items])

from safetensors.torch import load_file
SD = load_file(os.path.join(ROOT, "weights", "whispervc_cn_v1.safetensors"))
SD = {k: v for k, v in SD.items() if not k.startswith("whisper_flamingo.encoder")}


def score(o: Opts):
    m = WhisperVC(o)
    m.load_state_dict(SD, strict=False)
    m.eval()
    tot = 0.0
    for c in items:
        ref = c["ref"]
        mc, _, _ = m.coarse(c["enc"], ref.shape[-1], c["spk_gt"])
        d = mc - ref
        d = d - d.mean()  # ignore global gain
        tot += d.abs().mean().item()
    return tot / len(items)


grid = dict(
    adapter_residual=[False, True],
    adapter_act=["gelu", "relu"],
    aligner_heads=[8, 4],
    aligner_pos=["none", "abs"],
    norm_where=["after_align", "before_align", "none"],
    up_act=["relu", "gelu"],
    spk_into_coarse=[False, True],
)
# coordinate descent from defaults (full grid is too big for CPU)
best = Opts()
best_s = score(best)
print("start", best_s, flush=True)
for rnd in range(2):
    for k, vals in grid.items():
        for v in vals:
            if getattr(best, k) == v:
                continue
            o = Opts(**{**best.__dict__, k: v})
            s = score(o)
            print(f"  {k}={v}: {s:.4f}", flush=True)
            if s < best_s - 1e-4:
                best, best_s = o, s
        print(f"round {rnd} after {k}: best {best_s:.4f}", flush=True)
print("BEST", best_s, best)
# also report no-aligner baseline
print("no aligner:", score(Opts(**{**best.__dict__, "use_aligner": False})))
