"""WhisperVC (CN) whisper -> normal conversion with the rebuilt graph.

usage: python convert.py --spk REF.wav [--cfm-temp 0.3 | --no-cfm] IN.wav [IN2.wav ...] --out OUTDIR
"""
import argparse, os, sys, time
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import WhisperVC, Opts
from spk import SpeakerEncoder

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W = os.path.join(ROOT, "weights")
# choices matched against the official demo outputs (see NOTES.md)
BEST = dict(adapter_residual=True, adapter_act="relu", norm_where="before_align", spk_into_coarse=True)


class Converter:
    def __init__(self, cfm_temp=0.3, use_cfm=True, steps=10):
        torch.set_num_threads(os.cpu_count())
        self.m = WhisperVC(Opts(**BEST, cfm_temp=cfm_temp, use_cfm=use_cfm, cfm_steps=steps))
        self.m.load(os.path.join(W, "whispervc_cn_v1.safetensors"))
        self.m.eval()
        self.se = SpeakerEncoder(os.path.join(W, "wespeaker_samresnet34_ft", "avg_model.pt"))

    def speaker(self, path):
        w, _ = librosa.load(path, sr=16000)
        return self.se.embed(torch.from_numpy(w))

    def run(self, w16, spk, enc=None):
        wav, mel, mc = self.m.convert(w16, spk, enc=enc)
        return 0.9 * wav / max(1e-6, np.abs(wav).max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--spk", required=True, help="reference normal-voice wav (target timbre)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfm-temp", type=float, default=0.3)
    ap.add_argument("--no-cfm", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cv = Converter(a.cfm_temp, not a.no_cfm)
    spk = cv.speaker(a.spk)
    for f in a.inputs:
        t0 = time.time()
        w16, _ = librosa.load(f, sr=16000)
        y = cv.run(w16, spk)
        o = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0] + "_wvc.wav")
        sf.write(o, y, 22050)
        print(f"{o}  {len(w16)/16000:.1f}s audio in {time.time()-t0:.1f}s", flush=True)
