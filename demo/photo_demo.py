"""Section 7 of the demo: is a photo taken on stage in a model's training data?

Offline LiRA (Carlini et al. 2022) on a small CNN:
* before the talk, `prepare_shadows()` trains N shadow models on random CIFAR-10
  subsets. They never see the photo, so they can be trained before it exists,
  and they hold no personal data.
* on stage, `train_target(photo or None)` trains one model (~13 s); the photo is
  added twice. `attack()` compares the target's confidence on the photo with the
  shadow models' confidence on the same photo.

Prototype (stand-in photo, 24 coin flips): 24/24 correct, z-scores 3.4 and above
when trained on, 1.4 and below when not.
"""
import glob
import os
import pickle
import secrets
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
CIFAR = os.path.join(HERE, "..", "data", "scicore", "mia_data_NOBACKUP", "miae_standard_exp", "target", "cifar10")
SHADOW_DIR = os.path.join(HERE, "photo_cache", "shadows")   # gitignored; no personal data in here

N_TRAIN, EPOCHS, WIDTH, COPIES, LABEL, BATCH = 5000, 40, 64, 2, 3, 256   # LABEL 3 = "cat"
THRESHOLD = 2.5      # z-score cut-off; prototype: max 1.43 when not trained on, min 3.43 when trained on
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_X = _Y = None


def _data():
    global _X, _Y
    if _X is None:
        with open(os.path.join(CIFAR, "index_to_data.pkl"), "rb") as f:
            idx = pickle.load(f)
        _X = torch.stack([idx[i][0] for i in range(len(idx))]).to(DEV)
        _Y = torch.tensor([idx[i][1] for i in range(len(idx))]).to(DEV)
    return _X, _Y


# ------------------------------------------------------------------ photo
_TMP = tempfile.mkdtemp(prefix="mia_photo_")      # raw photos live only here; cleanup() removes it


def capture(device="/dev/video0", fallback=None):
    """Take a photo with the webcam (skips the first frames so exposure settles).
    The env variable PHOTO_FILE, or `fallback` if the webcam fails, gives a file to use instead."""
    path = os.path.join(_TMP, f"photo_{int(time.time())}.jpg")
    src = os.environ.get("PHOTO_FILE")
    if src:
        shutil.copy(os.path.expanduser(src), path)
        return path
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "v4l2", "-input_format", "mjpeg",
           "-video_size", "1280x720", "-i", device, "-vf", r"select=gte(n\,15)", "-frames:v", "1", path]
    try:
        subprocess.run(cmd, check=True, timeout=15)
        return path
    except Exception as e:
        if fallback:
            print(f"Webcam failed ({e}); using the backup photo instead.")
            shutil.copy(os.path.expanduser(fallback), path)
            return path
        raise


def load_photo(path):
    """Centre-crop to a square and shrink to 32x32, like a CIFAR image. Returns (tensor, small PIL image, full PIL image)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    small = im.resize((32, 32), Image.LANCZOS)
    t = torch.tensor(np.asarray(small), dtype=torch.float32).permute(2, 0, 1) / 255
    return ((t - _MEAN) / _STD).to(DEV), small, im


# ------------------------------------------------------------------ model and training
def _net():
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    w = WIDTH
    return nn.Sequential(blk(3, w), blk(w, 2 * w), nn.MaxPool2d(2), blk(2 * w, 2 * w), nn.MaxPool2d(2),
                         blk(2 * w, 4 * w), nn.MaxPool2d(2), nn.AdaptiveMaxPool2d(1), nn.Flatten(),
                         nn.Linear(4 * w, 10)).to(DEV, memory_format=torch.channels_last)


def _augment(x):
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, 2)
    x = x[:, :, i:i + 32, j:j + 32]
    flip = torch.rand(x.shape[0], device=DEV) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)


def _train(photo=None, seed=None):
    """Train on N_TRAIN random CIFAR-10 images (+ the photo COPIES times, labelled LABEL)."""
    X, Y = _data()
    seed = secrets.randbelow(2**31) if seed is None else seed
    g = torch.Generator().manual_seed(seed)
    sel = torch.randperm(len(X), generator=g)[:N_TRAIN].to(DEV)
    xs, ys = X[sel], Y[sel]
    if photo is not None:
        xs = torch.cat([xs, photo.unsqueeze(0).repeat(COPIES, 1, 1, 1)])
        ys = torch.cat([ys, torch.full((COPIES,), LABEL, device=DEV)])
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    m = _net()
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=0, nesterov=True)
    steps = EPOCHS * ((len(xs) + BATCH - 1) // BATCH)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps)
    m.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(xs), device=DEV)
        for k in range(0, len(xs), BATCH):
            b = perm[k:k + BATCH]
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                loss = F.cross_entropy(m(_augment(xs[b])), ys[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
    return m.eval()


def prepare_shadows(n=24, force=False):
    """Train and save n shadow models (about 13 s each). Skips models already on disk."""
    os.makedirs(SHADOW_DIR, exist_ok=True)
    t = time.time()
    for s in range(n):
        path = os.path.join(SHADOW_DIR, f"shadow_{s:02d}.pt")
        if os.path.exists(path) and not force:
            continue
        torch.save(_train(None, seed=1000 + s).state_dict(), path)
        print(f"shadow {s + 1}/{n} done ({time.time() - t:.0f} s)", flush=True)
    print(f"{len(glob.glob(os.path.join(SHADOW_DIR, '*.pt')))} shadow models ready in {SHADOW_DIR}")


def load_shadows():
    paths = sorted(glob.glob(os.path.join(SHADOW_DIR, "shadow_*.pt")))
    if not paths:
        raise RuntimeError("No shadow models found: run the preparation cell (prepare_shadows) before the talk.")
    models = []
    for p in paths:
        m = _net()
        m.load_state_dict(torch.load(p, map_location=DEV))
        models.append(m.eval())
    return models


# ------------------------------------------------------------------ attack
_QUERIES = [lambda x: x, lambda x: x.flip(-1)] + [
    (lambda d: (lambda x: torch.roll(x, d, (-2, -1))))(d) for d in [(1, 0), (-1, 0), (0, 1), (0, -1)]]


@torch.no_grad()
def _phi(m, img):
    """LiRA statistic: logit-scaled confidence on LABEL, for 6 shifted/flipped copies of the image."""
    out = []
    for q in _QUERIES:
        lp = F.log_softmax(m(q(img.unsqueeze(0))).float(), 1)[0]
        rest = torch.logsumexp(torch.cat([lp[:LABEL], lp[LABEL + 1:]]), 0)
        out.append((lp[LABEL] - rest).item())
    return np.array(out)


def attack(target, shadows, photo):
    """Offline LiRA: per query, how many shadow standard deviations above the shadow mean the
    target's confidence lies; averaged over queries. Returns (z, phi_target, phi_shadows)."""
    ph_t = _phi(target, photo)
    ph_s = np.stack([_phi(m, photo) for m in shadows])
    z = ((ph_t - ph_s.mean(0)) / (ph_s.std(0) + 1e-6)).mean()
    return z, ph_t.mean(), ph_s.mean(1)


def train_target(photo, coin):
    """coin = 1: the photo is in the training data; coin = 0: it is not."""
    return _train(photo if coin else None)


def cleanup():
    """Delete the photos taken during the demo. Shadow models contain no photo and are kept."""
    shutil.rmtree(_TMP, ignore_errors=True)
    print("Photos deleted from", _TMP)
