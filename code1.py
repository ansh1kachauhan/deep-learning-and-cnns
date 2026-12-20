
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

SIZE, EPOCHS, BS, LR = 32, 15, 128, 3e-3      # change EPOCHS to 25-30 for a bit more accuracy
CLASSES = [
    "20 km/h", "30 km/h", "50 km/h", "60 km/h", "70 km/h", "80 km/h", "End 80 km/h",
    "100 km/h", "120 km/h", "No passing", "No passing (trucks)", "Right of way (junction)",
    "Priority road", "Yield", "Stop", "No vehicles", "No trucks", "No entry",
    "General caution", "Curve left", "Curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Ice/snow", "Wild animals", "End all limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Ahead or right", "Ahead or left",
    "Keep right", "Keep left", "Roundabout", "End no passing", "End no passing (trucks)",
]
torch.manual_seed(0); np.random.seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path("results").mkdir(exist_ok=True); Path("data").mkdir(exist_ok=True)
print("device:", dev)



cache = Path(f"data/{split}_{SIZE}.pt")
if cache.exists():
         return torch.load(cache, weights_only=False)
    ds = datasets.GTSRB("data", split=split, download=True,
                        transform=T.Compose([T.Resize((SIZE, SIZE)), T.PILToTensor()]))
    print(f"preparing {split} images (one-time, ~1-3 min)...")
    X = torch.stack([ds[i][0] for i in range(len(ds))])            # uint8, [N,3,32,32]
    y = torch.tensor([lab for _, lab in ds._samples])
    paths = [str(p) for p, _ in ds._samples]
    torch.save((X, y, paths), cache)
    return X, y, paths


X, y, paths = load("train")
Xte_raw, yte, _ = load("test")


tracks = defaultdict(list)
for i, p in enumerate(paths):
    p = Path(p)
    tracks[(p.parent.name, p.stem.split("_")[0])].append(i)
keys = sorted(tracks); random.Random(0).shuffle(keys)
nv = int(0.15 * len(keys))
va_idx = [i for k in keys[:nv] for i in tracks[k]]
tr_idx = [i for k in keys[nv:] for i in tracks[k]]

f = lambda t: t.float() / 255
mean = f(X[tr_idx]).mean((0, 2, 3), keepdim=True); std = f(X[tr_idx]).std((0, 2, 3), keepdim=True)
norm = lambda t: (f(t) - mean) / std
Xtr, ytr = norm(X[tr_idx]), y[tr_idx]
Xva, yva = norm(X[va_idx]), y[va_idx]
Xte = norm(Xte_raw)
print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")



def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

model = nn.Sequential(cb(3, 32), cb(32, 64), cb(64, 128),       # 32 -> 16 -> 8 -> 4
                      nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 4 * 4, 43)).to(dev)
crit = nn.CrossEntropyLoss()
steps = len(Xtr) // BS
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, epochs=EPOCHS, steps_per_epoch=steps)


def augment(x):
   
    n = len(x); r = lambda *s: torch.rand(*s, device=x.device) - 0.5
    a, s, t = r(n) * 0.35, 1 + r(n) * 0.2, r(n, 2) * 0.2
    th = torch.zeros(n, 2, 3, device=x.device)
    th[:, 0, 0], th[:, 0, 1] = s * torch.cos(a), -s * torch.sin(a)
    th[:, 1, 0], th[:, 1, 1] = s * torch.sin(a), s * torch.cos(a)
    th[:, :, 2] = t
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)


@torch.no_grad()
def evaluate(X_, y_):
    model.eval(); loss = 0; preds, confs = [], []
    for i in range(0, len(X_), 512):
        out = model(X_[i:i + 512].to(dev))
        loss += F.cross_entropy(out, y_[i:i + 512].to(dev), reduction="sum").item()
        c, p = out.softmax(1).max(1); preds.append(p.cpu()); confs.append(c.cpu())
    return loss / len(X_), torch.cat(preds), torch.cat(confs)


# ---------- 4. training loop ----------
hist = defaultdict(list); best, best_state = 0, None
for ep in range(1, EPOCHS + 1):
    model.train(); perm = torch.randperm(len(Xtr)); tl = tc = 0
    for b in range(steps):
        idx = perm[b * BS:(b + 1) * BS]
        x, yb = augment(Xtr[idx].to(dev)), ytr[idx].to(dev)
        out = model(x); loss = crit(out, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * BS; tc += (out.argmax(1) == yb).sum().item()
    vl, vp, _ = evaluate(Xva, yva)
    va = (vp == yva).float().mean().item()
    for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [tl / (steps * BS), tc / (steps * BS), vl, va]):
        hist[k].append(v)
    if va > best:
        best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    print(f"epoch {ep:02d}/{EPOCHS} | train loss {hist['train_loss'][-1]:.4f} acc {hist['train_acc'][-1]:.4f} "
          f"| val loss {vl:.4f} acc {va:.4f}")


model.load_state_dict(best_state)
torch.save(best_state, "results/best_model.pt")
_, pred, conf = evaluate(Xte, yte)
pred, true, conf = pred.numpy(), yte.numpy(), conf.numpy()
print(f"\nTEST ACCURACY: {(pred == true).mean():.4f}")


ep = range(1, EPOCHS + 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a_, k, t in [(ax[0], "loss", "Loss"), (ax[1], "acc", "Accuracy")]:
    a_.plot(ep, hist["train_" + k], label="train"); a_.plot(ep, hist["val_" + k], label="validation")
    a_.set(title=t, xlabel="epoch"); a_.legend(); a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/loss_curves.png", dpi=150); plt.close(fig)

cm = confusion_matrix(true, pred, labels=range(43)); cm = cm / cm.sum(1, keepdims=True).clip(min=1)
fig, ax = plt.subplots(figsize=(13, 11.5)); im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(43)); ax.set_yticks(range(43))
ax.set_xticklabels(CLASSES, rotation=90, fontsize=6); ax.set_yticklabels(CLASSES, fontsize=6)
ax.set(title="Normalised confusion matrix (test set)", xlabel="predicted", ylabel="true")
fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=150); plt.close(fig)

wrong = np.where(true != pred)[0]
if len(wrong):
    pick = np.random.RandomState(0).choice(wrong, min(16, len(wrong)), replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for a_ in axes.flat: a_.axis("off")
    for a_, i in zip(axes.flat, pick):
        a_.imshow(Xte_raw[i].permute(1, 2, 0).numpy())
        a_.set_title(f"true: {CLASSES[true[i]]}\npred: {CLASSES[pred[i]]} ({conf[i]*100:.0f}%)", fontsize=8, color="crimson")
    fig.suptitle(f"Misclassified test images ({len(wrong)} errors / {len(true)})")
    fig.tight_layout(); fig.savefig("results/misclassified.png", dpi=150); plt.close(fig)

report = classification_report(true, pred, labels=range(43), target_names=CLASSES, digits=4)
Path("results/classification_report.txt").write_text(report); print(report)

_, _, f1, _ = precision_recall_fscore_support(true, pred, labels=range(43), zero_division=0)
order = np.argsort(f1)
fig, ax = plt.subplots(figsize=(8, 11))
ax.barh([CLASSES[i] for i in order], f1[order], color=["crimson" if f1[i] < 0.95 else "tab:blue" for i in order])
ax.set(xlim=(max(0, f1.min() - 0.05), 1.0), xlabel="F1 score", title=f"Per-class F1 (test set) - macro F1 {f1.mean():.4f}")
ax.tick_params(axis="y", labelsize=7); ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig("results/per_class_f1.png", dpi=150); plt.close(fig)
print("Done. Everything saved in ./results")