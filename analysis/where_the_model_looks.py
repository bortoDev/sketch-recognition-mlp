"""Where does the final model look? Occlusion versus gradient saliency.

For every validation drawing it measures two importance maps on the same 49 squares (8x8, one every 4 px):
  - occlusion: how much the loss rises when the square is erased;
  - gradient:  |dL/dx * x| summed inside the square.
It then reports how often the two methods pick the same square, how often erasing a single square
changes or fixes a wrong answer, and draws img/occlusion_vs_gradient.png.

Run from the repository root, with the course dataset in the current folder:
    python analysis/where_the_model_looks.py --data quickdraw-dataset.npz
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from plot_style import *
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--data", default="quickdraw-dataset.npz")
p.add_argument("--model", default=str(ROOT / "model" / "model.safetensors"))
args = p.parse_args()

# ---- data: the same fixed split as the notebook (20% validation, split seed 42) ----
D = np.load(args.data)
classes = D["classes"].tolist()
x_all = torch.from_numpy(D["x_train"]).float() / 255
y_all = torch.from_numpy(D["y_train"]).long()
order = torch.randperm(len(y_all), generator=torch.Generator().manual_seed(42))
val_idx = order[: int(0.2 * len(y_all))]
x_val, y_val = x_all[val_idx], y_all[val_idx]

# ---- model: rebuilt from the exported weights (dropout is not used at inference) ----
w = load_file(args.model)
model = nn.Sequential(nn.Linear(784, 2656), nn.GELU(), nn.Linear(2656, 192), nn.GELU(), nn.Linear(192, 10))
for k, layer in enumerate([model[0], model[2], model[4]]):
    layer.weight.data, layer.bias.data = w[f"layers.{k}.weight"], w[f"layers.{k}.bias"]
model.eval()

# ---- the 49 squares ----
C, STEP = 8, 4
centres = torch.arange(STEP // 2, 28, STEP)
gy, gx = torch.meshgrid(centres, centres, indexing="ij")
gy, gx = gy.reshape(-1), gx.reshape(-1)
G = gy.numel()
pos = torch.arange(28)
lo, hi = C // 2, C - C // 2
my = ((pos.view(1, 28) - gy.view(G, 1)) >= -lo) & ((pos.view(1, 28) - gy.view(G, 1)) < hi)
mx = ((pos.view(1, 28) - gx.view(G, 1)) >= -lo) & ((pos.view(1, 28) - gx.view(G, 1)) < hi)
win = (my.view(G, 28, 1) & mx.view(G, 1, 28)).reshape(G, 784).float()     # 1 = pixel inside square g


def occlusion(x, y):
    n = x.shape[0]
    with torch.no_grad():
        base = F.cross_entropy(model(x), y, reduction="none")
        logits = model((x.view(n, 1, 784) * (1 - win).view(1, G, 784)).view(n * G, 784))
        occ = F.cross_entropy(logits, y.repeat_interleave(G), reduction="none").view(n, G)
    return occ - base.view(n, 1), logits.argmax(1).view(n, G)


def gradient(x, y):
    x = x.clone().requires_grad_(True)
    F.cross_entropy(model(x), y, reduction="sum").backward()
    return (x.grad * x).abs().detach() @ win.T


def on_stroke(x):
    return (x > 0.1).float() @ win.T > 0


def top(scores, stroke):
    return torch.where(stroke, scores, torch.full_like(scores, -1e9)).argmax(1)


# ---- statistics on the whole validation set (importance for the true class) ----
with torch.no_grad():
    prob = torch.softmax(model(x_val), 1)
pred = prob.argmax(1)
occ, preds = zip(*[occlusion(x_val[i:i + 250], y_val[i:i + 250]) for i in range(0, len(y_val), 250)])
occ, preds = torch.cat(occ), torch.cat(preds)
grad = torch.cat([gradient(x_val[i:i + 500], y_val[i:i + 500]) for i in range(0, len(y_val), 500)])
stroke = on_stroke(x_val)
o_top, g_top = top(occ, stroke), top(grad, stroke)
near = ((gy[o_top] - gy[g_top]).abs() <= 4) & ((gx[o_top] - gx[g_top]).abs() <= 4)
err = pred != y_val
print(f"validation accuracy: {(~err).float().mean():.4f}")
print(f"same top square (occlusion vs gradient): {(o_top == g_top).float().mean():.1%}"
      f"   (chance: {(1 / stroke.sum(1).float()).mean():.1%}; overlapping squares: {near.float().mean():.1%})")
print(f"errors where erasing one square changes the answer: {(preds[err] != pred[err].view(-1, 1)).any(1).float().mean():.1%}")
print(f"errors where erasing one square fixes the answer:   {(preds[err] == y_val[err].view(-1, 1)).any(1).float().mean():.1%}")
print(f"correct answers broken by erasing one square:       {(preds[~err] != y_val[~err].view(-1, 1)).any(1).float().mean():.1%}")

# ---- figure: 3 correct and 3 wrong drawings where the two methods disagree (importance for the predicted class) ----
torch.manual_seed(3)
picks = []
for want_err in (False, True):
    cand = torch.nonzero(err == want_err).view(-1)
    k = 0
    for i in cand[torch.randperm(len(cand))].tolist():
        x, c = x_val[i:i + 1], pred[i:i + 1]
        o, _ = occlusion(x, c)
        g = gradient(x, c)
        s = on_stroke(x)
        ot, gt = top(o, s).item(), top(g, s).item()
        if abs(gy[ot] - gy[gt]) > 4 or abs(gx[ot] - gx[gt]) > 4:
            picks.append((i, o[0], g[0], ot, gt))
            k += 1
        if k == 3:
            break

fig, axs = plt.subplots(2, 9, figsize=(15, 5.3))
for n, (i, o, g, ot, gt) in enumerate(picks):
    r, c0 = n // 3, (n % 3) * 3
    a = axs[r, c0]
    a.imshow(x_val[i].view(28, 28), cmap="gray_r")
    for t, col, ls in [(ot, RED, "-"), (gt, AQUA, "--")]:
        a.add_patch(Rectangle((gx[t] - lo - 0.5, gy[t] - lo - 0.5), C, C, fill=False, ec=col, lw=2, ls=ls))
    ok = pred[i] == y_val[i]
    a.set_title(f"{classes[y_val[i]]} (correct)" if ok else f"{classes[y_val[i]]} → {classes[pred[i]]}", fontsize=9.5,
                color=INK if ok else RED, fontweight="normal" if ok else "bold")
    axs[r, c0 + 1].imshow(o.view(7, 7).clamp(min=0), cmap="magma", interpolation="bilinear")
    axs[r, c0 + 1].set_title("occlusion", fontsize=9)
    axs[r, c0 + 2].imshow(g.view(7, 7), cmap="magma", interpolation="bilinear")
    axs[r, c0 + 2].set_title("gradient", fontsize=9)
for a in axs.flat:
    a.axis("off")
fig.suptitle("Where does the model look? Red box = occlusion's top square, dashed box = gradient's top square",
             fontsize=11.5, fontweight="bold", x=0.01, ha="left", color=INK)
note(fig, "Final model, validation drawings, importance for the predicted class. Maps: rise in loss when an 8×8 square "
          "is erased (49 positions) vs |gradient × input| summed over the same squares.")
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.07, hspace=0.32, wspace=0.08)
save(fig, "occlusion_vs_gradient")
