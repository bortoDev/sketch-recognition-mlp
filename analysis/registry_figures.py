"""Rebuilds the figures that come from the experiment registry (experiments/registry.csv).

Run from the repository root:  python analysis/registry_figures.py
"""
from plot_style import *
import ast
from pathlib import Path
import numpy as np
import pandas as pd
R = pd.read_csv(Path(__file__).resolve().parent.parent / "experiments" / "registry.csv")
R["acc"] = R.best_val_acc * 100
def curves(rows, col):
    return np.array([ast.literal_eval(v) for v in rows[col + "_per_epoch"]], dtype=float)
def runs(exp, device=None, seeds=None):
    x = R[R.experiment == exp]
    if device: x = x[x.device.str.contains(device, regex=False)]
    if seeds is not None: x = x[x.seed.isin(seeds)]
    return x.drop_duplicates("seed").sort_values("seed")
SHAPES = {
 "single": ["384","752","1504","3024"],
 "constant ×2": ["272-272","480-480","768-768","1200-1200"],
 "constant ×4": ["208-208-208-208","336-336-336-336","512-512-512-512","768-768-768-768"],
 "constant ×8": ["-".join(["160"]*8),"-".join(["240"]*8),"-".join(["368"]*8),"-".join(["528"]*8)],
 "steep funnel": ["352-64-16","656-128-48","1168-224-80","2016-384-128"],
 "gentle funnel": ["304-160-80","528-272-128","896-448-224","1424-720-352"],
 "long funnel": ["304-144-80-32","528-272-128-64","880-432-224-112","1408-704-352-176"],
 "diamond": ["192-384-192","304-592-304","464-912-464","688-1360-688"],
 "hourglass": ["336-48-336","624-80-624","1104-144-1104","1888-240-1888"],
 "expanding": ["144-272-544","208-416-816","304-624-1232","448-896-1808"],
 "narrow input": ["112-1728","160-2688","240-3968","352-5760"],
}
BUDGETS = ["0.3M","0.6M","1.2M","2.4M"]

S5 = range(42, 47)
ACTS = [("ReLU", BLUE), ("GELU", ORANGE), ("SiLU", AQUA), ("ELU", YELLOW)]

def m(exp, dev="T4", seeds=S5):
    return runs(exp, dev, seeds).acc.mean()

# ---------- 1. activations: mean over shapes, and the deep narrow net ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, title, shapes in [(axs[0], "Mean over 11 network shapes", list(SHAPES)),
                          (axs[1], "8 equal hidden layers (constant ×8)", ["constant ×8"])]:
    for a, c in ACTS:
        ys = [np.mean([m(f"F2-{SHAPES[s][b]}-{a}") for s in shapes]) for b in range(4)]
        ax.plot(range(4), ys, color=c, marker="o", ms=7, mec="white", mew=1.5, label=a)
        off = {"SiLU": 0.07, "ELU": -0.07} if len(shapes) == 1 else {}
        ax.text(3.12, ys[-1] + off.get(a, 0), f"{a} {ys[-1]:.1f}", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(BUDGETS); ax.set_xlim(-0.2, 3.9)
    ax.set_xlabel("parameter budget (each step ×2)"); ax.set_title(title)
axs[0].set_ylabel("validation accuracy (%)")
axs[0].legend(loc="upper left", ncol=4, fontsize=9.5)
note(fig, "Phase 2 sweep, GPU T4, mean of 5 seeds per network, 15 epochs. Sigmoid on 528×8 (2.4M only) stayed at 10% (chance).")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "activations_by_budget")

# ---------- 2. shape and depth ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
rows = []
for s, nets in SHAPES.items():
    x = runs(f"F2-{nets[3]}-GELU", "T4", S5).acc
    rows.append((x.mean(), x.std(ddof=1), f"{s} ({'528 ×8' if s == 'constant ×8' else ('768 ×4' if s == 'constant ×4' else nets[3])})"))
rows.sort()
ax = axs[0]
for i, (mu, sd, lab) in enumerate(rows):
    ax.plot([mu - sd, mu + sd], [i, i], color="#c9c9c0", lw=3, solid_capstyle="round", zorder=1)
    ax.scatter(mu, i, s=55, color=ORANGE, edgecolor="white", lw=1.5, zorder=2)
    ax.text(mu + sd + 0.06, i, f"{mu:.2f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows], fontsize=9.5); ax.grid(axis="y", visible=False)
ax.set_xlabel("validation accuracy (%), mean ± 1 sd"); ax.set_title("11 shapes at 2.4M parameters (GELU)")
ax = axs[1]
series = ["2656-192", "2656-176-128", "2656-176-128-64", "2656-176-128-64-32", "2656-176-128-64-32-16"]
mu = [runs(f"F2-{n}-GELU", "T4", S5).acc.mean() for n in series]
sd = [runs(f"F2-{n}-GELU", "T4", S5).acc.std(ddof=1) for n in series]
ax.errorbar(range(2, 7), mu, yerr=sd, color=ORANGE, marker="o", ms=7, mec="white", mew=1.5, ecolor=INK2, elinewidth=1, capsize=0)
for k, v in zip(range(2, 7), mu): ax.text(k + 0.1, v + 0.05, f"{v:.2f}", fontsize=9, color=INK)
ax.set_xticks(range(2, 7)); ax.set_xlabel("hidden layers (first layer 2656, ~2.6M parameters)")
ax.set_ylabel("validation accuracy (%)"); ax.set_title("Adding layers after a wide first layer")
note(fig, "Phase 2 sweep, GPU T4, 5 seeds per network, 15 epochs, GELU.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "shape_and_depth")

# ---------- 3. twenty seeds + winner's curse ----------
nets = ["2272-336-128-GELU","2272-352-GELU","2656-192-GELU","2016-384-128-GELU","2656-176-128-GELU",
        "2784-128-128-GELU","1424-720-352-GELU","1424-720-352-SiLU","896-448-224-GELU","896-448-224-SiLU",
        "880-432-224-112-GELU","880-432-224-112-SiLU","3024-GELU","3024-ReLU"]
data = {n: runs(f"F2-{n}", "T4", range(42, 62)) for n in nets}
data = {n: d for n, d in data.items() if len(d) == 20}
order = sorted(data, key=lambda n: data[n].acc.mean())
fig, ax = plt.subplots(figsize=(11, 6.2))
rng = np.random.default_rng(0)
for i, n in enumerate(order):
    d = data[n]; first = d[d.seed < 47].acc; new = d[d.seed >= 47].acc
    ax.scatter(new, i + rng.uniform(-0.18, 0.18, len(new)), s=18, color="#b8b8b8", zorder=1, label="seeds 47–61 (new)" if i == 0 else None)
    ax.scatter(first, i + rng.uniform(-0.18, 0.18, len(first)), s=34, facecolor="white", edgecolor=VIOLET, lw=1.6, zorder=2, label="seeds 42–46 (used to pick)" if i == 0 else None)
    mu, se = d.acc.mean(), d.acc.std(ddof=1) / np.sqrt(20)
    ax.plot([mu - 2*se, mu + 2*se], [i, i], color=INK, lw=2, zorder=3)
    ax.plot([mu, mu], [i - 0.3, i + 0.3], color=INK, lw=2, zorder=3, label="20-seed mean ± 2 SE" if i == 0 else None)
ax.set_yticks(range(len(order))); ax.set_yticklabels([n.replace("-GELU", " GELU").replace("-SiLU", " SiLU").replace("-ReLU", " ReLU") for n in order], fontsize=9.5)
ax.grid(axis="y", visible=False); ax.set_xlabel("validation accuracy per seed (%)")
ax.set_title("Finalists re-run with 20 seeds")
ax.legend(loc="lower right", fontsize=9)
note(fig, "GPU T4, 15 epochs. With 5 seeds the top networks looked different; with 20 seeds the top four are tied within noise.")
fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "twenty_seeds")

fig, ax = plt.subplots(figsize=(8.5, 5.2))
rows = []
for n, d in data.items():
    rows.append((d[d.seed < 47].acc.mean(), d[d.seed >= 47].acc.mean(), n))
rows.sort(key=lambda r: r[0])
for i, (a, b, n) in enumerate(rows):
    ax.annotate("", xy=(b, i), xytext=(a, i), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, mutation_scale=10))
    ax.scatter(a, i, s=45, color=VIOLET, edgecolor="white", lw=1.5, zorder=3, label="mean of seeds 42–46" if i == 0 else None)
    ax.scatter(b, i, s=45, color="#9a9a9a", edgecolor="white", lw=1.5, zorder=3, label="mean of 15 new seeds" if i == 0 else None)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2].replace("-", " ", 0) for r in rows], fontsize=9)
ax.grid(axis="y", visible=False); ax.set_xlabel("validation accuracy (%)")
down = sum(b < a for a, b, _ in rows)
ax.set_title(f"Winner's curse: {down} of {len(rows)} picked networks score lower on new seeds")
ax.legend(loc="lower right", fontsize=9)
note(fig, "Same networks, same device (GPU T4). The first 5 seeds were the ones used to select the finalists.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "winners_curse")
print("drops", [(round(a,2), round(b,2), n) for a,b,n in rows])

# ---------- 4. overconfidence and its fix ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
cfg = [("F2-2656-192-GELU", "T4", "no regularisation", BLUE),
       ("F3-2656-192-GELU-wd0.3+do0.5+ls0.1-15ep", "AMD EPYC", "weight decay 0.3 + dropout 0.5 + label smoothing 0.1", ORANGE)]
for exp, dev, lab, c in cfg:
    d = runs(exp, dev, S5)
    tl, vl, va = curves(d, "train_loss").mean(0), curves(d, "val_loss").mean(0), curves(d, "val_acc").mean(0) * 100
    ep = np.arange(1, len(vl) + 1)
    axs[0].plot(ep, vl, color=c, label=f"{lab} (validation)")
    axs[0].plot(ep, tl, color=c, ls="--", lw=1.6, label=f"{lab} (train)")
    axs[1].plot(ep, va, color=c, label=lab)
    print(exp, "val loss min ep", vl.argmin()+1, round(vl.min(),3), "final", round(vl[-1],3), "acc", round(va.max(),2))
axs[0].set_title("Loss per epoch (solid = validation, dashed = train)"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("cross-entropy")
axs[1].set_title("Validation accuracy per epoch"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("validation accuracy (%)")
axs[1].legend(loc="lower right", fontsize=9)
note(fig, "Network 2656-192 GELU, mean of 5 seeds, 15 epochs. Unregularised: GPU T4. Regularised: CPU. Both losses measured with plain cross-entropy.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "overconfidence")

# overfitting by size (experiment log)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
shades = ["#84b9f3", "#338ced", "#2370cd", "#0f4a96"]
for b, c in zip(range(4), shades):
    n = SHAPES["steep funnel"][b]; d = runs(f"F2-{n}-GELU", "T4", S5)
    tl, vl, va = curves(d, "train_loss").mean(0), curves(d, "val_loss").mean(0), curves(d, "val_acc").mean(0) * 100
    ep = np.arange(1, len(vl) + 1)
    axs[0].plot(ep, vl, color=c); axs[0].plot(ep, tl, color=c, ls="--", lw=1.4)
    axs[1].plot(ep, va, color=c, label=f"{BUDGETS[b]} ({n})")
axs[0].set_title("Loss per epoch (solid = validation, dashed = train)"); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("cross-entropy")
axs[1].set_title("Validation accuracy per epoch"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("validation accuracy (%)")
axs[1].legend(title="budget (network)", loc="lower right", fontsize=9, title_fontsize=9)
note(fig, "Steep funnel with GELU, mean of 5 seeds, GPU T4. Validation loss rises from epoch 3–4 while accuracy keeps rising until epoch 10–15.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "overfitting_by_size")

# ---------- 5. training length ----------
base = "F6-2656-192-GELU-wd0.3+do0.2+ls0.1+lr0.0014+sh2+rot5+tg0.15+cut8-{}ep"
occ = "F7-2656-192-GELU-wd0.3+do0.2+ls0.1+lr0.0014+sh2+rot5+tg0.15+cut8oc-{}ep"
fig, ax = plt.subplots(figsize=(10, 4.8))
pts = []
for e in [80, 120, 160, 240, 360, 480, 720, 1000]:
    d = R[R.experiment == base.format(e)]
    if len(d): pts.append((e, d.acc.mean(), d.acc.values))
xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
for e, _, v in pts: ax.scatter([e]*len(v), v, s=14, color="#b6d5f8", zorder=1)
ax.plot(xs, ys, color=BLUE, marker="o", ms=7, mec="white", mew=1.5, zorder=2, label="random cutout (mean)")
for e, y in zip(xs, ys): ax.text(e, y - 0.32, f"{y:.1f}", ha="center", fontsize=9, color=INK)
po = []
for e in [80, 120, 360]:
    d = R[R.experiment == occ.format(e)]
    if len(d): po.append((e, d.acc.mean(), len(d)))
ax.plot([p[0] for p in po], [p[1] for p in po], color=ORANGE, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label="occlusion-guided cutout (mean)")
for e, y, n in po: ax.text(e * 1.04, y + 0.12, f"{y:.1f}", fontsize=9, color=INK)
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.minorticks_off()
ax.set_xlabel("epochs (log scale)"); ax.set_ylabel("validation accuracy (%)")
ax.set_title("Longer training kept helping, with diminishing returns")
ax.legend(loc="lower right", fontsize=9)
note(fig, "Recipe: 2656-192 GELU, AdamW lr 0.0014, wd 0.3, dropout 0.2, label smoothing 0.1, shift/rotation/shear, 8×8 cutout. Light dots = single seeds; 3–32 seeds per point.")
fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "training_length")
print("length", [(e, round(y,2), len(v)) for e, y, v in pts], po)
