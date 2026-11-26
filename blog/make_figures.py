"""Generate the explanatory figures for the Spike Hijacking blog post.

All figures are illustrative toys on random embeddings (no trained model),
built to show mechanisms. Run: python make_figures.py
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# Palette (validated default categorical slots + neutrals)
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
POOL_COLORS = {"MaxSim": BLUE, "Top-k": ORANGE, "Softmax": AQUA}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
})

g = torch.Generator().manual_seed(7)
norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
D = 128


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------- shared toy example ----------
T, M = 6, 12
q = norm(torch.randn(T, D, generator=g))
# doc: patches 2,5,9 align with query tokens 0,1,2; the rest is filler
d = norm(torch.randn(M, D, generator=g))
for tok, patch in [(0, 2), (1, 5), (2, 9), (3, 5)]:
    d[patch] = norm(d[patch] * 0.35 + q[tok])
d = norm(d)
tok_labels = [f"q{i+1}" for i in range(T)]
patch_labels = [f"d{j+1}" for j in range(M)]


# ---------- Fig 1: MaxSim on a similarity matrix ----------
def fig_maxsim_matrix():
    S = (q @ d.T).numpy()
    am = S.argmax(1)
    fig, (ax, axs) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [12, 1.6], "wspace": 0.08})
    im = ax.imshow(S, cmap="Blues", vmin=-0.2, vmax=1.0, aspect="auto")
    for i, j in enumerate(am):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=2))
    ax.set_xticks(range(M), patch_labels); ax.set_yticks(range(T), tok_labels)
    ax.set_xlabel("document patches"); ax.set_ylabel("query tokens")
    ax.set_title("MaxSim: each query token keeps only its best patch (boxed)")
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    mx = S.max(1)
    axs.barh(range(T), mx, color=BLUE, height=0.6)
    axs.set_ylim(T - .5, -.5); axs.set_yticks([]); axs.set_xticks([])
    for i, v in enumerate(mx):
        axs.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=9, color=INK2)
    axs.set_title(f"sum = {mx.sum():.2f}", fontsize=10, loc="left")
    for s in axs.spines.values(): s.set_visible(False)
    save(fig, "01_maxsim_matrix.png")


# ---------- Fig 2: where the gradient goes ----------
def pooled(S, kind, k=3, tau=0.1):
    if kind == "MaxSim":
        return S.max(-1).values.sum()
    if kind == "Top-k":
        return S.topk(k, -1).values.mean(-1).sum()
    return (torch.softmax(S / tau, -1) * S).sum()


def fig_gradient_routing():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, kind in zip(axes, ["MaxSim", "Top-k", "Softmax"]):
        S = (q @ d.T).clone().requires_grad_(True)
        pooled(S, kind).backward()
        G = S.grad.abs().numpy()
        ax.imshow(G / G.max(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        nz = (G > 1e-3 * G.max()).sum()
        name = {"MaxSim": "MaxSim", "Top-k": "Top-3 average", "Softmax": "Softmax (τ = 0.1)"}[kind]
        ax.set_title(f"{name}\n{nz} of {T*M} cells get gradient", fontsize=11)
        ax.set_xticks(range(M), patch_labels, fontsize=7); ax.tick_params(length=0)
        for s in ax.spines.values(): s.set_visible(False)
    axes[0].set_yticks(range(T), tok_labels)
    fig.suptitle("Where the learning signal goes: |∂score / ∂S| for the same similarity matrix",
                 x=0.01, ha="left", fontweight="bold", fontsize=12, y=1.08)
    save(fig, "02_gradient_routing.png")


# ---------- Fig 3: spike geometry ----------
def fig_spike_bars():
    Tq = 8
    qq = norm(torch.randn(Tq, D, generator=g))
    # relevant doc: covers q1-q4 at a moderate ~0.6 similarity, plus 60 filler patches
    gold = torch.cat([norm(qq[:4] + 1.33 * torch.randn(4, D, generator=g) / D ** 0.5),
                      norm(torch.randn(60, D, generator=g))])
    neg = norm(torch.randn(62, D, generator=g))
    # two spikes: each the average of 4 query tokens
    spikes = norm(torch.stack([qq[:4].mean(0), qq[4:].mean(0)]))
    neg_sp = torch.cat([neg, spikes])
    bg = (qq @ gold.T).max(-1).values.numpy()
    bn = (qq @ neg_sp.T).max(-1).values.numpy()
    x = np.arange(Tq); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.bar(x - w/2 - 0.01, bg, w, color=BLUE, label=f"relevant doc: total {bg.sum():.2f}")
    ax.bar(x + w/2 + 0.01, bn, w, color=RED, label=f"irrelevant doc + 2 spike patches: total {bn.sum():.2f}")
    ax.axvspan(3.5, 7.5, color=GRID, alpha=0.6, zorder=0)
    ax.text(1.5, 0.93, "relevant doc wins every token it covers", ha="center", va="top", fontsize=9.5, color=INK2)
    ax.text(5.5, 0.93, "tokens it doesn't cover: spikes win big", ha="center", va="top", fontsize=9.5, color=INK2)
    ax.set_xticks(x, [f"q{i+1}" for i in range(Tq)])
    ax.set_ylabel("best similarity (MaxSim term)"); ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Lose every head-to-head that matters, still win the sum")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9.5)
    save(fig, "03_spike_bars.png")
    return bg.round(2).tolist(), bn.round(2).tolist(), float(bg.sum()), float(bn.sum())


# ---------- Fig 4: argmax hijack GIF ----------
def fig_hijack_gif():
    Tq, Mo = 10, 24
    qq = norm(torch.randn(Tq, D, generator=g))
    doc = torch.cat([norm(qq[:3] + 0.6 * torch.randn(3, D, generator=g)), norm(torch.randn(Mo - 3, D, generator=g))])
    Ks = [0, 1, 2, 3, 4, 6, 8]
    spikes = torch.cat([norm(qq[torch.randint(0, Tq, (4,), generator=g)].mean(0, keepdim=True)) for _ in range(max(Ks))])
    Mmax = Mo + max(Ks)
    fig, ax = plt.subplots(figsize=(9, 3.9))

    def draw(k):
        ax.clear()
        dk = torch.cat([doc, spikes[:k]])
        S = np.full((Tq, Mmax), np.nan)
        S[:, :Mo + k] = (qq @ dk.T).numpy()
        ax.imshow(S, cmap="Blues", vmin=-0.2, vmax=0.9, aspect="auto")
        am = np.nanargmax(S, 1)
        hij = am >= Mo
        ax.scatter(am[~hij], np.arange(Tq)[~hij], s=46, c=INK, zorder=3)
        ax.scatter(am[hij], np.arange(Tq)[hij], s=46, c=RED, zorder=3, edgecolors=SURF, linewidths=1.5)
        ax.axvline(Mo - 0.5, color=RED, lw=1.5, ls="--")
        ax.text(Mo + 3.5, -0.9, "injected", color=RED, ha="center", fontsize=10, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks(range(Tq), [f"q{i+1}" for i in range(Tq)]); ax.tick_params(length=0)
        ax.set_xlabel("document patches  →")
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{k} spike patch{'es' if k != 1 else ''} injected: {hij.sum()} of {Tq} query tokens hijacked", pad=18)
    frames = Ks + [Ks[-1]] * 2
    anim = animation.FuncAnimation(fig, draw, frames=frames, interval=1100)
    anim.save(os.path.join(OUT, "04_hijack.gif"), writer=animation.PillowWriter(fps=1), dpi=110)
    draw(Ks[-1]); save(fig, "04_hijack_final.png")


# ---------- Fig 5: length effect (noise floor) ----------
def fig_length():
    Ms = [8, 16, 32, 64, 128, 256, 512, 1024]
    reps = 400
    res = {k: [] for k in POOL_COLORS}
    for m in Ms:
        qt = norm(torch.randn(reps, 1, D, generator=g))
        dd = norm(torch.randn(reps, m, D, generator=g))
        S = (qt @ dd.transpose(1, 2)).squeeze(1)       # (reps, m) similarities to pure noise
        res["MaxSim"].append(S.max(-1).values.mean().item())
        res["Top-k"].append(S.topk(4, -1).values.mean(-1).mean().item())
        res["Softmax"].append((torch.softmax(S / 0.1, -1) * S).sum(-1).mean().item())
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    lbl = {"MaxSim": "MaxSim", "Top-k": "Top-4 average", "Softmax": "Softmax (τ = 0.1)"}
    for k, c in POOL_COLORS.items():
        ax.plot(Ms, res[k], color=c, lw=2, marker="o", ms=5)
        ax.text(Ms[-1] * 1.12, res[k][-1], lbl[k], color=INK2, va="center", fontsize=9.5)
    ax.set_xscale("log", base=2); ax.set_xticks(Ms, [str(m) for m in Ms])
    ax.set_xlabel("patches in the document (M)"); ax.set_ylabel("per-token score from\nirrelevant patches")
    ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_xlim(6, 2600)
    ax.set_title("The longer the document, the higher the best chance match: the noise floor rises")
    save(fig, "05_noise_floor.png")
    return {k: (round(v[0], 3), round(v[-1], 3)) for k, v in res.items()}


# ---------- Fig 6: gradient concentration (Lorenz + Gini) ----------
def gini(x):
    x = np.sort(np.asarray(x)); n = len(x)
    return 1 - 2 * np.sum(np.cumsum(x)) / (n * x.sum()) + 1 / n


def fig_gini():
    B, Tq, Mm = 32, 16, 64
    qs = norm(torch.randn(B, Tq, D, generator=g))
    docs = norm(torch.randn(B, Mm, D, generator=g))
    for b in range(B):   # each positive doc contains noisy copies of half its query tokens
        docs[b, :Tq // 2] = norm(qs[b, :Tq // 2] + 0.5 * torch.randn(Tq // 2, D, generator=g))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ginis = {}
    for kind in ["MaxSim", "Top-k", "Softmax"]:
        dd = docs.clone().requires_grad_(True)
        Z = torch.stack([torch.stack([pooled(qs[i] @ dd[j].T, kind, k=4, tau=1.0) for j in range(B)]) for i in range(B)])
        loss = torch.nn.functional.cross_entropy(Z / 1.0, torch.arange(B))
        loss.backward()
        gn = dd.grad[0].norm(dim=-1).numpy()   # per-patch grad norms, positive doc of query 0
        allg = [gini(dd.grad[b].norm(dim=-1).numpy()) for b in range(B)]
        ginis[kind] = float(np.mean(allg))
        xs = np.sort(gn); lc = np.concatenate([[0], np.cumsum(xs) / xs.sum()])
        name = {"MaxSim": "MaxSim", "Top-k": "Top-4", "Softmax": "Softmax (τ = 1.0)"}[kind]
        ax.plot(np.linspace(0, 1, len(lc)), lc, color=POOL_COLORS[kind], lw=2, label=f"{name}  Gini ≈ {ginis[kind]:.2f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.text(0.52, 0.58, "perfectly even", rotation=35, color=MUTED, fontsize=9)
    ax.set_xlabel("share of document patches (sorted by gradient)"); ax.set_ylabel("share of total gradient")
    ax.set_title("Gradient concentration after one InfoNCE step\n(toy batch of 32, pooling settings as in the paper's synthetic study)", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "06_gini_lorenz.png")
    return ginis


if __name__ == "__main__":
    fig_maxsim_matrix()
    fig_gradient_routing()
    print("spike totals (gold, neg+spike):", fig_spike_bars())
    fig_hijack_gif()
    print("noise floor (M=8 -> M=1024):", fig_length())
    print("gini:", fig_gini())
    print(sorted(os.listdir(OUT)))
