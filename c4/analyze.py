"""Make every table and figure of the report from results/*.json (no numbers typed by hand).
python -m c4.analyze  ->  report/figs/*.pdf and results/summary.json
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from c4.experiments import load_test
from c4.nets import encode, load

os.makedirs("report/figs", exist_ok=True)
R = {}
for f in glob.glob("results/*.json"):
    R[os.path.basename(f)[:-5]] = json.load(open(f))
summary = {}
COL = {"weak": "#d95f02", "medium": "#7570b3", "strong": "#1b9e77", "none": "#666666"}


def get(name, label, seed=0):
    return R.get(name, {}).get(f"{label}|seed{seed}")


def ci_err(r):
    return [[r["acc"] - r["ci95"][0]], [r["ci95"][1] - r["acc"]]]


# ---------------------------------------------------------------- value-network quality on the test set
states, vals, plies = load_test()
true_v = np.where(vals > -9, vals, -99).max(1).astype(np.float32)
X = encode([s.cur for s in states], [s.mask for s in states])
vq = {}
for path in sorted(glob.glob("models/value_*_s*.pt")):
    m = load(path, "value")
    with torch.no_grad():
        pv = m(torch.from_numpy(X)).numpy()
    tag = os.path.basename(path)[6:-3]
    vq[tag] = {"mse_vs_true": float(((pv - true_v) ** 2).mean()),
               "sign_acc": float((np.sign(np.where(np.abs(pv) < 1 / 3, 0, pv)) == true_v).mean()),
               "n_games": int(torch.load(path, weights_only=False).get("n_games", 0))}
summary["value_quality"] = vq
summary["test_set"] = {"n": int(len(states)), "ply_min": int(plies.min()), "ply_max": int(plies.max()),
                       "true_value_dist": {str(k): float((true_v == k).mean()) for k in (-1, 0, 1)}}

# ---------------------------------------------------------------- E1: components
comp = [("rollout_policy", "E1", "Rollout policy"), ("value_net_1ply_weak", "E1", "Value net, weak\n(1-ply)"),
        ("value_net_1ply_strong", "E1", "Value net, strong\n(1-ply)"), ("policy_net", "E1", "SL policy net"),
        ("mcts_uniform_prior_rollouts", "E1", "MCTS, rollouts,\nno policy prior"),
        ("mcts_lam1.0", "E2", "MCTS λ=1\n(rollouts)"), ("mcts_strong_lam0.0", "E2", "MCTS λ=0\n(value net)"),
        ("mcts_strong_lam0.5", "E2", "MCTS λ=0.5\n(mixed)")]
rows = [(lab, get(n, k)) for k, n, lab in [(c[0], c[1], c[2]) for c in comp]]
rows = [(l, r) for l, r in rows if r]
summary["E1"] = {l.replace("\n", " "): {"acc": r["acc"], "ci95": r["ci95"], "ms": r["sec_per_move"] * 1000} for l, r in rows}
fig, ax = plt.subplots(figsize=(7.2, 2.7))
xs = np.arange(len(rows))
ax.bar(xs, [r["acc"] * 100 for _, r in rows], color=["#bbbbbb"] * 5 + ["#888888", "#1b9e77", "#1b9e77"][: max(0, len(rows) - 5)],
       yerr=np.array([[100 * (r["acc"] - r["ci95"][0]) for _, r in rows], [100 * (r["ci95"][1] - r["acc"]) for _, r in rows]]), capsize=2)
for x, (_, r) in zip(xs, rows):
    ax.text(x, r["ci95"][1] * 100 + 0.8, f"{r['acc']*100:.1f}", ha="center", fontsize=7)
ax.set_xticks(xs); ax.set_xticklabels([l for l, _ in rows], fontsize=6.5)
ax.set_ylabel("perfect-move accuracy (%)"); ax.set_ylim(50, 100)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("report/figs/components.pdf"); plt.close()

# ---------------------------------------------------------------- E2: lambda sweep
lams = [0.0, 0.25, 0.5, 0.75]
e2 = {}
fig, ax = plt.subplots(figsize=(4.2, 2.9))
r1s = [get("E2", "mcts_lam1.0", s) or get("E2s1", "mcts_lam1.0", s) for s in (0, 1)]
r1s = [r for r in r1s if r]
for vn in ("weak", "medium", "strong"):
    pts = []
    for lam in lams:
        accs = [r["acc"] for s in (0, 1) for nm in ("E2", "E2s1", "E2med")
                for r in [get(nm, f"mcts_{vn}_lam{lam}", s)] if r]
        if accs:
            pts.append((lam, float(np.mean(accs)), float(np.min(accs)), float(np.max(accs)), len(accs)))
    if not pts:
        continue
    acc1 = [r["acc"] for r in r1s]
    pts.append((1.0, float(np.mean(acc1)), float(np.min(acc1)), float(np.max(acc1)), len(acc1)))
    e2[vn] = pts
    p = np.array(pts)
    ax.plot(p[:, 0], p[:, 1] * 100, "o-", color=COL[vn], label=f"{vn} value net", ms=4)
    ax.fill_between(p[:, 0], p[:, 2] * 100, p[:, 3] * 100, color=COL[vn], alpha=0.15)
ax.set_xlabel("λ  (0 = value net only, 1 = rollouts only)"); ax.set_ylabel("perfect-move accuracy (%)")
ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
plt.tight_layout(); plt.savefig("report/figs/lambda.pdf"); plt.close()
summary["E2"] = e2

# ---------------------------------------------------------------- E3: simulation budget
e3 = {}
fig, ax = plt.subplots(figsize=(4.2, 2.9))
series = [("strong", 0.0, "λ=0, strong v", COL["strong"], "--"), ("strong", 0.5, "λ=0.5, strong v", COL["strong"], "-"),
          ("weak", 0.0, "λ=0, weak v", COL["weak"], "--"), ("weak", 0.5, "λ=0.5, weak v", COL["weak"], "-"),
          ("none", 1.0, "λ=1, rollouts", COL["none"], ":")]
for vn, lam, lab, c, ls in series:
    pts = []
    for sims in (25, 100, 200, 400):
        if sims == 200:
            r = get("E2", "mcts_lam1.0" if lam == 1.0 else f"mcts_{vn}_lam{lam}")
        else:
            r = get("E3", f"mcts_{vn}_lam{lam}_sims{sims}")
        if r:
            pts.append((sims, r["acc"], r["ci95"][0], r["ci95"][1], r["sec_per_move"] * 1000))
    if pts:
        p = np.array(pts)
        ax.plot(p[:, 0], p[:, 1] * 100, marker="o", ls=ls, color=c, label=lab, ms=4)
        e3[lab] = pts
ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([25, 100, 200, 400]); ax.set_xticklabels(["25", "100", "200", "400"])
ax.set_xlabel("simulations per move"); ax.set_ylabel("perfect-move accuracy (%)")
ax.legend(fontsize=6.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("report/figs/sims.pdf"); plt.close()
summary["E3"] = e3

# ---------------------------------------------------------------- failure analysis
fa = {}
r0, r5, r1 = get("E2", "mcts_strong_lam0.0"), get("E2", "mcts_strong_lam0.5"), get("E2", "mcts_lam1.0")
pol = get("E1", "policy_net")
if r0 and r5 and r1:
    c0, c5, c1 = (np.array(r["correct"]) for r in (r0, r5, r1))
    n = len(c0)
    fa["both_wrong_lam0_lam1"] = float(((1 - c0) * (1 - c1)).mean())
    fa["independent_expectation"] = float((1 - c0).mean() * (1 - c1).mean())
    fa["lam0_wrong_lam1_right"] = float(((1 - c0) * c1).mean())
    fa["lam1_wrong_lam0_right"] = float(((1 - c1) * c0).mean())
    fa["lam05_wrong"] = float((1 - c5).mean())
    fa["lam05_wrong_but_one_pure_right"] = float(((1 - c5) * np.maximum(c0, c1)).mean())
    fa["all_three_wrong"] = float(((1 - c0) * (1 - c1) * (1 - c5)).mean())
    # severity of mistakes of lam=0.5: chosen value vs best value
    cv = np.array(r5["chosen_value"]); wrong = c5 == 0
    fa["lam05_mistakes_win_to_draw_or_loss"] = int(((true_v == 1) & wrong).sum())
    fa["lam05_mistakes_draw_to_loss"] = int(((true_v == 0) & wrong).sum())
    fa["lam05_n_mistakes"] = int(wrong.sum())
    # by game phase
    bins = [(10, 15), (16, 21), (22, 27), (28, 34)]
    phase = {}
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for lab, cc, col, ls in (("λ=0 (value)", c0, COL["strong"], "--"), ("λ=0.5 (mixed)", c5, COL["strong"], "-"),
                             ("λ=1 (rollouts)", c1, COL["none"], ":"),
                             ("SL policy only", np.array(pol["correct"]) if pol else None, "#999999", "-.")):
        if cc is None:
            continue
        ys = [float(cc[(plies >= a) & (plies <= b)].mean()) for a, b in bins]
        phase[lab] = ys
        ax.plot(range(len(bins)), np.array(ys) * 100, marker="o", ls=ls, color=col, label=lab, ms=4)
    counts = [int(((plies >= a) & (plies <= b)).sum()) for a, b in bins]
    ax.set_xticks(range(len(bins))); ax.set_xticklabels([f"{a}-{b}\n(n={c})" for (a, b), c in zip(bins, counts)], fontsize=7)
    ax.set_xlabel("stones on the board"); ax.set_ylabel("perfect-move acc. (%)")
    ax.legend(fontsize=6.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig("report/figs/phase.pdf"); plt.close()
    fa["phase_bins"] = bins; fa["phase_counts"] = counts; fa["phase_acc"] = phase
    # the value net's error on positions where lam=0 failed vs succeeded
    m = load("models/value_strong_s0.pt", "value")
    with torch.no_grad():
        pv = m(torch.from_numpy(X)).numpy()
    err = np.abs(pv - true_v)
    fa["strong_v_abs_err_when_lam0_wrong"] = float(err[c0 == 0].mean())
    fa["strong_v_abs_err_when_lam0_right"] = float(err[c0 == 1].mean())
    # policy prior on the perfect moves where lam=0.5 failed
    if pol:
        cp = np.array(pol["correct"])
        fa["policy_wrong_given_lam05_wrong"] = float((1 - cp[wrong]).mean())
        fa["policy_wrong_overall"] = float((1 - cp).mean())
summary["failure"] = fa

# ---------------------------------------------------------------- matches
summary["matches"] = {k: {kk: v[kk] for kk in ("games", "a_wins", "draws", "b_wins", "a_score")}
                      for k, v in R.get("matches", {}).items()}
json.dump(summary, open("results/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1)[:6000])
