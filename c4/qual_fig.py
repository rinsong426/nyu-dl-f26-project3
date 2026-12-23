"""Qualitative example: one test position, the solver's verdict per column, and each search's move."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from c4.experiments import load_test
I = 84  # test position where lam=0 and lam=1 fail in different ways and lam=0.5 finds the win
states, vals, plies = load_test()
s, v = states[I], vals[I]
E2 = json.load(open("results/E2.json"))
mv = {lab: E2[k]["moves"][I] for lab, k in (("λ=0", "mcts_strong_lam0.0|seed0"), ("λ=0.5", "mcts_strong_lam0.5|seed0"), ("λ=1", "mcts_lam1.0|seed0"))}
rows = s.render().split("\n")[::-1]  # row 0 = bottom
fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.add_patch(Rectangle((-0.5, -0.5), 7, 6, color="#2c5fa8"))
for r in range(6):
    for c in range(7):
        ch = rows[r][c]
        col = {"X": "#e8c22a", "O": "#d9412b", ".": "white"}[ch]
        ax.add_patch(Circle((c, r), 0.4, color=col, ec="#1d3f72", lw=0.8))
lab = {1: "W", 0: "D", -1: "L", -9: ""}
for c in range(7):
    ax.text(c, -0.95, lab[int(v[c])], ha="center", va="center", fontsize=10, fontweight="bold",
            color={1: "#1b7f3b", 0: "#8a6d00", -1: "#b02020"}.get(int(v[c]), "k"))
y = 6.0
for name, c in mv.items():
    ok = v[c] == v[v > -9].max()
    ax.annotate(f"{name}", xy=(c, 5.45), xytext=(c, y + 0.35), ha="center", fontsize=8,
                color="#1b7f3b" if ok else "#b02020", arrowprops=dict(arrowstyle="->", color="#1b7f3b" if ok else "#b02020"))
    y += 0.55
ax.set_xlim(-0.6, 6.6); ax.set_ylim(-1.3, y + 0.6); ax.set_aspect("equal"); ax.axis("off")
plt.tight_layout(); plt.savefig("report/figs/qualitative.pdf"); print("moves", mv, "values", list(v), "yellow to move:", s.moves % 2 == 0)
