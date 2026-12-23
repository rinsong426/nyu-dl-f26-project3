"""Experiments: move accuracy against perfect play, and head-to-head games.

python -m c4.experiments accuracy --name E2 --configs configs_e2.json
python -m c4.experiments match --a '{...}' --b '{...}' --games 100
Every result is written to results/<name>.json with per-position outcomes, so tables and figures
are produced from saved results only.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch

from c4.game import State, new_seed, W
from c4.mcts import agent_mcts, agent_policy, agent_rollout_policy, agent_value_1ply
from c4.nets import Evaluator, load

torch.set_num_threads(1)
torch.set_flush_denormal(True)


def build_agent(cfg, seed):
    """cfg: {"type": "mcts"|"policy"|"value"|"rollout", "lam", "sims", "value": path, "prior": bool}"""
    seed_ref = new_seed(seed)
    pol = load(cfg.get("policy", "models/policy.pt"), "policy") if cfg["type"] in ("mcts", "policy") else None
    val = load(cfg["value"], "value") if cfg.get("value") and (cfg["type"] == "value" or cfg.get("lam", 1) < 1) else None
    ev = Evaluator(pol, val)
    t = cfg["type"]
    if t == "mcts":
        return agent_mcts(ev, cfg["lam"], cfg["sims"], seed_ref, cfg.get("prior", True), cfg.get("n_rollouts", 1))
    if t == "policy":
        return agent_policy(ev)
    if t == "value":
        return agent_value_1ply(ev)
    if t == "rollout":
        return agent_rollout_policy(seed_ref)
    raise ValueError(t)


def load_test(path="data/test_positions.npz", n=2000):
    """Fresh held-out decision positions (never in the training data), first n of them."""
    d = np.load(path)
    idx = list(range(min(n, len(d["vals"]))))
    states = [State(int(d["cur"][i]), int(d["mask"][i]), int(d["moves"][i])) for i in idx]
    return states, d["vals"][idx].astype(np.int64), d["moves"][idx].astype(np.int64)


def _acc_worker(args):
    cfg, chunk, wid, seed = args
    states, vals, _ = load_test()
    agent = build_agent(cfg, seed * 1000 + wid)
    out = []
    for i in chunk:
        t0 = time.time()
        a = agent(states[i])
        best = vals[i][vals[i] > -9].max()
        out.append((i, a, int(vals[i][a] == best), int(vals[i][a]), time.time() - t0))
    return out


def accuracy(cfg, workers=2, seed=0, limit=None):
    states, vals, moves = load_test()
    n = len(states) if limit is None else min(limit, len(states))
    chunks = [list(range(w, n, workers)) for w in range(workers)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_acc_worker, [(cfg, c, w, seed) for w, c in enumerate(chunks)])
    rows = sorted([r for p in parts for r in p])
    correct = np.array([r[2] for r in rows])
    rng = np.random.default_rng(0)
    boots = [correct[rng.integers(0, n, n)].mean() for _ in range(2000)]
    return {"cfg": cfg, "seed": seed, "n": n, "acc": float(correct.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "sec_per_move": float(np.mean([r[4] for r in rows])),
            "moves": [r[1] for r in rows], "correct": correct.tolist(), "chosen_value": [r[3] for r in rows]}


# ------------------------------------------------------------------ head-to-head games
def openings(n, plies=4, seed=123):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s = State()
        for _ in range(plies):
            s = s.play(rng.choice(s.legal()))
        if s.terminal() is None and s.key() not in seen:
            seen.add(s.key()); out.append(s)
    return out


def play_game(agent_x, agent_o, start):
    """agent_x moves first from `start` (start.moves is even for our openings). Returns +1 if X wins."""
    s = start
    agents = (agent_x, agent_o)
    turn = 0
    while True:
        t = s.terminal()
        if t is not None:
            if t == 0:
                return 0.0
            # player to move lost: the previous mover won
            return 1.0 if (turn - 1) % 2 == 0 else -1.0
        s = s.play(agents[turn % 2](s))
        turn += 1


def _match_worker(args):
    cfg_a, cfg_b, jobs, wid = args
    A = build_agent(cfg_a, 500 + wid)
    B = build_agent(cfg_b, 900 + wid)
    ops = openings(max(j[0] for j in jobs) + 1)
    res = []
    for k, a_first in jobs:
        r = play_game(A, B, ops[k]) if a_first else -play_game(B, A, ops[k])
        res.append((k, a_first, r))
    return res


def match(cfg_a, cfg_b, n_openings=50, workers=2):
    jobs = [(k, f) for k in range(n_openings) for f in (True, False)]
    chunks = [jobs[w::workers] for w in range(workers)]
    with mp.Pool(workers) as pool:
        parts = pool.map(_match_worker, [(cfg_a, cfg_b, c, w) for w, c in enumerate(chunks)])
    r = np.array([x[2] for p in parts for x in p])
    score = (np.sum(r == 1) + 0.5 * np.sum(r == 0)) / len(r)
    return {"a": cfg_a, "b": cfg_b, "games": int(len(r)), "a_wins": int(np.sum(r == 1)), "draws": int(np.sum(r == 0)),
            "b_wins": int(np.sum(r == -1)), "a_score": float(score)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["accuracy", "match"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--configs", help="json file: {label: cfg}")
    ap.add_argument("--a"); ap.add_argument("--b")
    ap.add_argument("--openings", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    path = f"results/{a.name}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    if a.cmd == "accuracy":
        cfgs = json.load(open(a.configs))
        for label, cfg in cfgs.items():
            key = f"{label}|seed{a.seed}"
            if key in res:
                continue
            t0 = time.time()
            r = accuracy(cfg, seed=a.seed, limit=a.limit)
            res[key] = r
            json.dump(res, open(path, "w"))
            print(f"{key:40s} acc {r['acc']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] "
                  f"{r['sec_per_move']*1000:.0f} ms/move ({time.time()-t0:.0f}s)", flush=True)
    else:
        ca, cb = json.loads(a.a), json.loads(a.b)
        t0 = time.time()
        r = match(ca, cb, a.openings)
        key = f"{a.a} VS {a.b}"
        res[key] = r
        json.dump(res, open(path, "w"))
        print(f"{r['a_wins']}-{r['draws']}-{r['b_wins']} score {r['a_score']:.3f} ({time.time()-t0:.0f}s)", flush=True)
