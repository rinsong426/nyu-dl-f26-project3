"""Training: SL policy network on solver-optimal moves; value networks on self-play outcomes.

python -m c4.train split   --data data/solver_positions.npz            # make train/test split
python -m c4.train policy  --out models/policy.pt
python -m c4.train selfplay --policy models/policy.pt --games 60000 --out data/selfplay.npz
python -m c4.train value   --data data/selfplay.npz --n_games 60000 --seed 0 --out models/value_strong_s0.pt
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from c4.game import State, W, H
from c4.nets import PolicyNet, ValueNet, encode, legal_from_mask, masked_softmax, n_params

torch.set_num_threads(int(os.environ.get("NT", "2")))
torch.set_flush_denormal(True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------- split
def make_split(path, n_test=600, seed=0):
    d = np.load(path)
    vals = d["vals"].astype(np.int64)
    legal = vals > -9
    best = np.where(legal, vals, -99).max(1)
    n_opt = ((vals == best[:, None]) & legal).sum(1)
    decision = n_opt < legal.sum(1)  # at least one legal move is a mistake
    rng = np.random.default_rng(seed)
    idx_dec = np.flatnonzero(decision)
    test = rng.choice(idx_dec, size=min(n_test, len(idx_dec)), replace=False)
    is_test = np.zeros(len(vals), bool); is_test[test] = True
    train_idx = np.flatnonzero(~is_test)
    rng.shuffle(train_idx)
    n_val = max(1000, len(train_idx) // 20)
    split = {"test": test.tolist(), "val": train_idx[:n_val].tolist(), "train": train_idx[n_val:].tolist()}
    os.makedirs("data", exist_ok=True)
    with open("data/split.json", "w") as f:
        json.dump(split, f)
    print(f"{len(vals)} positions | decision positions {decision.sum()} ({decision.mean():.1%}) | "
          f"train {len(split['train'])} val {len(split['val'])} test {len(split['test'])}")
    return split


def flip_planes(x):
    return x[..., ::-1].copy()


# ---------------------------------------------------------------- policy (supervised on perfect play)
def train_policy(data_path, out, epochs=20, lr=1e-3, bs=256, seed=0, ch=64, blocks=4):
    set_seed(seed)
    d = np.load(data_path)
    split = json.load(open("data/split.json"))
    vals = d["vals"].astype(np.int64)
    legal = (vals > -9).astype(np.float32)
    best = np.where(legal > 0, vals, -99).max(1)
    target = ((vals == best[:, None]) & (legal > 0)).astype(np.float32)
    target /= target.sum(1, keepdims=True)
    X = encode(d["cur"], d["mask"])

    def batches(idx, shuffle=True):
        idx = np.array(idx)
        if shuffle:
            np.random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            yield b

    def acc(model, idx):
        model.eval(); hits = 0
        with torch.no_grad():
            for b in batches(idx, False):
                lg = model(torch.from_numpy(X[b])).numpy()
                a = masked_softmax(lg, legal[b]).argmax(1)
                hits += (target[b, :][np.arange(len(b)), a] > 0).sum()
        model.train()
        return hits / len(idx)

    model = PolicyNet(ch, blocks)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = []
    for ep in range(epochs):
        t0, tot, n = time.time(), 0.0, 0
        for b in batches(split["train"]):
            x, y, lm = X[b], target[b], legal[b]
            if np.random.rand() < 0.5:  # left-right mirror symmetry
                x, y, lm = flip_planes(x), y[:, ::-1].copy(), lm[:, ::-1].copy()
            lg = model(torch.from_numpy(x))
            lg = lg.masked_fill(torch.from_numpy(lm) == 0, -1e9)
            loss = -(torch.from_numpy(y) * F.log_softmax(lg, -1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
        sched.step()
        va, te = acc(model, split["val"]), acc(model, split["test"])
        hist.append({"epoch": ep + 1, "loss": tot / n, "val_opt": float(va), "test_opt": float(te), "sec": time.time() - t0})
        print(f"[policy] ep {ep+1:2d} loss {tot/n:.4f} val optimal-move {va:.3f} test(decision) {te:.3f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"state": model.state_dict(), "arch": {"ch": ch, "blocks": blocks}, "hist": hist}, out)
    print(f"saved {out} ({n_params(model):,} params)")


# ---------------------------------------------------------------- self-play with the SL policy -> value data
@torch.no_grad()
def selfplay(policy_path, n_games, out, seed=0, batch=2000, temp=1.0):
    """AlphaGo-style value data: play the policy against itself, insert one uniformly random move at a
    random step U, record the position right after it, and label it with the final outcome z.
    One position per game to avoid correlated samples."""
    from c4.nets import load
    set_seed(seed)
    pol = load(policy_path, "policy")
    rows = []
    t0 = time.time()
    while len(rows) < n_games:
        nb = min(batch, n_games - len(rows))
        states = [State() for _ in range(nb)]
        U = np.random.randint(0, 36, size=nb)
        rec = [None] * nb
        done = [False] * nb
        step = 0
        while not all(done):
            act = [i for i in range(nb) if not done[i]]
            cur = np.array([states[i].cur for i in act], dtype=np.uint64)
            msk = np.array([states[i].mask for i in act], dtype=np.uint64)
            lg = pol(torch.from_numpy(encode(cur, msk))).numpy() / temp
            p = masked_softmax(lg, legal_from_mask(msk))
            for j, i in enumerate(act):
                s = states[i]
                if step == U[i]:
                    c = random.choice(s.legal())
                else:
                    c = int(np.random.choice(W, p=p[j]))
                s = s.play(c)
                states[i] = s
                if step == U[i] and s.terminal() is None:
                    rec[i] = (s.cur, s.mask, s.moves)
                t = s.terminal()
                if t is not None:
                    done[i] = True
                    if rec[i] is not None:
                        # t is the value for the player to move at the end; convert to recorded player
                        z = t if (s.moves - rec[i][2]) % 2 == 0 else -t
                        rows.append((rec[i][0], rec[i][1], rec[i][2], z))
            step += 1
        print(f"[selfplay] {len(rows)}/{n_games} positions ({time.time()-t0:.0f}s)", flush=True)
    rows = rows[:n_games]
    np.savez_compressed(out, cur=np.array([r[0] for r in rows], np.uint64), mask=np.array([r[1] for r in rows], np.uint64),
                        moves=np.array([r[2] for r in rows], np.int16), z=np.array([r[3] for r in rows], np.float32))
    print(f"saved {out}")


# ---------------------------------------------------------------- value network
def train_value(data_path, n_games, out, epochs=20, lr=1e-3, bs=256, seed=0, ch=64, blocks=4):
    set_seed(seed)
    d = np.load(data_path)
    n_all = len(d["z"])
    idx = np.random.permutation(n_all)
    n_hold = 3000
    hold, pool = idx[:n_hold], idx[n_hold:]
    tr = pool[:n_games]
    X = encode(d["cur"], d["mask"]); Z = d["z"].astype(np.float32)
    # solver test positions: how close v(s) is to the true game value
    sp = np.load("data/solver_positions.npz"); split = json.load(open("data/split.json"))
    te = np.array(split["test"])
    Xt = encode(sp["cur"][te], sp["mask"][te])
    vt = sp["vals"][te].astype(np.int64); vt = np.where(vt > -9, vt, -99).max(1).astype(np.float32)
    model = ValueNet(ch, blocks)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    # same number of gradient steps regardless of data size, so 'weak' differs only in data
    steps_total = epochs * max(1, 60000 // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total)
    hist = []
    step = 0
    while step < steps_total:
        np.random.shuffle(tr)
        for i in range(0, len(tr), bs):
            b = tr[i:i + bs]
            x = X[b]
            if np.random.rand() < 0.5:
                x = flip_planes(x)
            loss = F.mse_loss(model(torch.from_numpy(x)), torch.from_numpy(Z[b]))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            step += 1
            if step % (steps_total // 10) == 0 or step == steps_total:
                model.eval()
                with torch.no_grad():
                    mh = F.mse_loss(model(torch.from_numpy(X[hold])), torch.from_numpy(Z[hold])).item()
                    pv = model(torch.from_numpy(Xt)).numpy()
                model.train()
                mt = float(((pv - vt) ** 2).mean()); sgn = float((np.sign(np.round(pv)) == vt).mean())
                hist.append({"step": step, "train_mse": loss.item(), "heldout_selfplay_mse": mh, "solver_test_mse": mt})
                print(f"[value n={n_games}] step {step}/{steps_total} train {loss.item():.3f} held-out(self-play z) {mh:.3f} "
                      f"vs true value: mse {mt:.3f}", flush=True)
            if step >= steps_total:
                break
    torch.save({"state": model.state_dict(), "arch": {"ch": ch, "blocks": blocks}, "hist": hist, "n_games": n_games}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "policy", "selfplay", "value"])
    ap.add_argument("--data", default="data/solver_positions.npz")
    ap.add_argument("--policy", default="models/policy.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--games", type=int, default=60000)
    ap.add_argument("--n_games", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs("models", exist_ok=True)
    if a.cmd == "split":
        make_split(a.data)
    elif a.cmd == "policy":
        train_policy(a.data, a.out or "models/policy.pt", epochs=a.epochs, seed=a.seed)
    elif a.cmd == "selfplay":
        selfplay(a.policy, a.games, a.out or "data/selfplay.npz", seed=a.seed)
    else:
        train_value(a.data, a.n_games, a.out or f"models/value_{a.n_games}_s{a.seed}.pt", epochs=a.epochs, seed=a.seed)
