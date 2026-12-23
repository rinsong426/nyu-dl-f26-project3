"""AlphaGo-style Monte Carlo tree search (Silver et al., 2016), scaled down to Connect Four.

Selection   a = argmax_a  Q(s,a) + c_puct * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))
Expansion   a new leaf gets prior probabilities P from the SL policy network
Evaluation  V(leaf) = (1 - lam) * v_theta(leaf) + lam * z,   z = outcome of a fast rollout
Backup      N and W updated along the path (sign flips each ply);  Q = W / N
Move        the most visited root action
"""
import math

import numpy as np

from c4.game import W

C_PUCT = 1.5


class Node:
    __slots__ = ("P", "N", "Wsum", "children", "legal")

    def __init__(self, P, legal):
        self.P = P
        self.legal = legal
        self.N = np.zeros(W)
        self.Wsum = np.zeros(W)
        self.children = {}


def _priors(state, ev, use_prior):
    legal = state.legal_mask()
    if use_prior:
        return ev.priors(state.cur, state.mask), legal
    return legal / legal.sum(), legal


def _select(node, c_puct):
    n_tot = node.N.sum()
    q = np.divide(node.Wsum, node.N, out=np.zeros(W), where=node.N > 0)
    u = c_puct * node.P * math.sqrt(n_tot + 1e-8) / (1.0 + node.N)
    score = np.where(node.legal > 0, q + u, -np.inf)
    if n_tot == 0:  # first visit: follow the prior
        score = np.where(node.legal > 0, node.P, -np.inf)
    return int(np.argmax(score))


def leaf_value(state, ev, lam, seed_ref, n_rollouts=1):
    v = 0.0
    if lam < 1.0:
        v += (1.0 - lam) * ev.v(state.cur, state.mask)
    if lam > 0.0:
        v += lam * state.rollout(seed_ref, n=n_rollouts)
    return v


def search(state, ev, lam=0.5, sims=200, seed_ref=None, use_prior=True, c_puct=C_PUCT, n_rollouts=1):
    P, legal = _priors(state, ev, use_prior)
    root = Node(P, legal)
    for _ in range(sims):
        s, node, path = state, root, []
        while True:
            a = _select(node, c_puct)
            path.append((node, a))
            s = s.play(a)
            t = s.terminal()
            if t is not None:
                v = t
                break
            child = node.children.get(a)
            if child is None:
                Pc, lc = _priors(s, ev, use_prior)
                node.children[a] = Node(Pc, lc)
                v = leaf_value(s, ev, lam, seed_ref, n_rollouts)
                break
            node = child
        # v is for the player to move at the leaf; the parent that chose `a` gets -v
        for nd, a in reversed(path):
            v = -v
            nd.N[a] += 1
            nd.Wsum[a] += v
    return root


def best_move(root):
    n = np.where(root.legal > 0, root.N, -1)
    m = n.max()
    cands = np.flatnonzero(n == m)
    if len(cands) > 1:
        q = root.Wsum[cands] / np.maximum(root.N[cands], 1)
        return int(cands[np.argmax(q)])
    return int(cands[0])


# ------------------------------------------------------------------ agents (state -> move)
def agent_mcts(ev, lam, sims, seed_ref, use_prior=True, n_rollouts=1):
    def act(state):
        return best_move(search(state, ev, lam, sims, seed_ref, use_prior, n_rollouts=n_rollouts))
    return act


def agent_policy(ev):
    def act(state):
        return int(np.argmax(np.where(state.legal_mask() > 0, ev.priors(state.cur, state.mask), -1)))
    return act


def agent_value_1ply(ev):
    """Greedy one-ply lookahead with the value network: pick the move whose result is worst for the opponent."""
    def act(state):
        best, arg = -9, None
        for c in state.legal():
            s2 = state.play(c)
            t = s2.terminal()
            val = -t if t is not None else -ev.v(s2.cur, s2.mask)
            if val > best:
                best, arg = val, c
        return arg
    return act


def agent_rollout_policy(seed_ref):
    def act(state):
        return state.rollout_move(seed_ref)
    return act
