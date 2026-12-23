"""Policy and value networks (small CNNs, AlphaGo-style: two separate networks)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W, H = 7, 6
_BIT = np.array([[c * (H + 1) + r for c in range(W)] for r in range(H)], dtype=np.uint64)  # (H, W)


def encode(cur, mask):
    """cur, mask: uint64 arrays (N,) -> float32 (N, 2, H, W): [player to move, opponent]."""
    cur = np.asarray(cur, dtype=np.uint64)[:, None, None]
    mask = np.asarray(mask, dtype=np.uint64)[:, None, None]
    me = (cur >> _BIT) & np.uint64(1)
    opp = ((cur ^ mask) >> _BIT) & np.uint64(1)
    return np.stack([me, opp], axis=1).astype(np.float32)


def legal_from_mask(mask):
    mask = np.asarray(mask, dtype=np.uint64)
    top = np.array([1 << (c * (H + 1) + H - 1) for c in range(W)], dtype=np.uint64)
    return ((mask[:, None] & top[None, :]) == 0).astype(np.float32)


class Trunk(nn.Module):
    def __init__(self, ch=64, blocks=4):
        super().__init__()
        layers = [nn.Conv2d(2, ch, 3, padding=1), nn.ReLU()]
        for _ in range(blocks - 1):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class PolicyNet(nn.Module):
    """p(a|s): logits over 7 columns (illegal columns masked by the caller)."""
    def __init__(self, ch=64, blocks=4):
        super().__init__()
        self.trunk = Trunk(ch, blocks)
        self.head = nn.Conv2d(ch, 2, 1)
        self.fc = nn.Linear(2 * H * W, W)

    def forward(self, x):
        return self.fc(self.head(self.trunk(x)).flatten(1))


class ValueNet(nn.Module):
    """v(s) in [-1, 1]: expected outcome for the player to move."""
    def __init__(self, ch=64, blocks=4):
        super().__init__()
        self.trunk = Trunk(ch, blocks)
        self.head = nn.Conv2d(ch, 1, 1)
        self.fc1 = nn.Linear(H * W, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        h = self.head(self.trunk(x)).flatten(1)
        return torch.tanh(self.fc2(F.relu(self.fc1(h)))).squeeze(1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def masked_softmax(logits, legal):
    logits = np.where(legal > 0, logits, -1e9)
    logits = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(logits) * legal
    return e / e.sum(axis=-1, keepdims=True)


class Evaluator:
    """Fast single/batch inference with a cache keyed by position."""
    def __init__(self, policy=None, value=None):
        self.policy, self.value = policy, value
        for m in (policy, value):
            if m is not None:
                m.eval()
        self.cache_p, self.cache_v = {}, {}

    @torch.no_grad()
    def priors(self, cur, mask):
        k = cur + mask
        p = self.cache_p.get(k)
        if p is None:
            x = torch.from_numpy(encode([cur], [mask]))
            lg = self.policy(x).numpy()
            p = masked_softmax(lg, legal_from_mask([mask]))[0]
            self.cache_p[k] = p
        return p

    @torch.no_grad()
    def v(self, cur, mask):
        k = cur + mask
        v = self.cache_v.get(k)
        if v is None:
            v = float(self.value(torch.from_numpy(encode([cur], [mask]))).item())
            self.cache_v[k] = v
        return v


def load(path, kind):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = (PolicyNet if kind == "policy" else ValueNet)(**ck.get("arch", {}))
    m.load_state_dict(ck["state"])
    m.eval()
    return m
