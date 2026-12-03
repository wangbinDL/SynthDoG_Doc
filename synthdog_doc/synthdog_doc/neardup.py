"""Near-duplicate detection with MinHash + LSH over character 5-grams (works for every script, no tokeniser).

  sig = MinHasher(num_perm=64).signature(text)
  lsh = LSH(bands=16)          # 16 bands x 4 rows: pairs with Jaccard >= ~0.6 collide with high probability
  lsh.add(key, sig); lsh.query(sig) -> candidate keys
"""
import hashlib
import re
import unicodedata
from collections import defaultdict

import numpy as np

_P = (1 << 61) - 1
_WS = re.compile(r"\s+")
_DIG = re.compile(r"\d")


def norm(text, digits=True):
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    t = _WS.sub(" ", t).strip()
    return _DIG.sub("0", t) if not digits else t


def shingles(text, k=5):
    t = norm(text)
    if len(t) <= k:
        return {t} if t else set()
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def _h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


class MinHasher:
    def __init__(self, num_perm=64, seed=7):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, _P - 1, size=num_perm, dtype=np.uint64)
        self.b = rng.randint(0, _P - 1, size=num_perm, dtype=np.uint64)
        self.n = num_perm

    def signature(self, text, k=5):
        sh = shingles(text, k)
        if not sh:
            return np.full(self.n, np.iinfo(np.uint64).max, dtype=np.uint64)
        h = np.fromiter((_h64(s) for s in sh), dtype=np.uint64, count=len(sh))
        # (a*h + b) mod 2^64 is a universal-enough hash family for MinHash at this scale
        v = (h[:, None] * self.a[None, :] + self.b[None, :])
        return v.min(axis=0)


def jaccard_est(s1, s2):
    return float((s1 == s2).mean())


class LSH:
    def __init__(self, bands=16):
        self.bands = bands
        self.tables = [defaultdict(list) for _ in range(bands)]

    def _keys(self, sig):
        r = len(sig) // self.bands
        return [sig[i * r:(i + 1) * r].tobytes() for i in range(self.bands)]

    def add(self, key, sig):
        for t, k in zip(self.tables, self._keys(sig)):
            t[k].append(key)

    def query(self, sig):
        out = set()
        for t, k in zip(self.tables, self._keys(sig)):
            out.update(t.get(k, ()))
        return out
