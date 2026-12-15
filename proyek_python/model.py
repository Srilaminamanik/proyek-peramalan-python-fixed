"""XGBoost sederhana (squared error, exact greedy) dalam Python murni.

Logikanya sama dengan versi JavaScript sebelumnya: target = perubahan indeks dari
bulan lalu, fitur = nomor bulan, indeks bulan lalu (Lag-1), dan urutan bulan (tren).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

MN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
FN = ["Bulan", "Indeks bulan lalu", "Tren (urutan bulan)"]

SAMPLE = [182, 177.1, 187.9, 220.4, 227.5, 198.5, 188.5, 192.5, 189.5, 195.5, 201, 216.3, 209.6, 200, 205.3, 239.2, 234.1, 206.6, 200.2, 201.8, 198.1, 202.7, 203.5, 217.8, 208.2, 201.2, 215.3, 242.9, 223.5, 222.9, 203.3, 204.1, 201.1, 207.5, 207.9, 218.1, 210.5, 214.1, 235.4, 236.3, 228.1, 229, 212.4, 215.9, 210.6, 210.6, 209.7, 222, 211.5, 218.5, 248.3, 235.5, 232.4, 231.9, 222.3, 223.6, 218.3, 219.7, 222.9, 229.8, 223.6, 232.7, 256.7, 226.9, 223.4, 225, 224.9, 226.5, 219.5, 221.8]

DEFAULTS = dict(eta=0.3, lam=1.0, gamma=0.0, mcw=3, rounds=10, depth=1, hold=0, h=14)


@dataclass
class Node:
    w: float = 0.0
    f: int | None = None
    thr: float = 0.0
    gain: float = 0.0
    l: "Node | None" = None
    r: "Node | None" = None


def build(idx, X, g, depth, P, imp) -> Node:
    G = sum(g[i] for i in idx)
    H = len(idx)
    leaf = Node(w=-G / (H + P["lam"]))
    if depth >= P["depth"] or H < 2 * P["mcw"]:
        return leaf
    best = None  # (gain, f, thr)
    for f in range(len(FN)):
        s = sorted(idx, key=lambda i: X[i][f])
        GL = 0.0
        for k in range(len(s) - 1):
            GL += g[s[k]]
            if X[s[k]][f] == X[s[k + 1]][f]:
                continue
            HL = k + 1
            HR = H - HL
            if HL < P["mcw"] or HR < P["mcw"]:
                continue
            GR = G - GL
            gain = 0.5 * (GL * GL / (HL + P["lam"]) + GR * GR / (HR + P["lam"]) - G * G / (H + P["lam"])) - P["gamma"]
            if best is None or gain > best[0]:
                best = (gain, f, X[s[k]][f])
    if best is None or best[0] <= 0:
        return leaf
    gain, f, thr = best
    imp[f] += gain
    L = [i for i in idx if X[i][f] <= thr]
    R = [i for i in idx if X[i][f] > thr]
    return Node(f=f, thr=thr, gain=gain,
                l=build(L, X, g, depth + 1, P, imp),
                r=build(R, X, g, depth + 1, P, imp))


def walk(t: Node, x) -> float:
    while t.f is not None:
        t = t.l if x[t.f] <= t.thr else t.r
    return t.w


def rule_text(t: Node) -> str:
    def sg(v):
        return ("+" if v >= 0 else "−") + f"{abs(v):.2f}".replace(".", ",")
    if t.f is None:
        return sg(t.w)
    th = str(round(t.thr)) if t.f in (0, 2) else f"{t.thr:.1f}".replace(".", ",")
    a, b = rule_text(t.l), rule_text(t.r)
    wrap = lambda s: f"({s})" if "Jika" in s else s
    return f"Jika {FN[t.f]} ≤ {th}: {wrap(a)}; selain itu: {wrap(b)}"


def _metrics(rows, y, pred_fn):
    ape = ae = se = 0.0
    dA, dP = [], []
    for r in rows:
        lag, act = y[r["t"] - 1], y[r["t"]]
        d = pred_fn(r["x"])
        fit = lag + d
        ape += abs(act - fit) / abs(act)
        ae += abs(act - fit)
        se += (act - fit) ** 2
        dA.append(act - lag)
        dP.append(d)
    n = len(rows)
    mA = sum(dA) / n
    sst = sum((a - mA) ** 2 for a in dA)
    sse = sum((a - p) ** 2 for a, p in zip(dA, dP))
    return dict(n=n, mape=ape / n, mae=ae / n, rmse=math.sqrt(se / n),
                r2=(1 - sse / sst) if sst > 0 else float("nan"))


@dataclass
class Result:
    y: list
    start_year: int
    start_month0: int
    n: int
    train: list
    test: list
    metrics_train: dict
    metrics_test: dict | None
    forecast: list
    importance: list
    trees: list
    fit: dict = field(default_factory=dict)       # t -> nilai model (latih)
    fit_test: dict = field(default_factory=dict)  # t -> nilai model (uji)

    def label(self, i: int, short=False) -> str:
        t = self.start_year * 12 + self.start_month0 + i
        yr = t // 12
        return f"{MN[t % 12]} {str(yr)[-2:] if short else yr}"


def run_model(y, start_year, start_month0, P) -> Result:
    y = list(map(float, y))
    n = len(y)
    N = n - 1
    hold = min(P["hold"], N - 8)
    n_tr = N - hold
    m0 = start_month0
    rows = [dict(t=t, x=[(m0 + t) % 12 + 1, y[t - 1], t], tg=y[t] - y[t - 1]) for t in range(1, n)]
    tr, te = rows[:n_tr], rows[n_tr:]
    base = sum(r["tg"] for r in tr) / len(tr)
    X = [r["x"] for r in tr]
    idx_all = list(range(len(tr)))
    pred = [base] * len(tr)
    imp = [0.0] * len(FN)
    trees = []
    for _ in range(P["rounds"]):
        g = [p - r["tg"] for p, r in zip(pred, tr)]
        tree = build(idx_all, X, g, 0, P, imp)
        trees.append(tree)
        for i in range(len(tr)):
            pred[i] += P["eta"] * walk(tree, X[i])

    def pred_fn(x):
        s = base
        for t in trees:
            s += P["eta"] * walk(t, x)
        return s

    mt = _metrics(tr, y, pred_fn)
    mv = _metrics(te, y, pred_fn) if te else None

    fc, prev = [], y[-1]
    for k in range(P["h"]):
        d = pred_fn([(m0 + n + k) % 12 + 1, prev, n + k])
        prev += d
        fc.append(dict(i=n + k, v=prev, d=d))

    res = Result(y=y, start_year=start_year, start_month0=start_month0, n=n,
                 train=tr, test=te, metrics_train=mt, metrics_test=mv,
                 forecast=fc, importance=imp, trees=trees)
    res.fit = {r["t"]: r["x"][1] + pred_fn(r["x"]) for r in tr}
    res.fit_test = {r["t"]: r["x"][1] + pred_fn(r["x"]) for r in te}
    return res
