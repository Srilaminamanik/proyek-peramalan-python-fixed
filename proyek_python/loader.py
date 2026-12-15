"""Membaca file Excel/CSV dan mencari deret angka bulanan (minimal 12 nilai)."""
from __future__ import annotations

import datetime as dt
import io
import re

import pandas as pd

MRE = re.compile(r"^(jan|feb|mar|apr|mei|may|jun|jul|agu|agt|ags|aug|sep|okt|oct|nov|des|dec)", re.I)
MIDX = dict(jan=0, feb=1, mar=2, apr=3, mei=4, may=4, jun=5, jul=6, agu=7, agt=7, ags=7,
            aug=7, sep=8, okt=9, oct=9, nov=10, des=11, dec=11)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def is_mon(v):
    return isinstance(v, str) and bool(MRE.match(v.strip()))


def col_name(i):
    s, i = "", i + 1
    while i > 0:
        s = chr(65 + (i - 1) % 26) + s
        i = (i - 1) // 26
    return s


def _clean(v):
    if v is None or (isinstance(v, float) and v != v) or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v


def read_grids(name: str, data: bytes) -> dict[str, list[list]]:
    """Kembalikan {nama_sheet: grid baris x kolom}."""
    if name.lower().endswith(".csv"):
        text = None
        for enc in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                text = data.decode(enc)
                break
            except UnicodeError:
                continue
        first = text.splitlines()[0] if text else ""
        sep = ";" if first.count(";") > first.count(",") else ("\t" if first.count("\t") > first.count(",") else ",")
        dfs = {"CSV": pd.read_csv(io.StringIO(text), header=None, sep=sep, dtype=object,
                                  skip_blank_lines=False, engine="python")}
    else:
        dfs = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object)
    out = {}
    for sh, df in dfs.items():
        grid = [[_clean(v) for v in row] for row in df.values.tolist()]
        for row in grid:  # CSV: ubah teks angka ("12,5" / "12.5") menjadi float
            for j, v in enumerate(row):
                if isinstance(v, str) and re.fullmatch(r"\s*-?\d+([.,]\d+)?\s*", v):
                    row[j] = float(v.strip().replace(",", "."))
        out[str(sh)] = grid
    return out


def _start_from_header(A, mr, c):
    m = MIDX.get(A[mr][c].strip()[:3].lower())
    for k in range(c, -1, -1):
        if mr <= 0:
            break
        try:
            v = int(float(A[mr - 1][k]))
        except (TypeError, ValueError, IndexError):
            continue
        if 1990 <= v <= 2100:
            return (v, m)
    return None


def candidates(A: list[list]) -> list[dict]:
    out = []
    W = max([len(r) for r in A] + [0])
    A = [r + [None] * (W - len(r)) for r in A]
    mr = -1
    for r in range(min(len(A), 15)):
        if sum(1 for v in A[r] if is_mon(v)) >= 6:
            mr = r
            break
    for r, row in enumerate(A):
        if r == mr or not isinstance(row[0], str):
            continue
        cols, cur = [], []
        for c in range(1, W + 1):
            if c < W and is_num(row[c]) and (mr < 0 or is_mon(A[mr][c])):
                cur.append(c)
            else:
                if len(cur) > len(cols):
                    cols = cur
                cur = []
        if len(cols) >= 12:
            start = _start_from_header(A, mr, cols[0]) if mr >= 0 else None
            out.append(dict(label="Baris: " + row[0].strip(), vals=[row[c] for c in cols], start=start))
    if out:
        return out
    for c in range(W):
        best, cur = [], []
        for i in range(len(A)):
            if is_num(A[i][c]):
                cur.append(i)
            else:
                if len(cur) > len(best):
                    best = cur
                cur = []
        if len(cur) > len(best):
            best = cur
        if len(best) < 12:
            continue
        first = best[0]
        hd = A[first - 1][c].strip() if first > 0 and isinstance(A[first - 1][c], str) else ""
        st = None
        for c2 in range(W):
            if isinstance(A[first][c2], (dt.datetime, dt.date)):
                st = (A[first][c2].year, A[first][c2].month - 1)
                break
        out.append(dict(label="Kolom " + col_name(c) + (": " + hd if hd else ""),
                        vals=[A[i][c] for i in best], start=st))
    return out


def pick_default(lst):
    for pat in (r"indeks total", r"indeks|total|nilai|penjualan"):
        for i, s in enumerate(lst):
            if re.search(pat, s["label"], re.I):
                return i
    return 0


def parse_text(text: str) -> list[float]:
    toks = [t for t in re.split(r"[\n\t;\s]+", text) if t]
    flat = []
    for t in toks:
        if re.fullmatch(r"-?\d+,\d+", t):
            flat.append(t.replace(",", "."))
        else:
            flat.extend(t.split(","))
    out = []
    for t in flat:
        try:
            v = float(t)
            if v == v and abs(v) != float("inf"):
                out.append(v)
        except ValueError:
            pass
    return out
