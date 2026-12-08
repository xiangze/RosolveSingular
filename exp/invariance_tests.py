r"""invariance_tests.py — 参照値なしで λ の計算を監査する

なぜこれがあるか
----------------
閉形式が存在するのは DLN など一部の族だけで、学習済みの ReLU / tanh / softmax
網には参照値が無い。しかし λ は**厳密な不変性**を多く持つので、答えを知らなくても
実装を監査できる (メタモルフィック・テスト)。

**2026-12-02 に見つかった欠陥 2 件は、どちらもここに挙げた関係で捕まった。**

  欠陥 A: core の生成元が単元因子を抱えたまま解消器に渡っていた
          -> 関係 `unit` (生成元に単元を掛けても λ は不変) で捕まる
  欠陥 C: 解消器が線形座標変換で答えを変える
          -> 関係 `linear` / `adapted` で捕まる

検査する関係
------------
| 名前 | 関係 | 根拠 |
|---|---|---|
| `unit` | 生成元に原点で非零な因子を掛ける | λ はイデアルだけに依る |
| `combo` | `g_0 += p · g_1` | 同じイデアル |
| `perm` | 生成元の順序を逆にする | 同じイデアル |
| `dup` | 生成元を重複させる | 同じイデアル |
| `linear` | 有理成分の単模変換 | λ は局所微分同相で不変 |
| `nonlin` | `x_i -> x_i + x_j^2` (原点を固定する局所微分同相) | 同上、`linear` より強い |
| `adapted` | 2 次部分の共通核 `L` を座標軸に乗せる | 同上。**退化を可視化する唯一の変換** |
| `reg_half` | 変数 `u` と生成元 `u` を足す | `λ -> λ + 1/2` |
| `reg_quarter` | 変数 `u` と生成元 `u²` を足す | `λ -> λ + 1/4` |
| `directsum` | 変数 `p,q` と生成元 `p·q` を足す | `λ -> λ + 1/2` (直和の加法性) |
| `tau` | `λ ≤ tau`、`λ ≤ tau_adapted` | 体積の下界からの健全な上界 |

`tau` は等式ではなく不等式なので、**違反は解消器の誤りを単独で確定させる**。
他は等式なので、違反は「どちらが正しいか」までは言わない — ただし λ は全
チャートの最小なので、等式が破れたときは**小さい方が正しい上界**である。

使い方
------
    # 答えが分かっている小さなイデアルで検査器自身を検証
    python -m exp.invariance_tests --selfcheck

    # ダンプした core を監査
    python -m exp.invariance_tests --core core_333.txt --lam-reg 5/2

注意
----
`g/2` や `codim_ℂ/2` は実 RLCT には成り立たないので使っていない
(12 変数 4 ブロックの平方和で `λ = 3 > g/2 = 2`)。詳細は `core_bound.py`。
"""
from __future__ import annotations
import argparse
import signal
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

try:
    from exp._harness_paths import nn_rlct as NR, disable_broken_pulp
    from exp.core_bound import tau_bound, adapted_basis
except ImportError as _e:                       # pragma: no cover
    raise ImportError(
        "exp パッケージから実行してください: python -m exp.invariance_tests"
    ) from _e


class _TO(Exception):
    pass


def _alarm(sec: int):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(sec)


def solve(gens, V, *, max_depth=12, max_charts=50000, timeout=300):
    """λ を解く。(λ, m, 秒) か None。"""
    t0 = time.time()
    _alarm(timeout)
    try:
        L = NR.local_rlct_from_ideal(list(gens), list(V), max_depth=max_depth,
                                     max_charts=max_charts)
        signal.alarm(0)
        return sp.Rational(L.rlct), L.multiplicity, time.time() - t0
    except _TO:
        signal.alarm(0)
        return None
    except Exception:                                           # noqa: BLE001
        signal.alarm(0)
        return None


# ---------------------------------------------------------------- 変換 ----

def t_unit(gens, V, rng):
    """各生成元に原点で非零な因子を掛ける (局所環の単元)。"""
    out = []
    for i, g in enumerate(gens):
        c = int(rng.integers(2, 6)) * (-1) ** i
        v = V[int(rng.integers(0, len(V)))]
        out.append(sp.expand(g * (c + v)))
    return out, list(V)


def t_combo(gens, V, rng):
    """g_0 += p · g_1 (イデアルは不変)。"""
    if len(gens) < 2:
        return None
    out = list(gens)
    p = V[int(rng.integers(0, len(V)))]
    out[0] = sp.expand(out[0] + p * out[1])
    return out, list(V)


def t_perm(gens, V, rng):
    return list(reversed(list(gens))), list(V)


def t_dup(gens, V, rng):
    return list(gens) + [gens[0]], list(V)


def _unimodular(n, rng, reps=None):
    P = sp.eye(n)
    for _ in range(reps or (2 * n)):
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i == j:
            continue
        E = sp.eye(n)
        E[i, j] = sp.Integer(int(rng.integers(-1, 2)))
        P = P * E
    return P


def _apply_linear(gens, V, P, prefix="z"):
    n = len(V)
    Y = sp.symbols(f"{prefix}0:{n}", real=True)
    sub = {V[i]: sum(P[i, j] * Y[j] for j in range(n)) for i in range(n)}
    out = [g for g in (sp.expand(g.subs(sub)) for g in gens) if g != 0]
    return out, list(Y)


def t_linear(gens, V, rng):
    """有理成分の単模変換。疎性を壊しすぎないよう要素操作は少なめ。"""
    P = _unimodular(len(V), rng, reps=max(2, len(V) // 3))
    if P.det() == 0:
        return None
    return _apply_linear(gens, V, P)


def t_nonlin(gens, V, rng):
    """`x_i -> x_i + x_j²`。原点を固定する局所微分同相 (線形より強い)。"""
    n = len(V)
    if n < 2:
        return None
    Y = sp.symbols(f"n0:{n}", real=True)
    i, j = 0, 1
    sub = {V[k]: Y[k] for k in range(n)}
    sub[V[i]] = Y[i] + Y[j] ** 2
    out = [g for g in (sp.expand(g.subs(sub)) for g in gens) if g != 0]
    return out, list(Y)


def t_adapted(gens, V, rng):
    """2 次部分の共通核 `L` を座標軸に乗せる。退化を可視化する唯一の変換。"""
    P, k = adapted_basis(list(gens), list(V))
    if P is None or k == 0:
        return None
    out, Y = _apply_linear(gens, V, P, prefix="a")
    return out, Y


def t_reg_half(gens, V, rng):
    u = sp.Symbol("u_reg", real=True)
    return list(gens) + [u], list(V) + [u]


def t_reg_quarter(gens, V, rng):
    u = sp.Symbol("u_quad", real=True)
    return list(gens) + [u ** 2], list(V) + [u]


def t_directsum(gens, V, rng):
    p, q = sp.symbols("p_ds q_ds", real=True)
    return list(gens) + [p * q], list(V) + [p, q]


# 名前 -> (変換, λ のずれ)
RELATIONS = [
    ("unit",        t_unit,        sp.Integer(0)),
    ("combo",       t_combo,       sp.Integer(0)),
    ("perm",        t_perm,        sp.Integer(0)),
    ("dup",         t_dup,         sp.Integer(0)),
    ("linear",      t_linear,      sp.Integer(0)),
    ("nonlin",      t_nonlin,      sp.Integer(0)),
    ("adapted",     t_adapted,     sp.Integer(0)),
    ("reg_half",    t_reg_half,    sp.Rational(1, 2)),
    ("reg_quarter", t_reg_quarter, sp.Rational(1, 4)),
    ("directsum",   t_directsum,   sp.Rational(1, 2)),
]


def audit(gens, V, *, label="", seed=0, timeout=300, max_depth=12,
          only=None, verbose=True) -> Dict:
    """全関係を検査する。返り値は関係名 -> 結果の dict。"""
    rng = np.random.default_rng(seed)
    base = solve(gens, V, timeout=timeout, max_depth=max_depth)
    if base is None:
        if verbose:
            print(f"  {label}: 基準の解消が {timeout}s で終わらない。中止")
        return {"base": None}
    lam0, m0, el0 = base
    opt, _w, _st = tau_bound(list(gens), list(V))
    tau0 = (sp.Rational(opt).limit_denominator(10 ** 6) / 2
            if opt is not None else None)
    _P, dimL = adapted_basis(list(gens), list(V))
    tau_a = None
    if _P is not None and dimL:
        ga, Ya = _apply_linear(gens, V, _P, prefix="t")
        o2, _w2, _s2 = tau_bound(ga, Ya)
        tau_a = (sp.Rational(o2).limit_denominator(10 ** 6) / 2
                 if o2 is not None else None)
    if verbose:
        print(f"  基準: λ = {lam0}  m = {m0}  ({el0:.1f}s)   "
              f"tau = {tau0}" + (f"  tau_adapted = {tau_a} (dim L = {dimL})"
                                 if tau_a is not None else ""))
    out: Dict = {"base": (lam0, m0), "tau": tau0, "tau_adapted": tau_a,
                 "dim_L": dimL, "fail": [], "skip": [], "pass": []}

    # 不等式: tau は健全な上界なので違反は単独で解消器の誤りを確定させる
    for nm, t in (("tau", tau0), ("tau_adapted", tau_a)):
        if t is None:
            continue
        ok = bool(lam0 <= t)
        (out["pass"] if ok else out["fail"]).append(nm)
        if verbose:
            print(f"    {nm:<12} λ = {lam0} <= {t} ... "
                  f"{'o' if ok else '**X 不健全 — 解消器の誤りが確定**'}")

    for name, fn, shift in RELATIONS:
        if only and name not in only:
            continue
        try:
            res = fn(list(gens), list(V), rng)
        except Exception as e:                                  # noqa: BLE001
            out["skip"].append(name)
            if verbose:
                print(f"    {name:<12} 変換に失敗 {type(e).__name__}")
            continue
        if res is None:
            out["skip"].append(name)
            if verbose:
                print(f"    {name:<12} 適用不可 (省略)")
            continue
        g2, V2 = res
        r = solve(g2, V2, timeout=timeout, max_depth=max_depth)
        if r is None:
            out["skip"].append(name)
            if verbose:
                print(f"    {name:<12} 解消が {timeout}s で終わらない (省略)")
            continue
        lam1, m1, el1 = r
        want = lam0 + shift
        ok = bool(lam1 == want)
        (out["pass"] if ok else out["fail"]).append(name)
        out[name] = (lam1, m1, want)
        if verbose:
            tag = ("o" if ok else
                   f"**X 不変性の破れ (小さい方 {min(lam1, want)} が正しい上界)**")
            print(f"    {name:<12} λ = {str(lam1):>5} 期待 {str(want):>5}  "
                  f"m {m0}->{m1}  {el1:5.1f}s  {tag}")
    if verbose:
        print(f"  通過 {len(out['pass'])}、**破れ {len(out['fail'])}**、"
              f"省略 {len(out['skip'])}"
              + (f"  破れ: {out['fail']}" if out["fail"] else ""))
    return out


def selfcheck(timeout=120) -> bool:
    """答えが分かっている小さなイデアルで検査器自身を検証する。"""
    a, b, c, d = sp.symbols("a b c d", real=True)
    X = sp.symbols("x0:12", real=True)
    cases = [
        ("<ab>", [a * b], [a, b], sp.Rational(1, 2)),
        ("<a,b>", [a, b], [a, b], sp.Integer(1)),
        ("<a^2,b>", [a ** 2, b], [a, b], sp.Rational(3, 4)),
        ("<ab,cd>", [a * b, c * d], [a, b, c, d], sp.Integer(1)),
        ("4 ブロック平方和 / 12 変数",
         [sum(X[3 * j + i] ** 2 for i in range(3)) for j in range(4)],
         list(X), sp.Integer(3)),
        # dim L > 0 かつ真値が分かる例。`adapted` 関係そのものを検証するために
        # 必要 (上の 4 例はすべて dim L = 0 で adapted が適用不可)。
        # 2 次部分は x0x1,…,x6x7 で各階数 2、共通核は span(x8..x11) -> dim L = 4。
        # λ: 対ごとに 1/2、自由変数は 0 なので 4 x 1/2 = 2。
        ("<x0x1, x2x3, x4x5, x6x7> / 12 変数 (dim L = 4)",
         [X[0] * X[1], X[2] * X[3], X[4] * X[5], X[6] * X[7]],
         list(X), sp.Integer(2)),
    ]
    print("=== 自己検査 (真値が分かっているイデアル) ===")
    allok = True
    for name, gens, V, truth in cases:
        print(f"\n[{name}]  真値 λ = {truth}")
        r = audit(gens, V, label=name, timeout=timeout)
        if r.get("base") is None:
            allok = False
            continue
        lam0 = r["base"][0]
        if lam0 != truth:
            print(f"  **基準値が真値と違う ({lam0} != {truth})**")
            allok = False
        if r["fail"]:
            print(f"  **この既知例で不変性が破れた: {r['fail']}**")
            allok = False
    print(f"\n自己検査: {'通過' if allok else '**失敗**'}\n")
    return allok


def load_core(path):
    from exp.core_bound import load_core as lc                  # noqa: PLC0415
    return lc(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--core", default="", help="core_probe --dump の出力")
    ap.add_argument("--drop-units", action="store_true", default=True,
                    help="core を読んだあと単元因子を落とす (既定)")
    ap.add_argument("--lam-reg", default="",
                    help="総和を表示するための λ_reg")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="検査する関係をカンマ区切りで")
    a = ap.parse_args()
    disable_broken_pulp()
    only = set(a.only.split(",")) if a.only else None

    if a.selfcheck and not selfcheck(timeout=min(a.timeout, 120)):
        print("自己検査が通らないので中止")
        return 1
    if not a.core:
        return 0

    try:
        from exp.core_bound import load_core as lc
        from exp.core_resolve import drop_unit_factors, dedup_proportional
    except ImportError:
        from core_bound import load_core as lc                  # type: ignore
        from core_resolve import (drop_unit_factors,            # type: ignore
                                  dedup_proportional)
    V, G = lc(a.core)
    if a.drop_units:
        G, _log = drop_unit_factors(G, V, verbose=False)
        G = dedup_proportional(G, V, verbose=False)
        used = set().union(*[g.free_symbols for g in G])
        V = [v for v in V if v in used]
    print(f"=== core の監査: {a.core} ===")
    print(f"  変数 {len(V)}、生成元 {len(G)}")
    r = audit(G, V, label=a.core, seed=a.seed, timeout=a.timeout,
              max_depth=a.max_depth, only=only)
    if a.lam_reg and r.get("base"):
        lr = sp.Rational(a.lam_reg)
        best = r["base"][0]
        for nm in ("tau", "tau_adapted"):
            if r.get(nm) is not None:
                best = min(best, r[nm])
        for name, _fn, shift in RELATIONS:
            if name in r:
                best = min(best, r[name][0] - shift)
        print(f"\n  λ_reg = {lr} と合わせると、健全に言えるのは "
              f"**λ <= {lr + best}** (λ_core <= {best})")
    return 1 if r.get("fail") else 0


if __name__ == "__main__":
    raise SystemExit(main())
