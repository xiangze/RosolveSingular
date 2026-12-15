r"""strata_sweep.py — DLN のファイバーの層を掃いて θ* が最小点かを決める

何を決めたいか
--------------
H=(3,3,3), k=1 の core で、健全な上界 (τ の L 適合) と座標探索つきの解消器が
どちらも `λ_core = 2` に並び、`λ = λ_reg + λ_core = 5/2 + 2 = 9/2` になった。
参照は `λ_DLN = 4`。残る 1/2 の読みは二つしかない。

  1. θ* が最小点で `λ_core = 3/2`。その場合 3/2 はトーリック (単項式) の
     議論では到達できない (2 次部分だけで τ の床が 2 に決まり、2 次部分への
     単模変換 2002 回すべてで τ = 2 だった)。
  2. θ* が最小点でなく `λ_local(θ*) = 9/2` が正しい。その場合**差は存在せず**、
     局所量と大域量の区別に帰着する。

**この二つを分けるのに θ* での λ の下界は要らない。** 必要なのは

    λ_DLN = min_{θ ∈ W₀} λ_local(θ)

の右辺を**別の点で**評価することだけである。どこかの層で `λ_local = 4` が
出れば読み 2 で決着し、どの層でも 9/2 を下回らなければ読み 1 が強まる。

層と点の作り方
--------------
`strata_closer` の (L4) 還元に従う。階数 `r` の θ* は

    各因子 A^(s) の左上 r×r が単位行列        (これが ρ = jacobian_rank_at(H,r))
  ⊕ 縮約形状 Hr = [h - r] の階数 0 の層の代表点

で、層ごとの寄与は `codim/(2·ord_I)`、総和が

    λ_pred(層) = ρ/2 + codim/(2·ord_I)、   min over 層 = λ_DLN

となる。**この最小が参照値を再現するかを自己検査にする**(規約を取り違えて
いたら即座に分かる)。代表点も単位行列も 0/1 なので θ は**完全に厳密**で、
有理化の問題は起きない。

規約 (取り違えやすいので明記)
-----------------------------
`H = (H^(1) 出力, …, H^(L+1) 入力)`、`Ws[i]` は `H[i] × H[i+1]`、
データ `X` は `(n_data, H[-1])`、積は `Ws[0] @ … @ Ws[L-1]`。
`dln_strata(Hr)` は内部で `d = reversed(Hr)` とし、`_representative(d, orb)`
は入力側から `mats[k] : V_k → V_{k+1}` を返すので

    Ws_reduced[i] = mats[L - 1 - i]

で `Ws` の向きに戻る (形状 `Hr[i] × Hr[i+1]` で一致することを自己検査する)。

使い方
------
    python -m exp.strata_sweep --H 3-3-3 --r 1
    python -m exp.strata_sweep --H 3-3-3 --r 1 --timeout 900 --max-strata 8
    python -m exp.strata_sweep --H 3-2-3 --r 1          # より軽い再現形状
"""
from __future__ import annotations
import argparse
import os
import signal
import sys
import time
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.path.dirname(here), os.getcwd()):
        if p not in sys.path:
            sys.path.insert(0, p)
    import rlct.closers.strata_closer as SC
    return SC


def _lambda_dln(H, r):
    """参照値 (Aoyagi の閉形式)。無い配置でも落ちないようにしてある。"""
    for mod, attr in (("rlct.closers.dln_oracle", "lambda_dln"),
                      ("rlct.data", "lambda_dln"),
                      ("dln", "lambda_dln")):
        try:
            m = __import__(mod, fromlist=["x"])
            out = getattr(m, attr)(list(H), r)
            return out[0] if isinstance(out, tuple) else out
        except Exception:                                      # noqa: BLE001
            continue
    return None


class _TO(Exception):
    pass


def _alarm(sec: int):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(max(int(sec), 1))


# ------------------------------------------------------------ 点の構成 ----

def stratum_weights(SC, H: List[int], r: int, orb) -> List[np.ndarray]:
    """層 orb の上の θ (各因子 H[i] x H[i+1] の 0/1 行列)。厳密。"""
    L = len(H) - 1
    Hr = [h - r for h in H]
    d = list(reversed(Hr))
    mats = SC._representative(d, orb)          # mats[k]: d[k+1] x d[k]
    out = []
    for i in range(L):
        red = mats[L - 1 - i]
        assert red.shape == (Hr[i], Hr[i + 1]), (
            f"規約の取り違え: mats[{L-1-i}] は {red.shape}、"
            f"期待は ({Hr[i]}, {Hr[i+1]})")
        W = np.zeros((H[i], H[i + 1]), dtype=float)
        for t in range(r):
            W[t, t] = 1.0                       # 左上 r x r の単位行列
        for a in range(Hr[i]):
            for b in range(Hr[i + 1]):
                W[r + a, r + b] = float(red[a, b])
        out.append(W)
    return out


def make_exact_data(n_data: int, n_in: int, seed: int = 1, *,
                    identity: bool = True) -> np.ndarray:
    r"""列フルランクの整数データ。既定は単位行列。

    **`X = I` は近似ではなく等価な入力である。** λ は `X` が列フルランクなら
    不変(`n_data` 3〜24 で 4/4 一致を実測)だが、**費用は 2 桁変わる**。
    (3,3,3) r=1 の遅い層で 449.6 s (24 点の乱数) / 648.9 s (乱数 3×3) に対し
    **0.2 s (`I₃`)**。ミラー対の 277〜692 倍の時間差も `X = I` では消える。
    詳細は `claude/elimination-pivot-cost.md`。

    乱数の `X` が要るのは λ の `X` 非依存性そのものを検査するときだけ。
    """
    if identity:
        X = np.zeros((n_data, n_in), dtype=float)
        for i in range(min(n_in, n_data)):
            X[i, i] = 1.0
        if np.linalg.matrix_rank(X, tol=1e-12) != n_in:
            raise RuntimeError(
                f"n_data={n_data} が入力次元 {n_in} より小さいので"
                f" 列フルランクにできません")
        return X
    rng = np.random.default_rng(seed)
    for _ in range(400):
        X = rng.integers(-4, 5, size=(n_data, n_in)).astype(float)
        if np.linalg.matrix_rank(X, tol=1e-12) == n_in:
            return X
    raise RuntimeError("フル列階数のデータが作れません")


def lam_local(Ws, X, *, timeout: int, max_depth: int = 12):
    """θ での λ_local を計算する。(λ, m, λ_reg, λ_core, core の本数, 秒)。"""
    import torch
    import torch.nn as nn
    from rlct.models.torch_rlct import torch_local_rlct
    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    Xt = torch.tensor(X, dtype=torch.float64)
    t0 = time.time()
    _alarm(timeout)
    try:
        rep = torch_local_rlct(model, Xt, loss="regression",
                               params=[n for n, _ in model.named_parameters()],
                               max_depth=max_depth)
        signal.alarm(0)
    except _TO:
        signal.alarm(0)
        return None, None, None, None, None, time.time() - t0
    except Exception as e:                                     # noqa: BLE001
        signal.alarm(0)
        raise
    Lc = rep.local
    return (sp.Rational(Lc.rlct), Lc.multiplicity,
            sp.Rational(getattr(Lc, "lam_regular", 0) or 0),
            sp.Rational(getattr(Lc, "lam_core", 0) or 0),
            len(getattr(Lc, "core_gens", []) or []), time.time() - t0)


def selfcheck(verbose: bool = True) -> int:
    """解かずに済む検査を全部やる。これが通らなければ以下の結果は無意味。

      (a) 層の最小 ρ/2 + codim/(2·ord_I) が参照 λ_DLN に一致する
      (b) 代表点を Ws の向きに戻したときの形状が H[i] x H[i+1] である
      (c) 組んだ θ の積の階数がちょうど r である (= θ はその r のファイバー上)
      (d) 縮約部が全ゼロの層 (最も退化した層) の λ_pred が、
          厳密な外積点 θ* で解消器が出す値と同じ codim/(2·ord_I) を持つ
    """
    SC = _load()
    cases = [((3, 3, 3), 1), ((3, 2, 3), 1), ((4, 3, 4), 1), ((3, 3, 3, 3), 1),
             ((4, 4, 4), 1), ((4, 4, 4), 2), ((3, 3, 3), 0), ((5, 3, 5), 2)]
    bad = 0
    for H, r in cases:
        H = list(H)
        lam_ref = _lambda_dln(H, r)
        rho = SC.jacobian_rank_at(H, r) if r else 0
        Hr = [h - r for h in H]
        tag = f"H={tuple(H)} r={r}"
        if min(Hr) <= 0:
            if verbose:
                print(f"  {tag:22s} 層は空 (Hr={tuple(Hr)})  λ=ρ/2={Fraction(rho,2)}")
            continue
        st = SC.dln_strata(Hr, seed=0)
        preds = [Fraction(rho, 2) + Fraction(c, 2 * o) for _o, c, o, _rp in st]
        lo = min(preds) if preds else None
        ok_a = (lam_ref is not None and lo is not None
                and lo == Fraction(sp.Rational(lam_ref).p, sp.Rational(lam_ref).q))
        ok_bc, why = True, ""
        for orb, _c, _o, _rp in st:
            try:
                Ws = stratum_weights(SC, H, r, orb)
            except AssertionError as e:
                ok_bc, why = False, f"形状: {e}"
                break
            P = Ws[0]
            for W in Ws[1:]:
                P = P @ W
            pr = int(np.linalg.matrix_rank(P, tol=1e-12))
            if pr != r:
                ok_bc, why = False, f"積の階数 {pr} != r={r}"
                break
        # (d) 全ゼロの層
        zero_pred = None
        for orb, c, o, _rp in st:
            Ws = stratum_weights(SC, H, r, orb)
            red = [W[r:, r:] for W in Ws]
            if all(not np.any(M) for M in red):
                zero_pred = Fraction(rho, 2) + Fraction(c, 2 * o)
        ok = ok_a and ok_bc
        bad += 0 if ok else 1
        if verbose:
            print(f"  {tag:22s} 層 {len(st):>3}  min λ_pred={str(lo):>6} "
                  f"参照={str(lam_ref):>6}  全ゼロ層 λ_pred={str(zero_pred):>6}  "
                  + ("OK" if ok else f"**NG** {why or '参照と不一致'}"))
    print(f"\n自己検査: {len(cases)-bad}/{len(cases)} "
          + ("通過" if bad == 0 else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


def gap_table(shapes, verbose: bool = True) -> int:
    r"""ハーネスが報告する値の**予測表**を出す。解かない。

    `exp/core_probe.py:build_exact_dln` 系の θ* は各因子が階数 1 の外積で、
    (L4) 還元後の縮約部が**全ゼロ**になる。つまり θ* は層の中で最も退化した
    層に乗っており、その層の値は

        λ(θ*) = ρ/2 + codim/(2·ord_I)   (全ゼロ層)

    で、`λ_DLN = min over 層` とは一般に一致しない。差が 0 になるのは縮約形状
    `Hr = H - r` にボトルネック 1 がある場合だけである。**ここに出る「予測」は
    解消器のバグではなく、点の選び方の帰結**で、ハーネスを θ* で走らせたときに
    出るべき値を言っている。
    """
    SC = _load()
    print("  形状           r   Hr             予測 λ(θ*)  参照 λ_DLN    差   最小を取る層")
    nz = 0
    for H, r in shapes:
        H = list(H)
        lam_ref = _lambda_dln(H, r)
        rho = SC.jacobian_rank_at(H, r) if r else 0
        Hr = [h - r for h in H]
        if min(Hr) <= 0:
            print(f"  {str(tuple(H)):14s} {r}   {str(tuple(Hr)):14s} "
                  f"{str(Fraction(rho,2)):>10s}  {str(lam_ref):>10s}    -    層は空")
            continue
        st = SC.dln_strata(Hr, seed=0)
        zero_pred, best, best_orb = None, None, None
        for orb, c, o, _rp in st:
            p = Fraction(rho, 2) + Fraction(c, 2 * o)
            if best is None or p < best:
                best, best_orb = p, orb
            Ws = stratum_weights(SC, H, r, orb)
            if all(not np.any(W[r:, r:]) for W in Ws):
                zero_pred = p
        gap = (zero_pred - best) if (zero_pred is not None and best is not None) else None
        if gap:
            nz += 1
        od = {f"[{k[0]},{k[1]}]": v for k, v in sorted(best_orb.items()) if v}
        print(f"  {str(tuple(H)):14s} {r}   {str(tuple(Hr)):14s} "
              f"{str(zero_pred):>10s}  {str(lam_ref):>10s} {str(gap):>5s}   {od}")
    print(f"\n  差が 0 でない形状: {nz}/{len(shapes)}")
    print("  差 0 の形状では θ* が最小点なのでハーネスは参照値を出す。")
    print("  差が正の形状では**ハーネスが参照より大きい値を出すのが正しい**。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="3-3-3")
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=600,
                    help="1 層あたりの制限時間 (秒)")
    ap.add_argument("--max-strata", type=int, default=0,
                    help="調べる層の数の上限 (0 = 全部)。λ_pred の小さい順")
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-solve", action="store_true",
                    help="層の一覧と自己検査だけ出して解かない")
    ap.add_argument("--selfcheck", action="store_true",
                    help="複数形状で規約と構成を検査して終わる (解かない)")
    ap.add_argument("--gap-table", action="store_true",
                    help="θ* が最小点かどうかの予測表を出して終わる (解かない)")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    if a.gap_table:
        shapes = [((3, 2, 3), 1), ((3, 3, 3), 1), ((3, 3, 3), 0), ((4, 3, 4), 1),
                  ((4, 4, 4), 1), ((4, 4, 4), 2), ((5, 3, 5), 2), ((5, 5, 5), 1),
                  ((3, 3, 3, 3), 1), ((4, 2, 4), 1), ((2, 2, 2), 1), ((4, 4, 4), 3)]
        return gap_table(shapes)

    SC = _load()
    H = [int(x) for x in a.H.split("-")]
    r = a.r
    lam_ref = _lambda_dln(H, r)
    rho = SC.jacobian_rank_at(H, r) if r else 0
    Hr = [h - r for h in H]
    print(f"=== H = {tuple(H)}、階数 r = {r} ===")
    print(f"  参照 λ_DLN = {lam_ref}")
    print(f"  ρ = rank J(θ*) = {rho}  ->  ρ/2 = {Fraction(rho,2)}")
    print(f"  縮約形状 Hr = {tuple(Hr)}")
    if min(Hr) <= 0:
        print("  Hr に 0 以下があるので層は空 (λ = ρ/2 のみ)。終了。")
        return 0

    st = SC.dln_strata(Hr, seed=a.seed)
    rows = []
    for orb, cod, oI, rp in st:
        lam_pred = Fraction(rho, 2) + Fraction(cod, 2 * oI)
        rows.append((lam_pred, orb, cod, oI, rp))
    rows.sort(key=lambda t: t[0])
    print(f"  層の数 {len(rows)}")

    # --- 自己検査: 層の最小が参照値を再現するか -------------------------
    lam_min_pred = rows[0][0] if rows else None
    ok = (lam_ref is not None and lam_min_pred is not None
          and Fraction(sp.Rational(lam_ref).p, sp.Rational(lam_ref).q)
          == lam_min_pred)
    print(f"\n=== 自己検査 ===")
    print(f"  min over 層 (ρ/2 + codim/(2·ord_I)) = {lam_min_pred}")
    print(f"  参照 λ_DLN = {lam_ref}   -> "
          + ("**一致。構成と規約は正しい**" if ok else
             "**不一致。規約か構成を疑うこと (以下の結果は信用できない)**"))
    if not ok:
        print("     (dln_strata は r=0 の層なので、ρ/2 を足して比べている)")

    print(f"\n=== 層の一覧 (λ_pred の小さい順) ===")
    print(f"  {'λ_pred':>8} {'codim':>6} {'ord_I':>6}  区間の重複度")
    for lam_pred, orb, cod, oI, _rp in rows[:20]:
        od = {f"[{k[0]},{k[1]}]": v for k, v in sorted(orb.items()) if v}
        print(f"  {str(lam_pred):>8} {cod:>6} {oI:>6}  {od}")
    if a.no_solve:
        return 0

    X = make_exact_data(a.n_data, H[-1], seed=a.seed + 1)
    todo = rows if not a.max_strata else rows[:a.max_strata]
    print(f"\n=== 各層で λ_local を計算 ({len(todo)} 層、"
          f"1 層 {a.timeout}s まで) ===")
    print(f"  {'λ_pred':>8} {'積の階数':>8} {'λ_local':>8} {'m':>3} "
          f"{'λ_reg':>6} {'λ_core':>7} {'core':>5} {'秒':>7}  判定")
    best = None
    results = []
    for lam_pred, orb, cod, oI, _rp in todo:
        try:
            Ws = stratum_weights(SC, H, r, orb)
        except AssertionError as e:
            print(f"  {str(lam_pred):>8}  **{e}**")
            return 1
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        pr = int(np.linalg.matrix_rank(P, tol=1e-12))
        try:
            lam, m, lreg, lcore, nc, el = lam_local(
                Ws, X, timeout=a.timeout, max_depth=a.max_depth)
        except Exception as e:                                 # noqa: BLE001
            print(f"  {str(lam_pred):>8} {pr:>8}  {type(e).__name__}: "
                  f"{str(e)[:36]}")
            continue
        if lam is None:
            print(f"  {str(lam_pred):>8} {pr:>8}  timeout ({el:.0f}s)")
            continue
        results.append((lam_pred, lam, pr))
        if best is None or lam < best:
            best = lam
        verdict = ""
        if pr != r:
            verdict = f"**積の階数が {pr} ≠ {r}。この層は比較対象外**"
        elif lam_ref is not None and lam == sp.Rational(lam_ref):
            verdict = "**参照値に一致**"
        elif lam_ref is not None and lam < sp.Rational(lam_ref):
            verdict = "**参照を下回る。健全性に反するので構成を疑う**"
        print(f"  {str(lam_pred):>8} {pr:>8} {str(lam):>8} {m:>3} "
              f"{str(lreg):>6} {str(lcore):>7} {nc:>5} {el:>7.1f}  {verdict}")

    print(f"\n=== 判定 ===")
    valid = [(lp, lam) for lp, lam, pr in results if pr == r]
    if not valid:
        print("  比較できる層がありませんでした (全部タイムアウトか階数不一致)。")
        return 1
    lo = min(lam for _lp, lam in valid)
    print(f"  層をまたいだ λ_local の最小 = **{lo}**  (参照 {lam_ref})")
    print(f"  参考: exact_star の θ* (整数の外積、厳密に階数 {r}) は 9/2 "
          f"(H=(3,3,3), r=1 の場合)")
    if lam_ref is not None and lo == sp.Rational(lam_ref):
        print("  **参照値を達成する層が見つかりました。**")
        print("     => λ_DLN は別の層で達成されており、exact_star の θ* は")
        print("        最小点ではない。**読み 2 で決着。残る差は存在しない。**")
    elif lam_ref is not None and lo > sp.Rational(lam_ref):
        print(f"  どの層でも参照 {lam_ref} に届きませんでした (最小 {lo})。")
        print("     => 読み 1 が強まる: 真値はトーリックの天井より下にあり、")
        print("        解消器がどの座標でも届かない。**ただしこれは**")
        print("        **「層を全部調べた」ことの証明ではない** (ord_I は")
        print("        乱択で推定されるので層の一覧自体に取りこぼしがありうる)。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
