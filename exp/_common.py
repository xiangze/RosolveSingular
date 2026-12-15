"""one_case.py / profile_case.py / fix_pivot2.py の共通部分。

同じディレクトリに置いて `python one_case.py ...` のように使う。
RosolveSingular のリポジトリ直下か、その下の exp/ に置けばパスは自動で通る。
引数なしで走らせると使い方と層の一覧を出す。
"""
from __future__ import annotations
import os
import sys
from typing import List

import numpy as np


def setup_path() -> None:
    """リポジトリ直下を sys.path に入れる。exp/ に置かれていても動く。"""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [here, os.path.dirname(here), os.getcwd(),
             os.path.join(here, "exp"), os.path.join(os.path.dirname(here), "exp")]
    for p in cands:
        if p and p not in sys.path:
            sys.path.insert(0, p)
    for p in cands:
        if os.path.isdir(os.path.join(p, "rlct")):
            if p not in sys.path:
                sys.path.insert(0, p)
            ep = os.path.join(p, "exp")
            if os.path.isdir(ep) and ep not in sys.path:
                sys.path.insert(0, ep)
            return


USAGE = """\
使い方:
    python {prog} H r 層の番号 n_data {extra}

  H         層の幅をハイフン区切りで。例 3-3-3   (H[-1] が入力次元)
  r         教師行列の階数。例 1
  層の番号  dln_strata の順番 (0 から)。-1 を渡すと「全ゼロの層」
            = exp/core_probe.py の外積点 theta* と同じ層を自動で選ぶ
  n_data    データ点の数。例 3 (X が列フルランクなら lambda は不変){extra_doc}

例 (測定を再現する):
    python {prog} 3-3-3 1 -1 3{extra_ex}      # theta* の層
    python {prog} 3-3-3 1  0 3{extra_ex}      # 速い層  (約 1 秒)
    python {prog} 3-3-3 1  3 3{extra_ex}      # 遅い層  (約 450 秒)
"""


def parse_or_usage(prog: str, argv: List[str], *, with_timeout: bool):
    """引数を解釈する。足りなければ使い方と層の一覧を出して終了する。"""
    need = 5 if with_timeout else 4
    extra = "[timeout]" if with_timeout else ""
    extra_doc = ("\n  timeout   1 ケースの制限時間 (秒)。省略時 600"
                 if with_timeout else "")
    extra_ex = " 600" if with_timeout else ""
    if len(argv) < need:
        print(USAGE.format(prog=prog, extra=extra, extra_doc=extra_doc,
                           extra_ex=extra_ex))
        H = [int(x) for x in (argv[1] if len(argv) > 1 else "3-3-3").split("-")]
        r = int(argv[2]) if len(argv) > 2 else 1
        try:
            list_strata(H, r)
        except Exception as e:                                 # noqa: BLE001
            print(f"(層の一覧を出せませんでした: {type(e).__name__}: {e})")
        raise SystemExit(2)
    H = [int(x) for x in argv[1].split("-")]
    r, si, nd = int(argv[2]), int(argv[3]), int(argv[4])
    to = int(argv[5]) if (with_timeout and len(argv) > 5) else 600
    return H, r, si, nd, to


def list_strata(H: List[int], r: int) -> None:
    """H, r の層を番号つきで並べる。どの番号を渡せばよいかの早見表。"""
    import rlct.closers.strata_closer as SC
    from fractions import Fraction
    Hr = [h - r for h in H]
    rho = SC.jacobian_rank_at(H, r) if r else 0
    print(f"H = {tuple(H)}、r = {r}、縮約形状 Hr = {tuple(Hr)}、ρ = {rho}")
    if min(Hr) <= 0:
        print("  Hr に 0 以下があるので層は空です。")
        return
    st = SC.dln_strata(Hr, seed=0)
    print(f"  {'番号':>4} {'λ_pred':>7} {'codim':>6} {'ord_I':>6} "
          f"{'縮約部の階数':>14}   備考")
    for i, (orb, cod, oI, _rp) in enumerate(st):
        lam = Fraction(rho, 2) + Fraction(cod, 2 * oI)
        Ws = stratum_weights_for(H, r, orb)
        ranks = [int(np.linalg.matrix_rank(W[r:, r:], tol=1e-12)) for W in Ws]
        note = "<- 全ゼロ (-1 で選べる、θ* と同じ層)" if not any(ranks) else ""
        print(f"  {i:>4} {str(lam):>7} {cod:>6} {oI:>6} {str(ranks):>14}   {note}")


def stratum_weights_for(H, r, orb):
    """strata_sweep.stratum_weights を呼ぶ。無い場合はここで組む。"""
    import rlct.closers.strata_closer as SC
    try:
        from strata_sweep import stratum_weights
        return stratum_weights(SC, list(H), r, orb)
    except Exception:                                          # noqa: BLE001
        pass
    L = len(H) - 1
    Hr = [h - r for h in H]
    d = list(reversed(Hr))
    mats = SC._representative(d, orb)
    out = []
    for i in range(L):
        red = mats[L - 1 - i]
        assert red.shape == (Hr[i], Hr[i + 1]), (
            f"規約の取り違え: mats[{L-1-i}] は {red.shape}、"
            f"期待は ({Hr[i]}, {Hr[i+1]})")
        W = np.zeros((H[i], H[i + 1]), dtype=float)
        for t in range(r):
            W[t, t] = 1.0
        for a in range(Hr[i]):
            for b in range(Hr[i + 1]):
                W[r + a, r + b] = float(red[a, b])
        out.append(W)
    return out


def pick_stratum(H, r, si):
    """層の番号から (orb, codim, ord_I, Ws, 縮約部の階数) を返す。si<0 で全ゼロ層。"""
    import rlct.closers.strata_closer as SC
    Hr = [h - r for h in H]
    st = SC.dln_strata(Hr, seed=0)
    if si < 0:
        for orb, cod, oI, _rp in st:
            Ws = stratum_weights_for(H, r, orb)
            if all(not np.any(W[r:, r:]) for W in Ws):
                break
        else:
            raise SystemExit("全ゼロの層が見つかりません。")
    else:
        if si >= len(st):
            raise SystemExit(
                f"層の番号 {si} は範囲外です (この形状の層は {len(st)} 個、"
                f"0 〜 {len(st)-1})。引数なしで走らせると一覧が出ます。")
        orb, cod, oI, _rp = st[si]
        Ws = stratum_weights_for(H, r, orb)
    ranks = [int(np.linalg.matrix_rank(W[r:, r:], tol=1e-12)) for W in Ws]
    return orb, cod, oI, Ws, ranks


def make_exact_data(n_data: int, n_in: int, seed: int = 1, *,
                    identity: bool = True) -> np.ndarray:
    r"""列フルランクの整数データ。rank が足りないと fiber ideal が変わる。

    `identity=True`(既定)なら `n_in` 行の単位行列を返す。

    **これは近似ではない。** λ は `X` が列フルランクであれば不変で、
    `n_data` を 3〜24 で振って 4/4 一致することを実測で確認済みである。
    一方で**費用は `X` の選び方で 2 桁変わる**。

    | `X` | 総項数 | 係数の最大 | 遅い層の時間 |
    |---|---|---|---|
    | 24 点の乱数 | 780 | — | 449.6 s |
    | 乱数 3×3 | 90 | 4 | **648.9 s** |
    | **`I₃`** | **39** | **1** | **0.2 s** |

    しかも `X = I` では (3,3,3) r=1 のミラー対の **277〜692 倍の時間差が
    完全に消える**(0.4 s 対 0.2 s)。乱数 `X` では総項数がほぼ同じ (90 対 91)
    なのに 692 倍なので、費用差は生成元の大きさではなく **`X` が与える構造**に
    ある。詳細は `claude/elimination-pivot-cost.md`。

    したがって**最も条件の良い `X = I` を選ぶのが単に正しい**。乱数の `X` が
    要るのは、λ の `X` 非依存性そのものを検査するときだけである
    (`identity=False` にする)。
    """
    if identity:
        if n_data < n_in:
            raise SystemExit(
                f"n_data={n_data} が入力次元 {n_in} より小さいので列フルランクに"
                f" できません。n_data は {n_in} 以上にしてください。")
        X = np.zeros((n_data, n_in), dtype=float)
        for i in range(n_in):
            X[i, i] = 1.0
        return X
    try:
        from strata_sweep import make_exact_data as f
        return f(n_data, n_in, seed=seed)
    except Exception:                                          # noqa: BLE001
        pass
    rng = np.random.default_rng(seed)
    if n_data < n_in:
        raise SystemExit(
            f"n_data={n_data} が入力次元 {n_in} より小さいので列フルランクに"
            f" できません。n_data は {n_in} 以上にしてください。")
    for _ in range(400):
        X = rng.integers(-4, 5, size=(n_data, n_in)).astype(float)
        if np.linalg.matrix_rank(X, tol=1e-12) == n_in:
            return X
    raise SystemExit("フル列階数のデータが作れませんでした。")


def solve(Ws, X, *, timeout: int, max_depth: int = 12):
    """theta での lambda_local。(lam, m, lam_reg, lam_core, core の本数, 秒)。"""
    try:
        from strata_sweep import lam_local
        return lam_local(Ws, X, timeout=timeout, max_depth=max_depth)
    except Exception:                                          # noqa: BLE001
        pass
    import signal
    import time
    import sympy as sp
    import torch
    import torch.nn as nn
    from rlct.models.torch_rlct import torch_local_rlct

    class _TO(Exception):
        pass

    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    Xt = torch.tensor(X, dtype=torch.float64)
    t0 = time.time()
    signal.signal(signal.SIGALRM,
                  lambda *_: (_ for _ in ()).throw(_TO()))
    signal.alarm(max(int(timeout), 1))
    try:
        rep = torch_local_rlct(model, Xt, loss="regression",
                               params=[n for n, _ in model.named_parameters()],
                               max_depth=max_depth)
        signal.alarm(0)
    except _TO:
        signal.alarm(0)
        return None, None, None, None, None, time.time() - t0
    Lc = rep.local
    return (sp.Rational(Lc.rlct), Lc.multiplicity,
            sp.Rational(getattr(Lc, "lam_regular", 0) or 0),
            sp.Rational(getattr(Lc, "lam_core", 0) or 0),
            len(getattr(Lc, "core_gens", []) or []), time.time() - t0)
