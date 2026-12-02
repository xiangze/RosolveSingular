r"""thm6_cones.py — 別の活性パターンの錐の内部にある θ ∈ W_0 で λ_local を測る

§7.4 の未解決問題の第 1 層。case D (M=2, 分割 3+1) で我々は λ_local = 8 を
厳密に得たが Thm 6 は 7 である。Thm 6 の λ はモデルと真の分布の組の量なので
**W_0 のどの θ でも 7**、つまり 7 = min_{θ∈W_0} λ_local(θ) のはずである。
ここでは「別の錐の内部」の θ を作って λ_local を測り、7 に届くかを見る。

構成は三つ。いずれも **各データ点での出力を厳密に保つ** (浮動小数の誤差のみ)。

  (A) dead        unit 0 が単独で群を実現 (重み v)、unit 1,2 を全データで死なせる
  (K) partial     unit 0,1 が群を実現、unit 2 だけ死なせる (パターンの差が最小)
  (H) alwayson    unit 1,2 を全データで常時オンにし、方向 (a',b') と (a',b')/2、
                  出力重み w と -2w。常時オンでは ReLU が恒等なので寄与は
                  w z' - 2w (z'/2) = 0 で厳密に消える。
                  死にユニットも零の出力重みも使わない構成。

いずれも前活性化が全点で非零 (錐の内部) であることを余裕込みで確認するので、
`boundary="active"` はそこで**制限ではなく厳密**である。

解釈
----
  λ_local = 7    -> 局所/大域の読みが確定。最小点が特定できた
  λ_local >= 8   -> 最小値は錐の内部ではない。壁の上を見る必要がある (第 2 層)
  λ_local < 7    -> λ_local >= λ_global = 7 に反する。case D に対する
                    Thm 6 の評価そのものが誤り
"""
from __future__ import annotations

import copy
import json
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import sympy as sp
REPO = "/home/claude/repo/rs"
from exp._harness_paths import apply_cap
from exp import thm6_check as T

GROUP_D: List[Tuple[List[int], List[float]]] = [([0, 1, 2], [1.0, 2.0, 3.0])]


# ----------------------------------------------------------------- 構成

def _cut_bias(Xf, a, frac: float = 0.5) -> float:
    """境界がデータを (おおよそ frac の位置で) 切り、かつ**どの点も境界上に
    乗らない**バイアスを返す。並べた射影値の隣り合う 2 つの中点を取る。

    中央値をそのまま使うと 1 点がちょうど 0 になり、θ が活性パターンの壁の
    上に乗る。壁の上では K が区分多項式になって `boundary="active"` は健全で
    なくなる (第 2 層の話) ので、ここでは錐の内部に入れる。
    """
    import torch
    z = torch.sort(Xf @ a).values
    k = max(1, min(len(z) - 1, int(round(frac * len(z)))))
    return -float(0.5 * (z[k - 1] + z[k]))


def _group_v(A1, units, cs):
    """群が実現している左ベクトル v = Σ_h c_h A1[:,h]。"""
    return sum(c * A1[:, h] for h, c in zip(units, cs))


def build_variant(base, X, kind: str, seed: int):
    """base と同じ関数を別の活性パターンで実現する θ を作る。"""
    import torch
    m = copy.deepcopy(base)
    lin1, lin2 = m[1], m[3]
    A2, B2, A1 = lin1.weight.data, lin1.bias.data, lin2.weight.data
    Xf = X.reshape(X.shape[0], -1)
    units, cs = GROUP_D[0]
    v = _group_v(A1, units, cs).clone()

    g = torch.Generator().manual_seed(9000 + seed)
    with torch.no_grad():
        if kind == "dead":
            # unit 0 が単独で群を実現。c_0 = 1 なので方向はそのまま、重みを v に
            A1[:, 0] = v
            for h in (1, 2):
                a = 0.3 * torch.randn(A2.shape[1], generator=g)
                A2[h] = a
                # 全点で前活性化 < 0 にする (余裕 1.0)
                B2[h] = -(float((Xf @ a).max()) + 1.0)
                A1[:, h] = torch.randn(A1.shape[0], generator=g)
        elif kind == "partial":
            # unit 0,1 が群を実現 (c = 1, 2)、unit 2 だけ死なせる
            A1[:, 0] = v / 2.0
            A1[:, 1] = v / 4.0
            a = 0.3 * torch.randn(A2.shape[1], generator=g)
            A2[2] = a
            B2[2] = -(float((Xf @ a).max()) + 1.0)
            A1[:, 2] = torch.randn(A1.shape[0], generator=g)
        elif kind == "alwayson":
            # unit 0 が単独で群を実現。unit 1,2 は常時オンで厳密に相殺する対
            A1[:, 0] = v
            a = 0.3 * torch.randn(A2.shape[1], generator=g)
            b = float((Xf @ a).abs().max()) + 1.0        # 全点で > 0 (余裕 1.0)
            w = torch.randn(A1.shape[0], generator=g)
            A2[1], B2[1], A1[:, 1] = a, b, w
            A2[2], B2[2], A1[:, 2] = a / 2.0, b / 2.0, -2.0 * w
        elif kind == "outremoved":
            # unit 0,1 が群を実現 (c = 1, 2)、unit 2 は**出力重みを厳密に 0**。
            # A1[:,h] = 0 なら A1[:,h](a_h x + b_h)_+ = 0 が**関数として**成立
            # するので (a_h, b_h) は generic でよく、境界がデータを切ってよい。
            # これは W_0,pop の中の点である (標本上の偶然に依存しない)。
            A1[:, 0] = v / 2.0
            A1[:, 1] = v / 4.0
            a = torch.randn(A2.shape[1], generator=g)
            A2[2] = a
            B2[2] = _cut_bias(Xf, a)               # 境界がデータを切り、かつ
            #                                        どの点も境界上に乗らない
            A1[:, 2] = 0.0
        elif kind == "outdead":
            # unit 0,1 が群を実現、unit 2 は出力重み 0 **かつ**全点で死に。
            # A1[:,2] = 0 が関数等式を与えるので θ ∈ W_0,pop であるが、境界が
            # データを切らないので摂動 δA1[:,2]·(a x+b)_+ は**標本上では恒等的
            # に 0**。つまり λ_local,n は出力除去ユニットのコスト (+1) を
            # 払わない。予測 λ_local,n = λ_dln(2,2,5,1) + λ_dln(2,1,5,1)
            #                          = 7/2 + 3 = 13/2 < 7。
            # これは Thm 6 の反証ではなく λ_local,n <= λ_local,pop の実測。
            A1[:, 0] = v / 2.0
            A1[:, 1] = v / 4.0
            a = torch.randn(A2.shape[1], generator=g)
            A2[2] = a
            B2[2] = -(float((Xf @ a).max()) + 1.0)      # 全点で死に (余裕 1.0)
            A1[:, 2] = 0.0
        elif kind == "outremoved2":
            # unit 0 が単独で群を実現、unit 1,2 の出力重みを厳密に 0
            A1[:, 0] = v
            for h in (1, 2):
                a = torch.randn(A2.shape[1], generator=g)
                A2[h] = a
                B2[h] = _cut_bias(Xf, a)
                A1[:, h] = 0.0
        else:
            raise ValueError(kind)
    return m


# ------------------------------------------------------- パターンの検査

def pattern(model, X):
    """(n, H) の前活性化と、その符号。"""
    import torch
    with torch.no_grad():
        z = model[1](X.reshape(X.shape[0], -1))
    return z, (z > 0)


def inspect(base, variant, X) -> Dict:
    import torch
    with torch.no_grad():
        y0, y1 = base(X), variant(X)
    z0, s0 = pattern(base, X)
    z1, s1 = pattern(variant, X)
    return dict(
        dy=float((y1 - y0).abs().max()),
        flips=int((s0 != s1).sum()),
        cells=int(s0.numel()),
        margin=float(z1.abs().min()),          # 錐の内部か (0 なら壁の上)
        active_per_unit=[int(c) for c in s1.sum(dim=0)],
    )


# ----------------------------------------------------------- 厳密計算

def _worker(payload, q):
    sys.path.insert(0, REPO)
    t0 = time.time()
    try:
        import torch
        T.disable_broken_pulp()
        from exp._harness_paths import torch_local_rlct

        N, H, M = payload["N"], payload["H"], payload["M"]
        model = T.make_model(N, H, M)
        model.load_state_dict({k: torch.tensor(v)
                               for k, v in payload["state"].items()})
        X = torch.tensor(payload["X"])
        rep = torch_local_rlct(
            model, X.reshape(X.shape[0], -1), loss="regression",
            params=[n for n, _ in model.named_parameters()],
            input_shape=(1, payload["side"], payload["side"]),
            max_vars=64, boundary="active", max_depth=12)
        L = rep.local
        q.put(dict(status="ok", lam=str(L.rlct), m=int(L.multiplicity),
                   lam_reg=str(L.lam_regular), lam_core=str(L.lam_core),
                   n_free=len(L.free_vars), n_gauge=len(L.gauge_fixed),
                   n_regular=len(L.regular_vars),
                   core_vars=[str(x) for x in L.core_vars],
                   core_gens=[sp.srepr(x) for x in L.core_gens],
                   notes=list(L.notes), t=round(time.time() - t0, 1)))
    except Exception as e:                                    # noqa: BLE001
        q.put(dict(status="error", note=f"{type(e).__name__}: {str(e)[:250]}",
                   t=round(time.time() - t0, 1)))


def solve(model, X, N, H, M, side, timeout) -> Dict:
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    payload = dict(N=N, H=H, M=M, side=side, X=X.numpy(),
                   state={k: w.detach().cpu().numpy()
                          for k, w in model.state_dict().items()})
    p = ctx.Process(target=_worker, args=(payload, q))
    p.start()
    try:
        res = q.get(timeout=timeout)
    except Exception:                                         # noqa: BLE001
        res = {"status": "timeout", "t": timeout}
    if p.is_alive():
        p.terminate()
    p.join(10)
    return res


def revive(gens_srepr):
    ns = {"Symbol": sp.Symbol, "Integer": sp.Integer, "Rational": sp.Rational,
          "Float": sp.Float, "Add": sp.Add, "Mul": sp.Mul, "Pow": sp.Pow}
    G = [sp.expand(sp.sympify(x, locals=ns)) for x in gens_srepr]
    if not G:
        return [], []
    V = sorted(set().union(*[x.free_symbols for x in G]), key=lambda s: s.name)
    return G, V


# ---------------------------------------------------------------- main

def main() -> int:
    import argparse

    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--n-data", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default="base,partial,dead,alwayson")
    ap.add_argument("--variant-seeds", default="0,1")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default="thm6_cones.json")
    a = ap.parse_args()

    N, H, M = a.N, a.H, a.M
    side = int(np.ceil(np.sqrt(N)))
    assert side * side == N, "N は平方数"

    g = torch.Generator().manual_seed(1000 + a.seed)
    X = torch.randn(a.n_data, 1, side, side, generator=g)
    base, groups, dead = T.build_case("D", N, H, M, a.seed)
    lam_t, th_t = T.thm6(groups, N)

    print(f"=== 別の錐の内部の θ ∈ W_0 で λ_local  "
          f"(case D, N={N}, H={H}, M={M}, 生成元 {a.n_data * M}) ===")
    print(f"  Thm 6 の予測 λ = {lam_t} (θ = {th_t})、"
          f"これまでに得た λ_local = 8 (厳密)")
    print(f"  d = {sum(p.numel() for p in base.parameters())}, "
          f"d/2 = {sum(p.numel() for p in base.parameters()) / 2}")
    print()
    print("  構成          vseed | 出力差  | 符号反転 | 余裕   | ユニット別活性 "
          "| 解消器 λ | core g/n r | cap 後 λ  m | status     | Thm6 と")
    print("  " + "-" * 128)

    recs: List[Dict] = []
    todo: List[Tuple[str, int]] = []
    for kind in a.kinds.split(","):
        if kind == "base":
            todo.append(("base", -1))
        else:
            todo += [(kind, int(s)) for s in a.variant_seeds.split(",")]

    for kind, vs in todo:
        mdl = base if kind == "base" else build_variant(base, X, kind, vs)
        ins = inspect(base, mdl, X)
        r = solve(mdl, X, N, H, M, side, a.timeout)
        lab = f"{kind:<13} {vs if vs >= 0 else '-':>5}"
        if r.get("status") != "ok":
            print(f"  {lab} | {ins['dy']:7.1e} | {ins['flips']:>5}/"
                  f"{ins['cells']:<3}| {ins['margin']:6.3f} | "
                  f"{str(ins['active_per_unit']):<14}| {r['status']}")
            recs.append(dict(kind=kind, vseed=vs, thm6=str(lam_t), **ins, **r))
            continue
        G, V = revive(r["core_gens"])
        cp = apply_cap(r["lam"], r["lam_reg"], r["lam_core"], r["m"], G, V)
        c = cp["cap"]
        d = sp.Rational(cp["lam"]) - sp.Rational(lam_t)
        eq = "**一致**" if d == 0 else (f"差 {d}" if d > 0 else f"**{d} 下回る**")
        print(f"  {lab} | {ins['dy']:7.1e} | {ins['flips']:>5}/"
              f"{ins['cells']:<3}| {ins['margin']:6.3f} | "
              f"{str(ins['active_per_unit']):<14}| "
              f"{str(r['lam']):>8} | {c.n_gens}/{c.n_vars} r={c.rank}    | "
              f"{str(cp['lam']):>6} {str(cp['m']):>2} | {cp['status']:<10} | "
              f"{eq}  [{r['t']}s]", flush=True)
        recs.append(dict(kind=kind, vseed=vs, thm6=str(lam_t), **ins,
                         lam_resolver=r["lam"], lam_reg=r["lam_reg"],
                         lam_core_resolver=r["lam_core"],
                         n_core_gens=c.n_gens, n_core_vars=c.n_vars,
                         rank=c.rank, lam_capped=str(cp["lam"]),
                         m_capped=cp["m"], cap_status=cp["status"],
                         cap_note=cp["note"], n_free=r["n_free"],
                         n_gauge=r["n_gauge"], n_regular=r["n_regular"],
                         t=r["t"]))
        json.dump(recs, open(a.out, "w"), default=str)

    ok = [r for r in recs if "lam_capped" in r]
    print("\n=== まとめ ===")
    print(f"  解けた {len(ok)}/{len(recs)}")
    print(f"  出力差の最大 {max(r['dy'] for r in recs):.2e} "
          f"(関数が不変であることの確認)")
    print(f"  余裕の最小   {min(r['margin'] for r in recs):.3f} "
          f"(0 より十分大きければ全点が錐の内部 = active は厳密)")
    if not ok:
        return 0
    vals = sorted({sp.Rational(r["lam_capped"]) for r in ok})
    best = min(vals)
    print(f"  得られた λ_local : {[str(x) for x in vals]}")
    print(f"  最小             : {best}   (Thm 6 = {lam_t})")
    if best == sp.Rational(lam_t):
        print("  => **局所/大域の読みが確定**。別の錐の内部に最小点がある。")
    elif best > sp.Rational(lam_t):
        print("  => 錐の内部では届かない。最小値は壁の上にある可能性が高い"
              " (第 2 層へ)。")
    else:
        print("  => λ_local,n < λ_global。原因は次の二つのどちらかで、"
              "いずれも Thm 6 の反証ではない。")
        print("     (a) θ が W_0,pop の外にある (死に / 常時オンが 16 点の"
              "標本上の偶然であって関数としての等式ではない場合)。")
        print("     (b) θ は W_0,pop の中だが、活性パターンを変えている"
              "ユニットの境界がデータを切らないので、標本がその摂動方向を"
              "見られない (outdead)。λ_local,n <= λ_local,pop の実測。")
        print("     どちらも `verify_structure` の境界条件 (活性割合 "
              "0.02〜0.98) が却下する配置である。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
