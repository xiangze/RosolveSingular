r"""core_probe.py — 解消をせずに core の g と rank J(0) だけを取る

なぜこれが要るか
----------------
`exact_star.py --only dln` は θ\* の構成と縮約までは通るが、その後の
**13 変数 core の解消で OOM する** (手元でも 8 GB、ユーザ環境でも「強制終了」)。

しかし `core_cap` が必要とするのは `core_gens` と `core_vars` だけで、
これは `_eliminate_regular` の出力、つまり**解消の前段**で得られる。
解消は `λ_core` の値を出すためだけに必要で、その報告値 (3) は既知。
よって残る未知 `g` と `rank J(0)` は**解消を一切せずに取れる**。

判定
----
    (訂正 2026-12-02) `λ_core <= g/2` は実 RLCT には成り立たない。
    判定には Newton/τ の LP を使う (`core_bound.tau_adapted`)。
                    過大評価が外部の論拠で捕まる。
    rank J(0) = g -> core は滑らかな完全交叉なので λ_core = g/2 が**厳密**。
                    g = 3 なら λ_core = 3/2 で、参照 λ = 4 = 5/2 + 3/2 と一致。
    それ以外     -> cap では捕まらない。解消器の中を読む必要がある。

メモリ
------
縮約までなので軽い。`sp.Matrix(gens).jacobian(V).rank()` は core が
13 変数・生成元数本なら小さい行列。念のため `--skip-rank` で飛ばせる。
"""
from __future__ import annotations
import argparse
import sys
import numpy as np
import sympy as sp

REPO = "/home/claude/repo/rs"
sys.path.insert(0, REPO)
sys.path.insert(0, "/home/claude/work")


def build_exact_dln(H=(3, 3, 3), n_data=24, seed=0):
    """exact_star.py と同じ、厳密に階数 1 の θ* (整数ベクトルの外積)。"""
    rng = np.random.default_rng(seed)
    while True:
        Ws, ok = [], True
        for i in range(len(H) - 1):
            p = rng.integers(-3, 4, size=H[i]).astype(float)
            q = rng.integers(-3, 4, size=H[i + 1]).astype(float)
            if not np.any(p) or not np.any(q):
                ok = False
                break
            Ws.append(np.outer(p, q))
        if not ok:
            continue
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        if np.linalg.matrix_rank(P, tol=1e-12) != 1:
            continue
        X = rng.integers(-4, 5, size=(n_data, H[-1])).astype(float)
        if np.linalg.matrix_rank(X, tol=1e-12) < H[-1]:
            continue
        return Ws, X


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="3-3-3")
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--skip-rank", action="store_true",
                    help="rank J(0) の計算を飛ばす (g だけ見る)")
    ap.add_argument("--dump", default="",
                    help="core を srepr で書き出すファイル")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch_rlct import fiber_ideal_from_torch
    import nn_rlct as NR

    H = tuple(int(x) for x in a.H.split("-"))
    Ws, Xn = build_exact_dln(H, a.n_data)

    # --- 有理化が恒等写像であることを確認 (exact_star と同じ検査) ---
    def rat(v):
        v = float(v)
        return sp.Integer(0) if abs(v) <= 1e-8 else \
            sp.Rational(v).limit_denominator(10 ** 6)
    exact = all(sp.Rational(float(v)) == rat(v)
                for W in Ws for v in np.asarray(W).ravel()) and \
        all(sp.Rational(float(v)) == rat(v) for v in Xn.ravel())
    ranks = [int(np.linalg.matrix_rank(W, tol=1e-12)) for W in Ws]
    rranks = [sp.Matrix([[rat(v) for v in row] for row in W]).rank()
              for W in Ws]
    print(f"=== core の g と rank J(0) を解消せずに取る (H={H}) ===")
    print(f"  float の因子の階数 {ranks} -> 有理化後 {rranks}、"
          f"有理化は恒等 {exact}")
    if not (exact and rranks == [1] * len(Ws)):
        print("  **構成が厳密でない。中止。**")
        return 1

    mods = []
    for W in reversed(Ws):
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False).double()
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        mods.append(lin)
    model = nn.Sequential(*mods).double()
    X = torch.tensor(Xn, dtype=torch.float64)

    # --- ファイバーイデアル (ここは軽い) ---
    out = fiber_ideal_from_torch(
        model, X, loss="regression",
        params=[n for n, _ in model.named_parameters()])
    gens = list(out["generators"])
    variables = list(out["variables"])
    sym = out.get("symmetry_vectors")
    print(f"  生成元 {len(gens)} 本、変数 {len(variables)}")

    # --- 縮約: local_rlct_from_ideal の解消前の段だけを再現 ---
    gens = NR._linear_reduce(gens, variables)
    free = [v for v in variables
            if not any(v in g.free_symbols for g in gens)]
    if sym:
        gauge, _ = NR._gauge_fix(sym, variables)
        if gauge:
            sub0 = {v: 0 for v in gauge}
            gens = NR._linear_reduce(
                [sp.expand(g.subs(sub0)) for g in gens], variables)
    else:
        gauge = []
    rest = [v for v in variables if v not in set(free) | set(gauge)]
    core_gens, core_vars, regular = NR._eliminate_regular(gens, rest)
    lam_reg = sp.Rational(len(regular), 2)
    print(f"  自由 {len(free)}  ゲージ {len(gauge)}  正則 {len(regular)} "
          f"-> λ_reg = {lam_reg}  core {len(core_vars)} 変数 / "
          f"{len(core_gens)} 生成元")
    print("  (ここまでで解消は一度も走っていない)")

    if a.dump:
        with open(a.dump, "w") as fh:
            fh.write("# core_vars\n")
            for v in core_vars:
                fh.write(sp.srepr(v) + "\n")
            fh.write("# core_gens\n")
            for g in core_gens:
                fh.write(sp.srepr(g) + "\n")
        print(f"  -> core を {a.dump} に書き出した")

    g = len(core_gens)
    print(f"\n  g = {g}")
    print("  ※ `λ_core <= g/2` (Krull) は **実 RLCT には成り立たない**ので"
          "判定に使いません。")
    print("     反例: 12 変数を 3 個ずつ 4 ブロックに分け f_j = Σ_{i∈B_j} x_i²"
          " とすると")
    print("     K = Σ f_j² ≍ |x|⁴ で実零点は原点のみ、斉次性より"
          " Vol{K≤ε} = ε³·const なので λ = 3 > g/2 = 2。")
    print("     Krull は複素余次元の主張で、RLCT は実体積の指数です。")

    if a.skip_rank:
        print("  rank J(0) は --skip-rank で省略")
        rank = None
    else:
        V = list(core_vars)
        at0 = {v: 0 for v in V}
        J = sp.Matrix([[sp.diff(gg, v).subs(at0) for v in V]
                       for gg in core_gens])
        rank = J.rank()
        print(f"  rank J(0) = {rank}  ({J.shape[0]}x{J.shape[1]} 行列)")

    # 健全な上界は Newton/τ の線形計画だけ。しかも λ は線形座標変換で不変
    # なので、2 次部分の共通核を座標軸に乗せて取り直すと真に強くなる。
    tau = tau_a = dimL = None
    try:
        from core_bound import tau_bound, tau_adapted
        opt, _w, _st = tau_bound(list(core_gens), list(core_vars))
        tau = (sp.Rational(opt).limit_denominator(10 ** 6) / 2
               if opt is not None else None)
        tau_a, dimL = None, 0
        t0, t1, dimL, _g2, _Y = tau_adapted(list(core_gens), list(core_vars))
        tau_a = t1
    except Exception as e:                                     # noqa: BLE001
        print(f"  (τ 上界を計算できませんでした: {type(e).__name__})")

    print("\n=== 判定 ===")
    if rank is not None and rank == g:
        ex = sp.Rational(g, 2)
        print(f"  **rank J(0) = g = {g} なので core は滑らかな完全交叉。**")
        print(f"     ここでは g/2 = {ex} は上界ではなく**達成される厳密値**"
              f"なので使えます。λ_core = {ex}、m = 1。")
        print(f"     => λ = {lam_reg} + {ex} = {lam_reg + ex}"
              f"{'  参照と一致' if lam_reg + ex == 4 else ''}")
        return 0

    if rank is not None:
        print(f"  rank J(0) = {rank} < g = {g} なので core は退化。"
              " 完全交叉の厳密パスは使えません。")
    if tau is not None:
        print(f"  健全な上界 (Newton/τ の LP): λ_core <= {tau}")
    if tau_a is not None and dimL:
        print(f"  2 次部分の共通核 dim L = {dimL} に適合する座標で取り直すと"
              f" λ_core <= {tau_a}")
    best = None
    for t in (tau, tau_a):
        if t is not None:
            best = t if best is None else min(best, t)
    if best is not None:
        print(f"  => **健全に言えるのは λ_core <= {best}、"
              f"λ <= {lam_reg} + {best} = {lam_reg + best}**"
              f"   (参照 λ_DLN = 4)")
        reported = sp.Integer(3)    # 解消器がこの core で返した値 (既知)
        if best < reported:
            print(f"  解消器の λ_core = {reported} はこの上界 {best} を"
                  f"超えるので**棄却されます**。")
        else:
            print(f"  解消器の λ_core = {reported} は上界 {best} の内側なので"
                  "、この上界では棄却できません。")
    print("\n  次に回すもの:")
    print("    python -m exp.core_resolve  --core <dump>  # 単元を落として解消")
    print("    python -m exp.core_bound --adapted --core <dump>")
    print("    python -m exp.verify_resolution --core <dump> --adapted")
    print("    python -m exp.invariance_tests  --core <dump> --lam-reg 5/2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
