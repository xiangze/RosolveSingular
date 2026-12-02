r"""exact_star.py — theta* を厳密な有理数で構成して解き直す。

動機
----
`torch_rlct` は重みを成分ごとに `limit_denominator(max_den)` で有理化する。
階数 1 の行列や平行なベクトルの成分を近くの有理数に置き換えると、**公差では
なく厳密に**その一致が壊れる (実測: 階数 [1,1] -> [3,3]、c=2 倍の平行性が
階数 2 になる)。すると solver は正則点を渡されていることになり、
lambda_reg = rank J(0)/2 がそのまま大きく出る。

対策はここでやるように **theta* を最初から整数・二進有理数で作る**こと。
整数と 1/2 のような二進有理数は float で厳密に表現され、
`sp.Rational(float(v)).limit_denominator(10**6)` がその値を厳密に返すので、
有理化が恒等写像になり、意図した一致が記号段階でも厳密に成立する。

検証する二点
------------
  DLN (3,3,3) k=1 : 参照 lambda_DLN = 4   (従来 9/2)
  Thm 6 case D    : 参照 lambda = lambda_DLN(2,3,5,1) + lambda_DLN(2,1,5,1)
                             = 4 + 3 = 7  (従来 8)
"""
from __future__ import annotations
import argparse
import sys
import numpy as np
import sympy as sp

REPO = "/home/claude/repo/rs"
sys.path.insert(0, REPO)

MAX_DEN = 10 ** 6
ZERO_TOL = 1e-8


# ----------------------------------------------------------------------
# 有理化が恒等写像であることの検査
# ----------------------------------------------------------------------
def rat(v) -> sp.Rational:
    v = float(v)
    if abs(v) <= ZERO_TOL:
        return sp.Integer(0)
    return sp.Rational(v).limit_denominator(MAX_DEN)


def rat_exact(arr) -> bool:
    """配列の全成分で 有理化 == 元の値 か (= 有理化が情報を落とさないか)。"""
    a = np.asarray(arr, dtype=float).ravel()
    return all(sp.Rational(float(v)) == rat(v) for v in a)


def rat_matrix(W) -> sp.Matrix:
    W = np.atleast_2d(np.asarray(W, dtype=float))
    return sp.Matrix([[rat(v) for v in row] for row in W])


# ----------------------------------------------------------------------
# float64 を保つビルダー (float32 への暗黙の降格を避ける)
# ----------------------------------------------------------------------
def linear_f64(n_in, n_out, W, b=None):
    import torch
    import torch.nn as nn
    lin = nn.Linear(n_in, n_out, bias=b is not None).double()
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(np.asarray(W, dtype=float)))
        if b is not None:
            lin.bias.copy_(torch.tensor(np.asarray(b, dtype=float)))
    return lin


# ----------------------------------------------------------------------
# DLN (3,3,3) k=1、厳密に階数 1
# ----------------------------------------------------------------------
def build_dln_exact(H=(3, 3, 3), n_data=24, seed=0):
    """各因子を整数ベクトルの外積にして、厳密に階数 1 にする。"""
    rng = np.random.default_rng(seed)
    Ws = []
    for i in range(len(H) - 1):
        # 整数成分の外積 -> 成分は整数 -> float で厳密 -> 有理化も厳密
        p = rng.integers(-3, 4, size=H[i]).astype(float)
        q = rng.integers(-3, 4, size=H[i + 1]).astype(float)
        while not np.any(p):
            p = rng.integers(-3, 4, size=H[i]).astype(float)
        while not np.any(q):
            q = rng.integers(-3, 4, size=H[i + 1]).astype(float)
        Ws.append(np.outer(p, q))
    # 積が階数 1 であること (隣接する q と p が直交していないこと) を確かめる
    P = Ws[0]
    for W in Ws[1:]:
        P = P @ W
    if np.linalg.matrix_rank(P, tol=1e-12) != 1:
        return build_dln_exact(H, n_data, seed + 1)
    X = rng.integers(-4, 5, size=(n_data, H[-1])).astype(float)
    if np.linalg.matrix_rank(X, tol=1e-12) < H[-1]:
        return build_dln_exact(H, n_data, seed + 1)
    return Ws, X


def check_dln_exact(Ws, X, k=1):
    out = {}
    out["float の因子の階数"] = [int(np.linalg.matrix_rank(W, tol=1e-12))
                                for W in Ws]
    out["有理化後の因子の階数"] = [rat_matrix(W).rank() for W in Ws]
    R = rat_matrix(Ws[0])
    for W in Ws[1:]:
        R = R * rat_matrix(W)
    out["有理化後の積の階数"] = R.rank()
    out["有理化は恒等"] = all(rat_exact(W) for W in Ws) and rat_exact(X)
    out["ok"] = (out["有理化後の因子の階数"] == [k] * len(Ws)
                 and out["有理化後の積の階数"] == k and out["有理化は恒等"])
    return out


# ----------------------------------------------------------------------
# Thm 6 case D、厳密に平行な 3 本 + 単独 1 本
# ----------------------------------------------------------------------
def build_thm6_D_exact(N=4, H=4, M=2, n_data=16, seed=0):
    """A2[0:3] = c_h * a (厳密に平行)、B2[0:3] = c_h * b0。

    データは整数、バイアスは半整数にするので前活性化は常に Z + 1/2、
    つまり **どの点も境界に乗らない** (壁ではなく錐の内部)。
    """
    import torch
    coeffs = [1.0, 2.0, 3.0]                      # 群 {0,1,2} の倍率

    # --- theta* は n_data に依存させない -----------------------------
    # 以前は受理ループが X も引いていたので、n_data ごとに別の theta* に
    # なり、「λ の n 依存」を測ったつもりで別の点を測っていた。
    prng = np.random.default_rng(10_000 + seed)
    while True:
        a = prng.integers(-3, 4, size=N).astype(float)
        a3 = prng.integers(-3, 4, size=N).astype(float)
        A1 = prng.integers(-2, 3, size=(M, H)).astype(float)
        if not np.any(a) or not np.any(a3):
            continue
        if np.linalg.matrix_rank(np.stack([a, a3]), tol=1e-12) != 2:
            continue                              # unit 3 は群と平行でないこと
        if not np.any(A1[:, 3]):                  # unit 3 の出力重みが非零
            continue
        if not np.any(sum(c * A1[:, h] for h, c in enumerate(coeffs))):
            continue                              # 群の実効出力重みが非零
        break
    b0, b3 = -0.5, -0.5                           # 半整数: 前活性化は Z+1/2
    A2 = np.zeros((H, N)); B2 = np.zeros(H)
    for h, c in enumerate(coeffs):
        A2[h], B2[h] = c * a, c * b0
    A2[3], B2[3] = a3, b3

    # --- データだけを引き直す ----------------------------------------
    drng = np.random.default_rng(seed)
    for _ in range(4000):
        X = drng.integers(-4, 5, size=(n_data, N)).astype(float)
        if n_data >= N and np.linalg.matrix_rank(X, tol=1e-12) < N:
            continue
        pre = X @ A2.T + B2
        frac = (pre > 0).mean(axis=0)
        if np.any(np.abs(pre) < 0.25):            # 壁に乗っている点がある
            continue
        if np.any(frac < 0.15) or np.any(frac > 0.85):
            continue                              # どのユニットも境界がデータを切る
        model = torch.nn.Sequential(
            torch.nn.Flatten(),
            linear_f64(N, H, A2, B2),
            torch.nn.ReLU(),
            linear_f64(H, M, A1)).double()
        info = dict(active_frac=[round(float(f), 3) for f in frac],
                    margin=round(float(np.abs(pre).min()), 4),
                    coeffs=coeffs, a=a.tolist(), a3=a3.tolist(),
                    A1=A1.tolist())
        return model, torch.tensor(X), (A2, B2, A1), info
    raise RuntimeError(f"n_data={n_data} で条件を満たすデータを引けませんでした")


def check_thm6_exact(A2, B2, A1, X, coeffs):
    out = {}
    # 群の 3 本を (a_h | b_h) として積む: 形は (3, N+1)
    G = rat_matrix(np.column_stack([A2[:3], B2[:3].reshape(-1, 1)]))
    out["有理化後の群の階数"] = G.rank()         # 1 なら厳密に平行
    cos = [float(np.dot(A2[0], A2[h]) /
                 np.linalg.norm(A2[0]) / np.linalg.norm(A2[h]))
           for h in range(3)]
    out["float の cos"] = [round(c, 15) for c in cos]
    out["有理化は恒等"] = (rat_exact(A2) and rat_exact(B2)
                           and rat_exact(A1) and rat_exact(X))
    out["ok"] = out["有理化後の群の階数"] == 1 and out["有理化は恒等"]
    return out


# ----------------------------------------------------------------------
def solve(model, X, label, timeout=None, max_depth=12):
    from exp._harness_paths import torch_local_rlct
    rep = torch_local_rlct(model, X, loss="regression",
                           params=[n for n, _ in model.named_parameters()],
                           boundary="active", max_vars=64, max_depth=max_depth)
    L = rep.local
    print(f"    {label}: lambda = {L.rlct}  (lam_reg {L.lam_regular} + "
          f"lam_core {L.lam_core}), m = {L.multiplicity}, "
          f"自由 {len(L.free_vars)} ゲージ {len(L.gauge_fixed)} "
          f"正則 {len(L.regular_vars)} core {len(L.core_vars)}")
    # core が空でなくなったので cap が効く。健全な上界 lam_core <= g/2 を当てる。
    if L.core_gens:
        from exp._harness_paths import apply_cap
        r = apply_cap(L.rlct, L.lam_regular, L.lam_core, L.multiplicity,
                      list(L.core_gens), list(L.core_vars))
        c = r["cap"]
        print(f"      cap: core 生成元 {c.g} 本 / 変数 {c.n_vars} / "
              f"rank J(0) = {c.rank}  -> 健全な上界 lam_core <= {c.hi}、"
              f"status {r['status']}、cap 後 lambda = {r['lam']}")
        print(f"      {c.note}")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="dln,thm6")
    ap.add_argument("--n-data", type=int, default=16)
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--max-depth", type=int, default=12)
    a = ap.parse_args()
    from exp._harness_paths import disable_broken_pulp
    disable_broken_pulp()
    from exp._harness_paths import lambda_dln
    only = a.only.split(",")

    if "dln" in only:
        print("=== DLN (3,3,3) k=1、theta* を厳密な整数の外積で構成 ===")
        Ws, X = build_dln_exact()
        chk = check_dln_exact(Ws, X)
        for key, val in chk.items():
            print(f"    {key}: {val}")
        lam_ref, th_ref = lambda_dln([3, 3, 3], 1)
        print(f"    参照 lambda_DLN = {lam_ref}, theta = {th_ref}  (従来 9/2)")
        if chk["ok"]:
            import torch
            model = torch.nn.Sequential(
                *[linear_f64(W.shape[1], W.shape[0], W)
                  for W in reversed(Ws)]).double()
            L = solve(model, torch.tensor(X), "厳密な theta*")
            print(f"    => {'**一致**' if L.rlct == lam_ref else '不一致'} "
                  f"({L.rlct} 対 {lam_ref})")
        else:
            print("    構成が厳密でないので解きません")
        print()

    if "thm6" in only:
        print("=== Thm 6 case D (N=4,H=4,M=2)、群を厳密に平行に構成 ===")
        model, X, (A2, B2, A1), info = build_thm6_D_exact(M=a.M, n_data=a.n_data)
        chk = check_thm6_exact(A2, B2, A1, X.numpy(), info["coeffs"])
        for key, val in chk.items():
            print(f"    {key}: {val}")
        print(f"    ユニット別活性割合 {info['active_frac']}、"
              f"境界までの余裕 {info['margin']} (>0 なら錐の内部)")
        lam_ref = (lambda_dln([a.M, 3, 5], 1)[0] + lambda_dln([a.M, 1, 5], 1)[0])
        print(f"    参照 Thm 6 lambda = {lambda_dln([a.M,3,5],1)[0]} + "
              f"{lambda_dln([a.M,1,5],1)[0]} = {lam_ref}"
              f"  (M={a.M}, 従来 {8 if a.M==2 else 5})")
        if chk["ok"]:
            L = solve(model, X, "厳密な theta*", max_depth=a.max_depth)
            print(f"    => {'**一致**' if L.rlct == lam_ref else '不一致'} "
                  f"({L.rlct} 対 {lam_ref})")
        else:
            print("    構成が厳密でないので解きません")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
