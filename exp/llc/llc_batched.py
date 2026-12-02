r"""llc_batched.py — 分解能則 λ̂ ≈ λ⁻_δ (δ ~ √(γ/nβ)) をバッチ SGLD で測る

なぜバッチか
------------
d = 18、データ 24 点の DLN では 1 歩が小さすぎて GPU は 1 歩を速くしない
(カーネル起動が支配する)。効くのは**チェーンと設定を先頭次元に並べること**。
(t, nβ) の全組合せ × 全チェーンを 1 本のテンソル演算で回すと、
512 本並列が一度に進むので GPU で 100 倍以上になる。

SGLD の更新式は devinterp (Lau et al. の参照実装) と同一:

    Δw = −(ε/2)[ nβ ∇L_n(w) + γ (w − w₀) ] + N(0, ε)

`llc_sgld.py` で devinterp の optimizer と自前実装が同一の λ̂ を返すことを
確認済み (`<ab>`, nβ=1e4 で両方 0.0102 ± 0.0157)。ここは自前実装を
バッチ化して使う。

安定条件
--------
    ε ≲ 2 / (nβ f_max + γ),   f_max = 2 σ_max(J)²
これを破ると NaN になる (実測済み)。`--stab` がこの比率。

λ̂ = nβ ( E[L_n] − L_n(w*) )、自己教師なので L_n(w*) = 0。
"""
from __future__ import annotations
import argparse
import itertools
import json
import time
import numpy as np
import torch


# ----------------------------------------------------------------------
def exact_rank1_dln(H, seed=3, lo=-1, hi=2):
    """各因子を整数ベクトルの外積にして厳密に階数 1 に。小さい整数で曲率を抑える。"""
    rng = np.random.default_rng(seed)
    while True:
        Ws, ok = [], True
        for i in range(len(H) - 1):
            p = rng.integers(lo, hi, size=H[i]).astype(float)
            q = rng.integers(lo, hi, size=H[i + 1]).astype(float)
            if not np.any(p) or not np.any(q):
                ok = False; break
            Ws.append(np.outer(p, q))
        if not ok:
            continue
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        if np.linalg.matrix_rank(P, tol=1e-12) == 1:
            return Ws


def product(Ws):
    P = Ws[0]
    for W in Ws[1:]:
        P = P @ W
    return P


def tight_frame_data(N, n_data):
    """X^T X = c I を厳密に満たす整数データ。

    {−1,1}^N の全符号ベクトル (2^N 本) は互いに直交し、これを繰り返すと
    X^T X = (本数) I。非ゼロブロックの条件数が詰まり、c_t が綺麗に出る。
    実測: H=(3,3,3), n_data=24 で固有値 {864, 432, 432, 432, 432}、条件数 2.000。
    """
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))
    reps = int(np.ceil(n_data / len(signs)))
    X = np.vstack([signs] * reps)[:n_data]
    if n_data % len(signs) != 0:
        print(f"  [注意] n_data={n_data} は 2^{N}={len(signs)} の倍数でないので "
              f"X^T X は厳密に等方でない")
    return X


def rank1_pm1_teacher(H, seed=0):
    """各因子を ±1 ベクトルの外積にして厳密に階数 1、かつ等ノルムに。"""
    rng = np.random.default_rng(seed)
    while True:
        Ws = [np.outer(rng.choice([-1.0, 1.0], size=H[i]),
                       rng.choice([-1.0, 1.0], size=H[i + 1]))
              for i in range(len(H) - 1)]
        P = Ws[0]
        for W in Ws[1:]:
            P = P @ W
        if np.linalg.matrix_rank(P, tol=1e-12) == 1:
            return Ws


def param_jac(Ws, X, eps=1e-7):
    shapes = [W.shape for W in Ws]
    f0 = np.concatenate([W.ravel() for W in Ws])

    def fwd(v):
        out, o = [], 0
        for s in shapes:
            n = s[0] * s[1]
            out.append(v[o:o + n].reshape(s)); o += n
        return (product(out) @ X.T).ravel()

    J = np.empty((fwd(f0).size, f0.size))
    for j in range(f0.size):
        a, b = f0.copy(), f0.copy()
        a[j] += eps; b[j] -= eps
        J[:, j] = (fwd(a) - fwd(b)) / (2 * eps)
    return J


# ----------------------------------------------------------------------
def run(args):
    dev = torch.device(args.device)
    H = tuple(int(x) for x in args.H.split("-"))
    Ws0 = (rank1_pm1_teacher(H) if args.tight_frame
           else exact_rank1_dln(H))
    shapes = [W.shape for W in Ws0]
    flat0 = np.concatenate([W.ravel() for W in Ws0])
    d = flat0.size

    rng = np.random.default_rng(0)
    Xn = (tight_frame_data(H[-1], args.n_data) if args.tight_frame
          else rng.integers(-2, 3, size=(args.n_data, H[-1])).astype(float))
    X = torch.tensor(Xn, dtype=torch.float64, device=dev)

    def unflat_np(v):
        out, o = [], 0
        for s in shapes:
            n = s[0] * s[1]
            out.append(v[o:o + n].reshape(s)); o += n
        return out

    print("=== 分解能則をバッチ SGLD で測る ===")
    print(f"  H={H}, d={d}, データ {args.n_data} 点, γ={args.gamma}, "
          f"device={dev}, 摂動 {args.perturb}, "
          f"データ {'tight frame' if args.tight_frame else 'ランダム整数'}")

    # --- 摂動方向 u ----------------------------------------------------
    # 層の上では K は u ∈ ker J(θ₀) 方向に 4 次で消えるので、そこでの
    # ヘッセ固有値は f_t = c_t t² になる。kernel に射影すると大きい 5 本を
    # 動かさずに t 方向だけを立てられるので、交差が綺麗に見える。
    J0 = param_jac(unflat_np(flat0), Xn)
    U0, s0, Vt0 = np.linalg.svd(J0, full_matrices=True)
    nz0 = int((s0 > 1e-9 * s0[0]).sum())
    u = rng.standard_normal(d)
    if args.perturb == "kernel":
        ker = Vt0[nz0:]                                 # ker J(θ₀) の正規直交基底
        u = ker.T @ (ker @ u)
    u /= np.linalg.norm(u)

    # 正規化定数: t=0 での f_max。全 combo で共通にするので nβ の意味が
    # combo 間でぶれない。
    cnorm = float(2.0 * s0[0] ** 2) if args.normalize else 1.0

    # --- c_t の自動測定 (f_t = c_t t², 正規化後) ------------------------
    def f_t_at(t):
        sv = np.linalg.svd(param_jac(unflat_np(flat0 + t * u),
                                     Xn), compute_uv=False)
        fs = np.sort(2.0 * sv ** 2 / cnorm)[::-1]
        return float(fs[nz0]) if nz0 < len(fs) else 0.0

    ct = None
    if args.target_crossover or args.measure_ct:
        probes = [1e-4, 1e-3, 1e-2]
        vals = [f_t_at(t0) / t0 ** 2 for t0 in probes]
        ct = float(np.median(vals))
        spread = max(vals) / min(vals) if min(vals) > 0 else np.inf
        print(f"  c_t の自動測定: " +
              ", ".join(f"t={t0:.0e} -> {v:.4e}" for t0, v in zip(probes, vals)))
        print(f"    c_t = {ct:.4e} (正規化後)、probe 間のばらつき "
              f"{spread:.4f} 倍 {'(2 次が厳密に成立)' if spread < 1.01 else '**要確認**'}")

    # --- (t, nβ) の組合せ ----------------------------------------------
    if args.target_crossover:
        nb_star = args.target_crossover
        t_star = float(np.sqrt(args.gamma / (nb_star * ct)))
        need = 1.0 / (4.0 * args.stab * ct * t_star ** 2)
        print(f"  交差を nβ = {nb_star:.3e} に置く -> "
              f"t = √(γ/(nβ c_t)) = {t_star:.4e}")
        print(f"    必要歩数の目安 T ≈ 1/(4·stab·c_t·t²) = {need:.2e} "
              f"(指定 {args.steps:.0e}{'、**不足**' if args.steps < need else ''})")
        print(f"    注: T は γ と nβ に依らず t だけで決まる。"
              f"歩数は直列なので GPU では短縮できない。")
        ts = [t_star]
        nbs = [nb_star * f for f in args.decades]
    else:
        ts = args.ts
        nbs = args.nbetas
    combos = [(t, nb) for t in ts for nb in nbs]
    C = len(combos) * args.chains
    print(f"  設定 {len(combos)} 通り × チェーン {args.chains} = {C} 本を並列、"
          f"{args.steps} 歩 (burnin {args.burnin})")
    print(f"  t=0 での非ゼロ固有値 {nz0} 本 -> λ_reg = {nz0 / 2}、"
          f"t>0 では {min(d, nz0 + len(s0) - nz0)} 本まで立つ")

    # 各 combo の theta* と安定な step size
    W0s, lrs, fmaxes = [], [], []
    for (t, nb) in combos:
        Wt = unflat_np(flat0 + t * u)
        J = param_jac(Wt, Xn)
        sv = np.linalg.svd(J, compute_uv=False)
        fmax = float(2.0 * sv[0] ** 2) / cnorm
        lr = args.stab * 2.0 / (nb * fmax + args.gamma)
        W0s.append(Wt); lrs.append(lr); fmaxes.append(fmax)

    # バッチ化したパラメータ: 層ごとに (C, out, in)
    params = []
    for li, s in enumerate(shapes):
        stack = np.stack([W0s[i // args.chains][li]
                          for i in range(C)], axis=0)
        params.append(torch.tensor(stack, dtype=torch.float64, device=dev,
                                   requires_grad=True))
    w0 = [p.detach().clone() for p in params]
    nb_vec = torch.tensor([combos[i // args.chains][1] for i in range(C)],
                          dtype=torch.float64, device=dev).view(C, 1, 1)
    lr_vec = torch.tensor([lrs[i // args.chains] for i in range(C)],
                          dtype=torch.float64, device=dev).view(C, 1, 1)

    def forward(ps):
        """out[c, n, i] = (W_0 W_1 ... )[c] @ x_n。層は Ws[0] が出力側。"""
        P = ps[0]
        for W in ps[1:]:
            P = torch.bmm(P, W)
        return torch.einsum("cij,nj->cni", P, X)

    with torch.no_grad():
        Y = forward(w0).clone()                      # 自己教師

    def loss_per_chain(ps):
        r = forward(ps) - Y
        return 0.5 * (r ** 2).sum(dim=2).mean(dim=1) / cnorm   # (C,)

    torch.manual_seed(args.seed)
    acc = torch.zeros(C, dtype=torch.float64, device=dev)
    acc1 = torch.zeros(C, dtype=torch.float64, device=dev)
    acc2 = torch.zeros(C, dtype=torch.float64, device=dev)
    n1 = n2 = 0
    half = args.burnin + args.steps // 2
    n_acc = 0
    t0 = time.time()
    for step in range(args.burnin + args.steps):
        L = loss_per_chain(params)
        grads = torch.autograd.grad(L.sum(), params)
        with torch.no_grad():
            for p, g, w in zip(params, grads, w0):
                drift = nb_vec * g + args.gamma * (p - w)
                p.add_(-0.5 * lr_vec * drift
                       + torch.sqrt(lr_vec) * torch.randn_like(p))
        if step >= args.burnin:
            acc += L.detach(); n_acc += 1
            if step < half:
                acc1 += L.detach(); n1 += 1
            else:
                acc2 += L.detach(); n2 += 1
        if args.progress and step % max(1, (args.burnin + args.steps) // 10) == 0:
            print(f"    step {step:>9} / {args.burnin + args.steps}  "
                  f"({time.time()-t0:6.1f}s)  finite="
                  f"{int(torch.isfinite(L).sum())}/{C}")
    elapsed = time.time() - t0

    mean_L = (acc / max(1, n_acc)).cpu().numpy()
    lam = np.array([combos[i // args.chains][1] for i in range(C)]) * mean_L
    lam = lam.reshape(len(combos), args.chains)

    if args.normalize:
        print(f"  損失を f_max(t=0) = {cnorm:.2f} で正規化 "
              f"(物理的な nβ は表の {cnorm:.0f} 倍)")
    print(f"\n  経過 {elapsed:.1f} 秒 "
          f"({elapsed / (args.burnin + args.steps) * 1e3:.3f} ms/歩、"
          f"全 {C} 本ぶん)")
    print()
    h1 = (acc1 / max(1, n1)).cpu().numpy()
    h2 = (acc2 / max(1, n2)).cpu().numpy()
    nbarr = np.array([combos[i // args.chains][1] for i in range(C)])
    d1 = (nbarr * h1).reshape(len(combos), args.chains).mean(axis=1)
    d2 = (nbarr * h2).reshape(len(combos), args.chains).mean(axis=1)
    print("  t        | nβ       | f_max    | ε          | "
          "λ̂ (チェーン平均 ± sd) | 前半→後半 (収束診断)")
    print("  " + "-" * 104)
    rows = []
    for k, (t, nb) in enumerate(combos):
        v = lam[k]
        ok = np.isfinite(v)
        s = (f"{v[ok].mean():8.4f} ± {v[ok].std(ddof=1) if ok.sum() > 1 else 0:6.4f}"
             if ok.any() else "   発散 (ε が大きすぎる)")
        print(f"  {t:<8.0e} | {nb:<8.0e} | {fmaxes[k]:8.2f} | "
              f"{lrs[k]:10.3e} | {s} | "
              f"{d1[k]:7.3f} -> {d2[k]:7.3f}")
        rows.append(dict(t=t, nbeta=nb, fmax=fmaxes[k], lr=lrs[k],
                         lam_hat=float(v[ok].mean()) if ok.any() else None,
                         sd=float(v[ok].std(ddof=1)) if ok.sum() > 1 else None,
                         finite=int(ok.sum()), chains=args.chains,
                         half1=float(d1[k]), half2=float(d2[k])))

    if ct:
        print(f"\n  予想される λ̂ (★、2 次近似): "
              f"nβ f_t << γ なら λ_reg = {nz0/2}、>> γ なら "
              f"{min(d, nz0 + (d - nz0))/2 if False else 'rank J(θ_t)/2'}")
        for k, (t, nb) in enumerate(combos):
            print(f"    t={t:.3e}, nβ={nb:.3e}: nβ·f_t/γ = "
                  f"{nb * ct * t * t / args.gamma:.4e}")
    print("\n  予想: 交差 (層の値から正則値へ) が nβ·t² ~ γ で起きる。")
    print("  参考: 厳密な点 rank J = 5 -> λ_reg = 5/2、参照 λ_DLN = 4、"
          "一般の点 λ = 9/2")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(dict(H=list(H), d=d, n_data=args.n_data,
                           gamma=args.gamma, steps=args.steps,
                           burnin=args.burnin, stab=args.stab,
                           elapsed_sec=elapsed, rows=rows), fh,
                      ensure_ascii=False, indent=2)
        print(f"\n  -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", default="3-3-3")
    ap.add_argument("--n-data", type=int, default=24)
    ap.add_argument("--ts", type=float, nargs="+",
                    default=[0.0, 1e-3, 1e-2, 1e-1])
    ap.add_argument("--nbetas", type=float, nargs="+",
                    default=[1e1, 1e2, 1e3, 1e4])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--stab", type=float, default=0.05,
                    help="ε = stab * 2/(nβ f_max + γ)。1 以上で発散する")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--burnin", type=int, default=20000)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--normalize", action="store_true",
                    help="損失を f_max(t=0) で割る。nβ のラベルが付け替わる"
                         "だけだが、必要歩数が nβ/(2 stab γ) に落ちて"
                         "混合が現実的になる")
    ap.add_argument("--tight-frame", action="store_true",
                    help="X^T X = c I を厳密に満たす整数データと ±1 外積の"
                         "教師を使う。非ゼロブロックの条件数が詰まる")
    ap.add_argument("--perturb", choices=["kernel", "generic"],
                    default="kernel",
                    help="摂動方向。kernel は ker J(θ₀) に射影するので"
                         "大きい方向を動かさず t 方向だけを立てる")
    ap.add_argument("--target-crossover", type=float, default=0.0,
                    help="交差をこの nβ (正規化後) に置くよう t を逆算する。"
                         "c_t は自動測定。nβ は --decades 倍で振る")
    ap.add_argument("--decades", type=float, nargs="+",
                    default=[1e-2, 1e-1, 1.0, 1e1, 1e2],
                    help="--target-crossover のとき nβ* に掛ける倍率")
    ap.add_argument("--measure-ct", action="store_true",
                    help="c_t を測って表示するだけ (t の逆算はしない)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.target_crossover and not a.normalize:
        print("  [注意] --target-crossover は正規化を前提に"
              "するので --normalize を有効にしました")
        a.normalize = True
    if a.device == "cpu":
        torch.set_num_threads(2)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
