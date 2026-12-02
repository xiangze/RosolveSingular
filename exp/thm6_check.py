r"""
thm6_check.py — Aoyagi Thm 6 (3 層 ReLU) と我々の厳密計算の照合

出典: M. Aoyagi, "Singular learning coefficients and efficiency in learning
theory", arXiv:2501.12747v2, Theorem 6.

------------------------------------------------------------------
Theorem 6
------------------------------------------------------------------
モデル  h_+(x, A, B) = A^(1) ( A^(2) x + B^(2) )_+
  入力 H^(3)、隠れ H^(2)、出力 H^(1)、**出力側にバイアスは無い**

隠れ層を k^(2) 個のグループに分け、H^(2)_1 + ... + H^(2)_{k(2)} = H'^(2)
(H^(2) - H'^(2) が取り除かれたニューロンの数)。グループ i ごとに
H'^(1)_i と階数 r_i を与えると

  lambda = sum_i lambda( H'^(1)_i, H^(2)_i, H^(3)+1, r_i )
  theta  = sum_i ( theta( H'^(1)_i, H^(2)_i, H^(3)+1, r_i ) - 1 ) + 1

ここで lambda(.), theta(.) は**深層線形網の閉形式** (同論文 Thm 1 / 我々の
`dln.lambda_dln`) である。H^(3)+1 の +1 は隠れ層のバイアス B^(2) の分。

**この定理は分割 (k^(2), H^(2)_i, H'^(1)_i, r_i) を人手で与える。**
与えられた theta* からどう決まるかは原論文に書かれていない。そこが
我々の検証対象である: 「我々のパイプラインは分割を自動で再現するか」。

------------------------------------------------------------------
検証の設計
------------------------------------------------------------------
学習済みの点で分割を推定して突き合わせると、食い違ったときに
「分割の推定が悪いのか、λ の計算が悪いのか」が切り分けられない。
そこで**分割を作り込んだ theta\* を構成**し、両者を比べる。

  A  4 方向すべて相異なる (一般の点)      -> k=4、各 H^(2)_i=1
  B  1 組が平行 + 2 個                     -> k=3、(2,1,1)
  C  2 組が平行                            -> k=2、(2,2)
  D  3 個が平行 + 1 個                     -> k=2、(3,1)
  E  1 個死 + 3 個                         -> k=3、除去 1
  F  1 個死 + 1 組平行 + 1 個              -> k=2、除去 1

ReLU は正スケーリング  (a_h, b_h) -> (c a_h, c b_h),  A^(1)_h -> A^(1)_h / c
で不変なので、「平行」は c>0 倍を意味する。

構成した theta\* が本当に意図どおりか (平行性・死んでいること・
ReLU 境界がデータを切っていること) を毎回**数値で検査してから**比べる。

M = 1 のとき lambda(1, g, N+1, 1) = (N+1)/2 がグループの大きさ g に
依らないので、予測は **lambda = k * (N+1)/2** という単純な形になる。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

REPO = os.environ.get("RS_REPO", "/home/claude/repo/rs")
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def disable_broken_pulp() -> None:
    try:
        import pulp
        pulp.LpVariable("probe", lowBound=0)
        return
    except Exception:                                       # noqa: BLE001
        pass
    try:
        import resolve_singularity as rs
        rs._HAS_PULP = False
    except Exception:                                       # noqa: BLE001
        pass


# ----------------------------------------------------------------------
# Theorem 6
# ----------------------------------------------------------------------
def thm6(groups: List[Tuple[int, int, int]], N: int):
    """`groups` = [(H2_i, H1'_i, r_i), ...]、N = 入力次元 H^(3)。

    Returns (lambda, theta)。除去されたニューロンはグループに入れない。
    """
    from exp._harness_paths import lambda_dln

    lam = sp.Integer(0)
    th = 1
    for (h2, h1, r) in groups:
        li, ti = lambda_dln((h1, h2, N + 1), r)
        lam += sp.Rational(li)
        th += int(ti) - 1
    return lam, th


# ----------------------------------------------------------------------
# theta* の構成
# ----------------------------------------------------------------------
def make_model(N: int, H: int, M: int):
    """h_+(x) = A1 (A2 x + B2)_+ 。**出力バイアス無し**で Aoyagi の形に合わせる。"""
    import torch.nn as nn
    return nn.Sequential(nn.Flatten(),
                         nn.Linear(N, H, bias=True),
                         nn.ReLU(),
                         nn.Linear(H, M, bias=False))


def build_case(case: str, N: int, H: int, M: int, seed: int):
    """意図した分割を持つ theta* と、その分割 (groups, n_removed) を返す。"""
    import torch

    g = torch.Generator().manual_seed(seed)
    model = make_model(N, H, M)
    lin1, lin2 = model[1], model[3]
    with torch.no_grad():
        A2 = torch.randn(H, N, generator=g)
        B2 = torch.randn(H, generator=g) * 0.3        # 境界がデータを切るように小さめ
        A1 = torch.randn(M, H, generator=g)

        dead: List[int] = []
        if case == "A":                                # 4 方向とも相異なる
            groups = [(1, M, 1)] * H
        elif case == "B":                              # 0,1 が平行
            A2[1] = 2.0 * A2[0]; B2[1] = 2.0 * B2[0]
            groups = [(2, M, 1)] + [(1, M, 1)] * (H - 2)
        elif case == "C":                              # 0,1 と 2,3 が平行
            A2[1] = 2.0 * A2[0]; B2[1] = 2.0 * B2[0]
            A2[3] = 0.5 * A2[2]; B2[3] = 0.5 * B2[2]
            groups = [(2, M, 1), (2, M, 1)]
        elif case == "D":                              # 0,1,2 が平行
            A2[1] = 2.0 * A2[0]; B2[1] = 2.0 * B2[0]
            A2[2] = 3.0 * A2[0]; B2[2] = 3.0 * B2[0]
            groups = [(3, M, 1), (1, M, 1)]
        elif case == "E":                              # 3 が死
            A2[H - 1] = torch.randn(N, generator=g) * 0.01
            B2[H - 1] = -8.0
            dead = [H - 1]
            groups = [(1, M, 1)] * (H - 1)
        elif case == "G":                              # グループ 0 が出力 0 にしか繋がらない
            if M < 2:
                raise ValueError("case G は M >= 2 が必要")
            A1[1:, 0] = 0.0                            # ユニット 0 -> 出力 1.. を切る
            groups = [(1, 1, 1)] + [(1, M, 1)] * (H - 1)
        elif case == "H":                              # 平行な組 + その組の出力が 1 本
            if M < 2:
                raise ValueError("case H は M >= 2 が必要")
            A2[1] = 2.0 * A2[0]; B2[1] = 2.0 * B2[0]
            A1[1:, 0] = 0.0; A1[1:, 1] = 0.0
            groups = [(2, 1, 1)] + [(1, M, 1)] * (H - 2)
        elif case == "F":                              # 3 が死 + 0,1 が平行
            A2[1] = 2.0 * A2[0]; B2[1] = 2.0 * B2[0]
            A2[H - 1] = torch.randn(N, generator=g) * 0.01
            B2[H - 1] = -8.0
            dead = [H - 1]
            groups = [(2, M, 1)] + [(1, M, 1)] * (H - 3)
        else:
            raise ValueError(case)

        lin1.weight.copy_(A2); lin1.bias.copy_(B2); lin2.weight.copy_(A1)
    return model, groups, dead


def verify_structure(model, X, groups, dead, *, tol=1e-6) -> Dict:
    """構成した theta* が意図どおりかを数値で検査する。

    - 死んだユニット: 全データで前活性化 < 0
    - 平行なユニット: (a_h, b_h) が正の定数倍
    - 生きているユニット: 境界がデータを切っている (活性・不活性が両方ある)
    """
    import torch

    lin1 = model[1]
    with torch.no_grad():
        z = lin1(X.reshape(X.shape[0], -1))            # (n, H)
        W = torch.cat([lin1.weight, lin1.bias[:, None]], dim=1)  # (H, N+1)
    H = W.shape[0]
    act = (z > 0)
    frac = act.float().mean(dim=0)

    # 平行の同値類
    cls: List[List[int]] = []
    for h in range(H):
        if h in dead:
            continue
        placed = False
        for c in cls:
            u, v = W[c[0]], W[h]
            nu, nv = u.norm(), v.norm()
            if nu > tol and nv > tol:
                cos = float((u @ v) / (nu * nv))
                if cos > 1 - 1e-6:                     # 正の定数倍
                    c.append(h); placed = True; break
        if not placed:
            cls.append([h])

    sizes = sorted(len(c) for c in cls)
    want = sorted(g[0] for g in groups)
    alive = [h for h in range(H) if h not in dead]
    return {
        "classes": cls, "sizes": sizes, "sizes_expected": want,
        "partition_ok": sizes == want,
        "dead_ok": all(bool((z[:, h] < 0).all()) for h in dead),
        "active_frac": [round(float(frac[h]), 3) for h in range(H)],
        "boundary_cuts": all(0.02 < float(frac[h]) < 0.98 for h in alive),
    }


# ----------------------------------------------------------------------
# 我々の厳密 λ
# ----------------------------------------------------------------------
def _worker(payload, q):
    sys.path.insert(0, payload["repo"])
    t0 = time.time()
    try:
        import torch
        disable_broken_pulp()
        from exp._harness_paths import torch_local_rlct

        N, H, M = payload["N"], payload["H"], payload["M"]
        model = make_model(N, H, M)
        model.load_state_dict({k: torch.tensor(v)
                               for k, v in payload["state"].items()})
        X = torch.tensor(payload["X"])
        rep = torch_local_rlct(
            model, X.reshape(X.shape[0], -1), loss="regression",
            params=[n for n, _ in model.named_parameters()],
            input_shape=(1, payload["side"], payload["side"]),
            max_vars=payload["max_vars"], boundary=payload["boundary"],
            max_depth=12)
        L = rep.local
        q.put(dict(status="ok", lam=str(L.rlct), lam_f=float(L.rlct),
                   m=int(L.multiplicity), free=len(L.free_vars),
                   gauge=len(L.gauge_fixed), regular=len(L.regular_vars),
                   core=len(L.core_vars), n_vars=int(L.n_vars_initial),
                   t=round(time.time() - t0, 1)))
    except Exception as e:                                  # noqa: BLE001
        q.put(dict(status="error", note=f"{type(e).__name__}: {str(e)[:200]}",
                   t=round(time.time() - t0, 1)))


def ours(model, X, N, H, M, side, *, boundary="active", max_vars=64,
         timeout=900) -> Dict:
    """**spawn** で別プロセス。fork だと torch 読み込み後に deadlock する。"""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    payload = dict(repo=REPO, N=N, H=H, M=M, side=side, boundary=boundary,
                   max_vars=max_vars, X=X.numpy(),
                   state={k: v.detach().cpu().numpy()
                          for k, v in model.state_dict().items()})
    p = ctx.Process(target=_worker, args=(payload, q))
    p.start()
    try:
        res = q.get(timeout=timeout)
    except Exception:                                       # noqa: BLE001
        res = {"status": "timeout", "t": timeout}
    if p.is_alive():
        p.terminate()
    p.join(10)
    return res


# ----------------------------------------------------------------------
def main() -> int:
    import argparse
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=4, help="入力次元 H^(3)")
    ap.add_argument("--H", type=int, default=4, help="隠れユニット数 H^(2)")
    ap.add_argument("--M", type=int, default=1, help="出力次元 H^(1)")
    ap.add_argument("--n-data", type=int, default=40)
    ap.add_argument("--cases", default="A,B,C,D,E,F")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boundary", default="active")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default="thm6_check.json")
    a = ap.parse_args()

    disable_broken_pulp()
    N, H, M = a.N, a.H, a.M
    side = int(np.ceil(np.sqrt(N)))
    assert side * side == N, "N は平方数にしてください (入力を side x side で渡すため)"

    print(f"=== Aoyagi Thm 6 照合  (H^(3)={N}, H^(2)={H}, H^(1)={M}, "
          f"生成元 {a.n_data * M}) ===")
    print(f"  Thm 6 の部品: lambda(H1', g, {N + 1}, 1) は g によらず "
          f"{thm6([(1, M, 1)], N)[0]}  -> 予測 lambda = k x "
          f"{thm6([(1, M, 1)], N)[0]}\n")
    print("  case 分割                     | Thm 6 λ  θ | 我々 λ     m | 構造検査 | 一致")
    print("  " + "-" * 86)

    recs: List[Dict] = []
    for case in a.cases.split(","):
        for seed in [int(x) for x in a.seeds.split(",")]:
            g = torch.Generator().manual_seed(1000 + seed)
            X = torch.randn(a.n_data, 1, side, side, generator=g)
            model, groups, dead = build_case(case, N, H, M, seed)
            chk = verify_structure(model, X, groups, dead)
            lam_t, th_t = thm6(groups, N)
            res = ours(model, X, N, H, M, side, boundary=a.boundary,
                       timeout=a.timeout)
            agree = (res.get("status") == "ok"
                     and sp.simplify(sp.Rational(res["lam"]) - lam_t) == 0)
            desc = ("+".join(str(x[0]) for x in groups)
                    + (f" (死{len(dead)})" if dead else ""))
            ok_s = ("o" if chk["partition_ok"] and chk["dead_ok"]
                    and chk["boundary_cuts"] else "X")
            print(f"  {case} s{seed} {desc:<22} | {str(lam_t):>7} {th_t:>2} |"
                  f" {str(res.get('lam', res.get('status'))):>8}"
                  f" {str(res.get('m','-')):>4} |    {ok_s}     |"
                  f" {'**一致**' if agree else 'X'}"
                  f"  [{res.get('t')}s]", flush=True)
            recs.append(dict(case=case, seed=seed, groups=groups, dead=dead,
                             thm6_lam=str(lam_t), thm6_theta=th_t,
                             check=chk, **res, agree=bool(agree)))
            json.dump(recs, open(a.out, "w"), default=str)

    ok = [r for r in recs if r.get("status") == "ok"]
    ag = [r for r in ok if r["agree"]]
    bad_struct = [r for r in recs if not (r["check"]["partition_ok"]
                                          and r["check"]["dead_ok"]
                                          and r["check"]["boundary_cuts"])]
    print(f"\n=== まとめ ===")
    print(f"  解けた              : {len(ok)}/{len(recs)}")
    print(f"  Thm 6 と一致        : {len(ag)}/{len(ok)}")
    print(f"  構造検査に失敗      : {len(bad_struct)} "
          f"(失敗した点の比較は無効)")
    if ok:
        print(f"  コアが空でない      : {sum(1 for r in ok if r['core'] > 0)}/{len(ok)}")
        print(f"  位数 m が Thm 6 の θ と一致: "
              f"{sum(1 for r in ok if r['m'] == r['thm6_theta'])}/{len(ok)}")
    for r in ok:
        if not r["agree"]:
            print(f"    不一致 {r['case']} s{r['seed']}: "
                  f"Thm6 {r['thm6_lam']} 対 我々 {r['lam']} "
                  f"(free={r['free']} gauge={r['gauge']} reg={r['regular']} "
                  f"core={r['core']})")
    print(f"\n書き出し: {os.path.abspath(a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
