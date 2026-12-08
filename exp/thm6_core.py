r"""thm6_core.py — 不一致点の core イデアルを取り出して尋問する

M=2 の不一致の原因を二択に絞る。

  (i) core が解ききれず上界が返っている
 (ii) Aoyagi の λ は大域 (ファイバー上の最小値) で、こちらは局所

core は 6 変数しかないので、健全な上下界 (`lc_filter.lc_bounds`) と
証明付きの値 (`certify.rlct_certified`) の両方が現実的に回る。

  * lc_bounds の hi < 返ってきた lam_core  -> (i) 確定 (過大評価)
  * rlct_certified が proved で lam_core と一致                -> (ii) 寄り
"""
from __future__ import annotations

import json
import sys
import time
from typing import Dict

import numpy as np
import sympy as sp
REPO = "/home/claude/repo/rs"
from exp import thm6_check as T


def _worker(payload, q):
    sys.path.insert(0, REPO)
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
                   m_core=int(L.m_core),
                   n_free=len(L.free_vars), n_gauge=len(L.gauge_fixed),
                   n_regular=len(L.regular_vars),
                   core_vars=[str(v) for v in L.core_vars],
                   core_gens=[sp.srepr(g) for g in L.core_gens],
                   notes=list(L.notes)))
    except Exception as e:                                   # noqa: BLE001
        import traceback
        q.put(dict(status="error", note=f"{type(e).__name__}: {e}",
                   tb=traceback.format_exc()[-1500:]))


def dump_core(case, seed, N, H, M, n_data, timeout=900) -> Dict:
    import multiprocessing as mp

    import torch
    side = int(np.ceil(np.sqrt(N)))
    g = torch.Generator().manual_seed(1000 + seed)
    X = torch.randn(n_data, 1, side, side, generator=g)
    model, groups, dead = T.build_case(case, N, H, M, seed)
    lam_t, th_t = T.thm6(groups, N)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    payload = dict(N=N, H=H, M=M, side=side, X=X.numpy(),
                   state={k: v.detach().cpu().numpy()
                          for k, v in model.state_dict().items()})
    p = ctx.Process(target=_worker, args=(payload, q))
    p.start()
    try:
        res = q.get(timeout=timeout)
    except Exception:                                        # noqa: BLE001
        res = {"status": "timeout"}
    if p.is_alive():
        p.terminate()
    p.join(10)
    res["thm6"] = str(lam_t)
    res["groups"] = [x[0] for x in groups]
    return res


def interrogate(core_gens_srepr, core_vars_names, lam_core) -> Dict:
    """6 変数の core を、健全な上下界と証明付きの値で尋問する。"""
    sys.path.insert(0, REPO)
    from exp._harness_paths import lc_filter
    from exp._harness_paths import rlct_certified

    V = [sp.Symbol(n) for n in core_vars_names]
    sub = {s.name: s for s in V}
    gens = []
    for g in core_gens_srepr:
        gens.append(sp.sympify(g, locals={"Symbol": sp.Symbol,
                                          "Integer": sp.Integer,
                                          "Rational": sp.Rational,
                                          "Float": sp.Float,
                                          "Add": sp.Add, "Mul": sp.Mul,
                                          "Pow": sp.Pow}))
    out: Dict = {"n_gens": len(gens), "n_vars": len(V),
                 "lam_core_reported": str(lam_core)}

    t0 = time.time()
    try:
        b = lc_filter.lc_bounds(gens, V)
        out["lc_lo"] = str(b.lo)
        out["lc_hi"] = str(b.hi)
        out["lc_exact"] = str(b.exact)
        out["lc_c"] = str(b.c)
        out["lc_sources"] = dict(b.sources)
        if b.hi is not None and sp.Rational(lam_core) > sp.Rational(b.hi):
            out["verdict_bounds"] = "REFUTED: lam_core > 健全な上界"
        elif b.hi is not None:
            out["verdict_bounds"] = "上界内"
        else:
            out["verdict_bounds"] = "上界なし"
    except Exception as e:                                   # noqa: BLE001
        out["lc_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    out["t_lc"] = round(time.time() - t0, 1)

    K = sp.expand(sum(g ** 2 for g in gens))
    t0 = time.time()
    try:
        lam_c, st, route = rlct_certified(K, tuple(V), generators=gens,
                                          max_depth=20, timeout_ms=60000)
        out["cert_lam"] = str(lam_c)
        out["cert_status"] = st
        out["cert_route"] = str(route)[:200]
    except Exception as e:                                   # noqa: BLE001
        out["cert_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    out["t_cert"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="D")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--n-data", type=int, default=16)
    ap.add_argument("--out", default="thm6_core.json")
    a = ap.parse_args()

    print(f"=== core の尋問  case {a.case} seed {a.seed} "
          f"(N={a.N}, H={a.H}, M={a.M}) ===")
    r = dump_core(a.case, a.seed, a.N, a.H, a.M, a.n_data)
    if r.get("status") != "ok":
        print(f"  局所計算に失敗: {r}")
        json.dump(r, open(a.out, "w"), default=str)
        return 1
    print(f"  Thm 6 の予測   : {r['thm6']}   (分割 {r['groups']})")
    print(f"  我々の値       : {r['lam']}  (m={r['m']})"
          f"  = λ_reg {r['lam_reg']} + λ_core {r['lam_core']}")
    print(f"  変数の内訳     : free {r['n_free']}, gauge {r['n_gauge']}, "
          f"regular {r['n_regular']}, core {len(r['core_vars'])}")
    print(f"  core 変数      : {r['core_vars']}")
    print(f"  core 生成元    : {len(r['core_gens'])} 本")
    for nt in r["notes"]:
        print(f"    note: {nt[:170]}")

    print("\n--- 健全な上下界と証明付きの値 ---")
    info = interrogate(r["core_gens"], r["core_vars"], r["lam_core"])
    for k, v in info.items():
        print(f"  {k:<18}: {v}")

    gap = sp.Rational(r["lam"]) - sp.Rational(r["thm6"])
    print(f"\n  我々 − Thm 6 = {gap}")
    if info.get("verdict_bounds", "").startswith("REFUTED"):
        print("  => (i) core の過大評価が確定。健全な上界が λ_core を否定した。")
    elif info.get("cert_status") == "proved":
        if sp.Rational(info["cert_lam"]) == sp.Rational(r["lam_core"]):
            print("  => λ_core は証明付き。差は局所 vs 大域 ((ii)) の可能性が高い。")
        else:
            print(f"  => 証明付きの λ_core = {info['cert_lam']} が報告値 "
                  f"{r['lam_core']} と違う。(i) 側。")
    else:
        print("  => 判定不能 (certify が unknown)。どちらとも言えない。")

    json.dump({**r, "interrogation": info}, open(a.out, "w"), default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
