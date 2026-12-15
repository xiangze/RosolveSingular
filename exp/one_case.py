"""DLN のファイバーの 1 つの層だけ解いて lambda_local を出す。

    python one_case.py H r 層の番号 n_data [timeout]
    python one_case.py                       # 使い方と層の一覧

例:
    python one_case.py 3-3-3 1 -1 3 600     # theta* と同じ層 (全ゼロ層)
    python one_case.py 3-3-3 1  0 3 600     # 速い層 (約 1 秒)
    python one_case.py 3-3-3 1  3 3 800     # 遅い層 (約 450 秒)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (make_exact_data, parse_or_usage, pick_stratum,  # noqa: E402
                     setup_path, solve)

setup_path()
H, r, si, nd, to = parse_or_usage(os.path.basename(__file__), sys.argv,
                                  with_timeout=True)

import sympy as sp                                             # noqa: E402
import rlct.closers.strata_closer as SC                         # noqa: E402

Hr = [h - r for h in H]
rho = SC.jacobian_rank_at(H, r) if r else 0
orb, cod, oI, Ws, ranks = pick_stratum(H, r, si)
X = make_exact_data(nd, H[-1], seed=1)

head = (f"H={tuple(H)} r={r} Hr={tuple(Hr)} rho={rho} 縮約部の階数={ranks} "
        f"n_data={nd} codim={cod} ord_I={oI}")
try:
    lam, m, lreg, lcore, nc, el = solve(Ws, X, timeout=to)
except Exception as e:                                          # noqa: BLE001
    print(f"RESULT {head}  ERROR {type(e).__name__}: {str(e)[:90]}")
    raise SystemExit(0)
if lam is None:
    print(f"RESULT {head}  TIMEOUT {el:.0f}s")
    raise SystemExit(0)
resid = sp.Rational(lam) - sp.Rational(rho, 2)
print(f"RESULT {head}  lam={lam} m={m} lam_reg={lreg} lam_core={lcore} "
      f"core={nc}本 lam-rho/2={resid} {el:.1f}s")
