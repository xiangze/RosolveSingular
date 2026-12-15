"""どの関数で時間が消えるかを特定する。本体は書き換えない。

    python profile_case.py H r 層の番号 n_data
    python profile_case.py                   # 使い方と層の一覧

_eliminate_regular / _linear_reduce / _drop_unit_factors_ideal を実行時に
包んで、呼び出し回数・合計秒数・出力の最大項数を出す。最大項数が中間式の
膨張の指標で、速い層と遅い層でここが 2 桁違う。

例:
    python profile_case.py 3-3-3 1 0 3      # 速い層 (約 2 秒)
    python profile_case.py 3-3-3 1 3 3      # 遅い層 (約 450 秒)
"""
import collections
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (make_exact_data, parse_or_usage, pick_stratum,  # noqa: E402
                     setup_path, solve)

setup_path()
H, r, si, nd, _to = parse_or_usage(os.path.basename(__file__), sys.argv,
                                   with_timeout=False)

import sympy as sp                                             # noqa: E402
import rlct.models.nn_rlct as NN                                # noqa: E402

STATS = collections.defaultdict(lambda: [0, 0.0, 0])   # 回数, 秒, 最大項数


def wrap(name):
    orig = getattr(NN, name)

    def f(*a, **k):
        t = time.time()
        out = orig(*a, **k)
        dt = time.time() - t
        s = STATS[name]
        s[0] += 1
        s[1] += dt
        try:
            seq = out[0] if isinstance(out, tuple) else out
            n = max(len(sp.Add.make_args(g)) for g in seq) if seq else 0
            s[2] = max(s[2], n)
        except Exception:                                      # noqa: BLE001
            pass
        return out
    setattr(NN, name, f)


for nm in ("_linear_reduce", "_linear_reduce_slow", "_eliminate_regular",
           "_drop_unit_factors_ideal"):
    if hasattr(NN, nm):
        wrap(nm)

orb, cod, oI, Ws, ranks = pick_stratum(H, r, si)
X = make_exact_data(nd, H[-1], seed=1)
t0 = time.time()
out = solve(Ws, X, timeout=100000)
total = time.time() - t0
print(f"\n### H={tuple(H)} r={r} 縮約部の階数={ranks} n_data={nd} "
      f"codim={cod} ord_I={oI}  lam={out[0]} lam_reg={out[2]} "
      f"lam_core={out[3]} core={out[4]}本  全体 {total:.1f}s")
for k, (c, s, mt) in sorted(STATS.items(), key=lambda kv: -kv[1][1]):
    print(f"  {k:28s} 呼び出し {c:>4}  計 {s:>8.1f}s "
          f"({100*s/max(total,1e-9):5.1f}%)  出力の最大項数 {mt}")
