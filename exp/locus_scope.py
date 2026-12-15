r"""実装すべき中心軌跡の複雑さを **regression test の範囲で** 測る。

## 方針(利用者の原則)

一般の多項式の特異点では中心が高次の複雑な式になりうるので、特定の不変量の
調査結果だけで実装の是非を決めてはいけない。一方でどこまで対応するかは
決めないと実装できない。そこで**対応範囲を現在の regression test が実際に
含む複雑さに限定**する —— `bench/cases.py` の多項式、`bench/nn_cases.py` の
網、`taylor_order` の既定値である。

## 測るもの

各ケースについて解消木を作り、中心を持つチャートごとに

  - 中心軌跡の生成元の**最大次数**と**変数の数**
  - 線形(健全)/ 非線形(実点の反証つき)/ 判定不能
  - 非線形だった場合の生成元の形

を記録し、最後に **実装が対応すべき次数の上限**を集計して出す。

使い方:
    python exp/locus_scope.py poly  [max_vars] [timeout]
    python exp/locus_scope.py nn    [max_params] [timeout]
"""
import sys
import time
from collections import Counter

sys.path.insert(0, '/home/claude/real/RosolveSingular')
sys.path.insert(0, '/home/claude/real/RosolveSingular/exp')
from _common import setup_path                                       # noqa: E402

setup_path()
import sympy as sp                                                   # noqa: E402
from rlct.core.resolve_singularity import (                          # noqa: E402
    resolve_singularities, ResolutionFailure, hull_center_indices)
from rlct.core.offorigin_search import (                             # noqa: E402
    find_offorigin_centers_exact, chart_invariant)
from rlct.core.center_ideal import (                                 # noqa: E402
    analyze_center_ideal, center_ideal_generators, real_zero_generators,
    nonlinearity_witness)

MODE = sys.argv[1] if len(sys.argv) > 1 else "poly"
ARG = int(sys.argv[2]) if len(sys.argv) > 2 else (4 if MODE == "poly" else 24)
TO = int(sys.argv[3]) if len(sys.argv) > 3 else 30
#: 網は 1040 ケースあるので、**構成ごとに均等に間引く**。全部回すと
#: 1 ケース 10 秒で 3 時間かかる。間引いた件数は必ず報告する。
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
#: 高速モード。**非線形性を健全に言えるのは実点の反証だけ**なので、
#: Singular の既約分解と SOS の剥がしを外しても「非線形が在るか」という
#: 問いには答えられる (1 ケース 500 秒 -> 1 秒)。答えられなくなるのは
#: 「線形であることが健全に言える」側だけで、そちらは「不明」に落とす。
FAST = ("--fast" in sys.argv)


def _wit_degree(ch, points):
    """反証が出たとき、中心の式の次数の目安を返す (剥がせたときだけ)。"""
    try:
        rz = real_zero_generators(ch.f_rest())
        if not rz:
            return None
        return max(int(sp.Poly(sp.expand(g), *ch.gens).total_degree())
                   for g in rz)
    except Exception:                                          # noqa: BLE001
        return None


def collect(name, K, V, *, max_charts=260, singular_to=TO):
    """1 ケースの解消木を走査して中心軌跡の記録を返す。"""
    rows = []
    t0 = time.time()
    try:
        res = resolve_singularities(K, V, recenter=False,
                                    max_charts=max_charts,
                                    max_tree_nodes=max_charts)
        nodes = dict(res.nodes)
    except ResolutionFailure as e:
        nodes = dict(getattr(e, "nodes", {}) or {})
    except Exception:                                              # noqa: BLE001
        return rows, 0, time.time() - t0
    for nm, ch in nodes.items():
        fr = sp.expand(ch.f_rest())
        if fr == 0:
            continue
        has_origin = (fr.subs({v: 0 for v in ch.gens}) == 0)
        s = find_offorigin_centers_exact(ch)
        if not s.points and not has_origin:
            continue
        if FAST:
            wit = (nonlinearity_witness(ch, s.points) if len(s.points) >= 2
                   else None)
            rows.append({
                "case": name, "chart": nm,
                "inv": chart_invariant(ch, s.points),
                "n_vars": len(ch.gens), "n_gens": None, "max_deg": None,
                "peeled": None, "dimC": None,
                "verdict": "非線形" if wit is not None else "不明",
                "hull": (hull_center_indices(ch, s.points) is not None
                         if s.points else False),
                "wit": wit is not None,
                "wit_deg": (_wit_degree(ch, s.points) if wit is not None
                            else None),
            })
            continue
        gens, VV = center_ideal_generators(ch, order=2)
        degs = []
        for g in gens:
            try:
                degs.append(int(sp.Poly(sp.expand(g), *VV).total_degree()))
            except Exception:                                      # noqa: BLE001
                pass
        wit = (nonlinearity_witness(ch, s.points) if len(s.points) >= 2
               else None)
        ci = analyze_center_ideal(ch, order=2, timeout=singular_to,
                                  points=s.points)
        verdict = ("非線形" if ci.nonlinear_witness is not None else
                   "空" if ci.empty else
                   "線形" if ci.all_linear else
                   "時間切れ" if ci.timed_out else "不明")
        rows.append({
            "case": name, "chart": nm, "inv": chart_invariant(ch, s.points),
            "n_vars": len(VV), "n_gens": len(gens),
            "max_deg": max(degs) if degs else None,
            "peeled": ci.peeled, "dimC": ci.dim,
            "verdict": verdict,
            "hull": hull_center_indices(ch, s.points) is not None
            if s.points else False,
            "wit": wit is not None,
        })
    return rows, len(nodes), time.time() - t0


def poly_cases(max_vars):
    from bench.cases import structured_cases
    out = []
    for name, f, v, fam in structured_cases(max_vars=max_vars):
        # K = f**2 ではなく f 自体を K とみなす (cases.py の f は既に K の形)
        out.append((f"{fam}/{name}", sp.expand(f), list(v)))
    return out


def random_poly_cases(n_max):
    """スパースなランダム多項式 (bench/cases.py の random スイート)。"""
    from bench.cases import random_cases
    out = []
    for name, f, v, fam in random_cases(n_list=tuple(range(2, n_max + 1))):
        out.append((f"{fam}/{name}", sp.expand(f), list(v)))
    return out


def nn_cases(max_params):
    from bench.nn_cases import relu_grid
    out = []
    for c in relu_grid(max_params=max_params):
        gens = getattr(c, "generators", None) or getattr(c, "gens", None)
        vs = getattr(c, "variables", None) or getattr(c, "vars", None)
        if not gens or not vs:
            continue
        K = sp.expand(sum(sp.expand(g) ** 2 for g in gens))
        out.append((f"nn/{c.name}", K, list(vs)))
    return out


cases = (poly_cases(ARG) if MODE == "poly" else
         random_poly_cases(ARG) if MODE == "random" else
         nn_cases(ARG))
n_all = len(cases)
if LIMIT and n_all > LIMIT:
    stride = max(1, n_all // LIMIT)
    cases = cases[::stride][:LIMIT]
print(f"モード {MODE}、ケース {len(cases)} 個 (全 {n_all} 個から"
      f"{'均等に間引き' if LIMIT and n_all > LIMIT else '間引きなし'})、"
      f"Singular timeout {TO}s\n", flush=True)

allrows = []
for i, (name, K, V) in enumerate(cases):
    rows, nnodes, dt = collect(name, K, V)
    allrows.extend(rows)
    nl = sum(1 for r in rows if r["verdict"] == "非線形")
    print(f"[{i+1}/{len(cases)}] {name[:46]:46s} 節点 {nnodes:>3} "
          f"中心 {len(rows):>2} 非線形 {nl:>2}  [{dt:.1f}s]", flush=True)

print(f"\n=== ケース {len(cases)} 個、中心を持つチャート {len(allrows)} 個 ===")
vc = Counter(r["verdict"] for r in allrows)
print("\n判定の分布:")
for k, c in vc.most_common():
    print(f"   {k:10s} {c}")

nl = [r for r in allrows if r["verdict"] == "非線形"]
print(f"\n**非線形が確定した軌跡 {len(nl)} 個**")
if nl:
    dd = Counter(r["max_deg"] for r in nl)
    nv = Counter(r["n_vars"] for r in nl)
    print("   生成元の最大次数の分布:", dict(sorted(dd.items(),
                                                key=lambda x: (x[0] or 0))))
    print("   変数の数の分布:", dict(sorted(nv.items())))
    print(f"   => **実装が対応すべき次数の上限: "
          f"{max(d for d in dd if d is not None)}**")
    print(f"   => **変数の数の上限: {max(nv)}**")
    print("\n   非線形だったケース (最大 12 件):")
    for r in nl[:12]:
        print(f"      {r['case'][:40]:40s} {r['chart'][-26:]:26s} "
              f"不変量 {r['inv']} 次数 {r['max_deg']} 変数 {r['n_vars']}")
unk = [r for r in allrows if r["verdict"] in ("不明", "時間切れ")]
print(f"\n判定不能 {len(unk)} 個 (ここに非線形が隠れている可能性がある)")
lin = [r for r in allrows if r["verdict"] == "線形"]
print(f"線形 (健全) {len(lin)} 個")
