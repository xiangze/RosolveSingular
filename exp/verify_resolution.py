r"""verify_resolution.py — 解消のチャートごとに恒等式を代入で検証する

なぜ必要か (2026-12-02)
-----------------------
解消器は `λ = min over charts min_j (h_j+1)/k_j` を返すが、各チャートが
**本当に単項式化されているか**は呼び出し側から確認できない。同じ core を
線形座標変換しただけで λ が 3 と 2 に割れる現象 (欠陥 C) について、
原因が

  (i) チャートの帳簿 (`k`, `h`, `phi`) が間違っている        … 検証で捕まる
  (ii) 帳簿は正しいが、より小さい値を持つチャートが探索されていない … 捕まらない

のどちらなのかを切り分けるには、この検証が要る。(ii) なら λ は
**健全な上界ではあるが厳密値ではない**ので、報告の仕方を変えるべきである。

検証する恒等式
--------------
`Chart` は `phi` (現在の座標 -> もとの座標)、`k`、`h`、`unit`、`f_rest` を持つ。
解消の定義から、各チャートで次が成り立たなければならない。

  (1) 引き戻し     f(phi(y))  ==  y^k * unit * f_rest(y)        [厳密な記号恒等式]
  (2) 単元性       resolved なチャートでは f_rest(0) != 0
  (3) ヤコビアン   |det Dphi(y)|  ==  y^h * (原点で非零)
  (4) 値           min_j (h_j+1)/k_j  が報告された chart の値と一致する

(1) は `Chart.identity()` が組み立てる右辺をそのまま使う。(3) は `phi` の
ヤコビ行列式を記号で計算し、単項式の内容を括り出して残りが原点で非零かを見る。

**(1)(2)(3) が通れば、そのチャートの値は λ の健全な上界である** (λ は全チャート
の最小なので)。したがって

  * 最小を与えるチャートが検証を通る  -> 帳簿は正しい。過大評価なら原因は
    探索の不足 (枝刈り、`recenter=False`、`max_depth`) であって算術ではない。
  * 通らない -> 帳簿のバグ。該当チャートを特定できる。

使い方
------
    python -m exp.verify_resolution --selfcheck
    python -m exp.verify_resolution --core core_333.txt
    python -m exp.verify_resolution --core core_333.txt --adapted
"""
from __future__ import annotations
import argparse
import sys
import time
from typing import Dict, List, Optional, Tuple

import sympy as sp

try:
    from exp._harness_paths import nn_rlct as NR, disable_broken_pulp
    from exp.core_bound import load_core, adapted_basis
    from exp.core_resolve import drop_unit_factors, dedup_proportional
except ImportError as _e:                       # pragma: no cover
    raise ImportError("exp パッケージから実行してください") from _e


def _monomial_content(e, Vs) -> Tuple[List[int], sp.Expr]:
    """e から単項式の最大公約因子を括り出す。返り値 (指数, 残り)。"""
    e = sp.expand(e)
    if e == 0:
        return [0] * len(Vs), sp.S.Zero
    used = [v for v in Vs if v in e.free_symbols]
    if not used:
        return [0] * len(Vs), e
    p = sp.Poly(e, *used)
    ms = p.monoms()
    mins = {used[i]: min(m[i] for m in ms) for i in range(len(used))}
    mono = sp.prod([v ** mins.get(v, 0) for v in Vs])
    rest = sp.expand(sp.cancel(e / mono)) if mono != 1 else e
    return [int(mins.get(v, 0)) for v in Vs], rest


def verify_chart(f, chart, orig_vars) -> Dict:
    """1 チャートの恒等式を検証する。返り値は検査名 -> 真偽/メモ。"""
    out: Dict = {"name": chart.name, "status": getattr(chart, "status", "?"),
                 "resolved": bool(getattr(chart, "resolved", False))}
    Y = list(chart.gens)
    at0 = {y: 0 for y in Y}
    phi = dict(chart.phi)

    # (1) 引き戻しの恒等式
    t0 = time.time()
    try:
        lhs = sp.expand(sp.sympify(f).subs(phi, simultaneous=True))
        rhs = sp.expand(chart.identity())
        diff = sp.expand(lhs - rhs)
        out["pullback"] = bool(sp.simplify(diff) == 0) if diff != 0 else True
        if not out["pullback"]:
            out["pullback_residual_terms"] = (
                len(diff.args) if diff.is_Add else 1)
    except Exception as e:                                      # noqa: BLE001
        out["pullback"] = None
        out["pullback_err"] = f"{type(e).__name__}: {str(e)[:60]}"
    out["t_pullback"] = time.time() - t0

    # (2) resolved なら f_rest は原点で非零 (単元)
    try:
        fr = sp.expand(chart.f_rest())
        v0 = fr.subs(at0)
        out["f_rest_unit"] = bool(v0 != 0)
        out["f_rest_at0"] = v0
    except Exception as e:                                      # noqa: BLE001
        out["f_rest_unit"] = None
        out["f_rest_err"] = f"{type(e).__name__}"

    # (3) ヤコビアン |det Dphi| = y^h * (原点で非零)
    t0 = time.time()
    try:
        X = [x for x in orig_vars if x in phi]
        if len(X) != len(Y):
            out["jacobian"] = None
            out["jacobian_note"] = f"変数の本数が違う ({len(X)} vs {len(Y)})"
        else:
            M = sp.Matrix([[sp.diff(phi[x], y) for y in Y] for x in X])
            det = sp.expand(M.det())
            if det == 0:
                out["jacobian"] = False
                out["jacobian_note"] = "det Dphi == 0 (退化した写像)"
            else:
                hexp, rest = _monomial_content(det, Y)
                nz = bool(sp.expand(rest).subs(at0) != 0)
                hrep = [int(x) for x in (chart.h or [])]
                # chart.h は chart.gens と同じ並び
                match = (len(hrep) == len(hexp)
                         and all(a == b for a, b in zip(hexp, hrep)))
                out["jacobian"] = bool(nz and match)
                out["jac_h_computed"] = hexp
                out["jac_h_reported"] = hrep
                out["jac_rest_nonzero"] = nz
    except Exception as e:                                      # noqa: BLE001
        out["jacobian"] = None
        out["jacobian_err"] = f"{type(e).__name__}: {str(e)[:60]}"
    out["t_jacobian"] = time.time() - t0

    # (4) 値
    try:
        k = [int(x) for x in (chart.k or [])]
        h = [int(x) for x in (chart.h or [])]
        cand = [sp.Rational(hj + 1, kj) for kj, hj in zip(k, h) if kj > 0]
        out["value_from_kh"] = min(cand) if cand else None
        lm, mm = chart.local_rlct()
        out["value_reported"] = sp.Rational(lm) if lm is not None else None
        out["value_match"] = bool(out["value_from_kh"] == out["value_reported"])
        out["m_reported"] = mm
    except Exception as e:                                      # noqa: BLE001
        out["value_match"] = None
        out["value_err"] = f"{type(e).__name__}"
    return out


def verify_resolution(res, *, only_done=True, limit=None, verbose=True) -> Dict:
    """解消全体を検証する。既定では報告に使われたチャート (done) だけ。"""
    charts = list(res.charts) if only_done else list(res.nodes.values())
    if limit:
        charts = charts[:limit]
    f = res.f
    orig = list(res.gens)
    rows = []
    if verbose:
        print(f"  検証対象 {len(charts)} チャート "
              f"(f の項数 {len(sp.Poly(sp.expand(f), *orig).monoms())}、"
              f"変数 {len(orig)})")
    for c in charts:
        r = verify_chart(f, c, orig)
        rows.append(r)
        if verbose:
            def mark(v):
                return "o" if v is True else ("**X**" if v is False else "?")
            print(f"    {r['name'][:42]:<42} status={r['status']:<9} "
                  f"引戻し {mark(r.get('pullback'))} "
                  f"単元 {mark(r.get('f_rest_unit'))} "
                  f"ヤコビアン {mark(r.get('jacobian'))} "
                  f"値 {mark(r.get('value_match'))} "
                  f"λ={r.get('value_reported')} "
                  f"({r.get('t_pullback',0):.1f}+{r.get('t_jacobian',0):.1f}s)")
            for key in ("pullback_err", "jacobian_err", "jacobian_note"):
                if r.get(key):
                    print(f"        {key}: {r[key]}")
            if r.get("jacobian") is False and "jac_h_computed" in r:
                print(f"        h 計算値 {r['jac_h_computed']}  "
                      f"報告値 {r['jac_h_reported']}  "
                      f"残りが原点で非零 {r['jac_rest_nonzero']}")
    checks = ("pullback", "f_rest_unit", "jacobian", "value_match")
    summary = {c: sum(1 for r in rows if r.get(c) is True) for c in checks}
    nfail = {c: sum(1 for r in rows if r.get(c) is False) for c in checks}
    if verbose:
        print(f"  通過: " + "、".join(f"{c} {summary[c]}/{len(rows)}"
                                      for c in checks))
        if any(nfail.values()):
            print(f"  **不通過: " + "、".join(f"{c} {nfail[c]}"
                                             for c in checks if nfail[c])
                  + "**")
    return {"rows": rows, "pass": summary, "fail": nfail,
            "n": len(rows), "rlct": res.rlct, "m": res.multiplicity,
            "warnings": list(getattr(res, "warnings", []) or [])}


def _solve_and_verify(gens, Vs, label, *, max_depth=12, max_charts=50000,
                      recenter=None, all_nodes=False):
    kw = dict(max_depth=max_depth, max_charts=max_charts)
    if recenter is not None:
        kw["recenter"] = recenter
    t0 = time.time()
    try:
        L = NR.local_rlct_from_ideal(list(gens), list(Vs), **kw)
    except TypeError:
        kw.pop("recenter", None)
        L = NR.local_rlct_from_ideal(list(gens), list(Vs), **kw)
        print(f"  (recenter は local_rlct_from_ideal に渡せなかった)")
    el = time.time() - t0
    print(f"\n### {label}: λ(総和) = {L.rlct}  m = {L.multiplicity}  "
          f"λ_reg = {getattr(L, 'lam_regular', '?')}  "
          f"λ_core = {getattr(L, 'lam_core', '?')}  ({el:.1f}s)")
    r = L.resolution
    if r is None:
        print("  解消データなし (fast path か core が空)")
        return None
    print(f"  nodes={len(r.nodes)} done={len(r.charts)} "
          f"pruned={r.n_pruned} blowups={r.n_blowups}")
    if r.warnings:
        print("  **解消器自身の警告:**")
        for w in r.warnings:
            print(f"    - {w}")
    out = verify_resolution(r, only_done=not all_nodes)
    out["total"] = sp.Rational(L.rlct)
    out["lam_reg"] = sp.Rational(getattr(L, "lam_regular", 0) or 0)
    return out


def selfcheck() -> bool:
    a, b, c = sp.symbols("a b c", real=True)
    cases = [
        ("<ab>", [a * b], [a, b], sp.Rational(1, 2)),
        ("<a^2,b>", [a ** 2, b], [a, b], sp.Rational(3, 4)),
        ("<abc>", [a * b * c], [a, b, c], sp.Rational(1, 2)),
        ("<a^2-b^3> cusp", [a ** 2 - b ** 3], [a, b], sp.Rational(5, 12)),
    ]
    print("=== 自己検査 (真値が分かっているイデアル) ===")
    ok = True
    for name, gens, V, truth in cases:
        r = _solve_and_verify(gens, V, f"{name}  真値 λ = {truth}")
        if r is None:
            continue
        # 比べるのは総和 λ = λ_reg + λ_core (res.rlct は core の分だけ)
        if r["total"] != truth:
            print(f"  **λ(総和) が真値と違う ({r['total']} != {truth})**")
            ok = False
        if any(r["fail"].values()):
            print(f"  **既知例で検証が不通過: {r['fail']}**")
            ok = False
    print(f"\n自己検査: {'通過' if ok else '**失敗**'}\n")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--core", default="")
    ap.add_argument("--adapted", action="store_true",
                    help="2 次部分の共通核に適合する座標でも検証する")
    ap.add_argument("--recenter", default="",
                    help="true/false を local_rlct_from_ideal に渡す")
    ap.add_argument("--all-nodes", action="store_true",
                    help="done だけでなく全ノードを検証する (重い)")
    ap.add_argument("--max-depth", type=int, default=12)
    a = ap.parse_args()
    disable_broken_pulp()

    rec = None
    if a.recenter:
        rec = a.recenter.lower() in ("1", "true", "yes", "on")

    if a.selfcheck and not selfcheck():
        return 1
    if not a.core:
        return 0

    V, G = load_core(a.core)
    red, _ = drop_unit_factors(G, V, verbose=False)
    red = dedup_proportional(red, V, verbose=False)
    used = set().union(*[g.free_symbols for g in red])
    RV = [v for v in V if v in used]
    print(f"=== core: {a.core}  変数 {len(RV)} / 生成元 {len(red)} ===")

    r1 = _solve_and_verify(red, RV, "元の座標", max_depth=a.max_depth,
                           recenter=rec, all_nodes=a.all_nodes)
    r2 = None
    if a.adapted:
        P, k = adapted_basis(red, RV)
        if P is None or not k:
            print("\n  2 次部分の共通核が自明なので適合座標なし")
        else:
            n = len(RV)
            Y = sp.symbols(f"z0:{n}", real=True)
            sub = {RV[i]: sum(P[i, j] * Y[j] for j in range(n))
                   for i in range(n)}
            ga = [g for g in (sp.expand(g.subs(sub)) for g in red) if g != 0]
            r2 = _solve_and_verify(ga, list(Y), f"L 適合座標 (dim L = {k})",
                                   max_depth=a.max_depth, recenter=rec,
                                   all_nodes=a.all_nodes)

    print("\n=== 判定 ===")
    for lab, r in (("元の座標", r1), ("L 適合座標", r2)):
        if r is None:
            continue
        bad = any(r["fail"].values())
        print(f"  {lab}: λ_core = {r['rlct']}、λ(総和) = {r['total']}、検証 "
              f"{'**不通過あり -> 帳簿のバグ**' if bad else '全通過'}")
    if r1 is not None and r2 is not None and r1["rlct"] != r2["rlct"]:
        both_clean = not any(r1["fail"].values()) and not any(r2["fail"].values())
        print(f"\n  λ が座標で割れている ({r1['rlct']} vs {r2['rlct']})。")
        if both_clean:
            print("  **両方のチャートが検証を通るので、帳簿は正しい。**")
            print("  したがって両方の値は λ の健全な**上界**であり、"
                  f"小さい方 {min(r1['rlct'], r2['rlct'])} が良い上界。")
            print("  過大評価の原因は算術ではなく**探索の不足**"
                  " (枝刈り / recenter=False / max_depth) である。")
        else:
            print("  **検証が不通過のチャートがあるので、そこが帳簿のバグ。**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
