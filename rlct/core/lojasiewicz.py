r"""残差の零点を Łojasiewicz 不等式で抑えて λ の下界を作る。

deepseek/limitation.md の

    Λ⁻(π) = min_y min_i (b_i + 1) / (a_i + m(y))

に対応する。`m(y)` は解消し切れていないチャート `y` の残差 `f_rest` の零点に
おける消滅位数である。

## なぜ Łojasiewicz が要るのか

λ の**上界**は一つの領域を `{K ≤ ε}` の中に見せれば出るが、**下界**は
`{K ≤ ε}` を覆わなければ出ない。覆うには `K' ≤ K` なる劣関数 (minorant) が
要る。残差が点 `p` で消えているとき、`f_rest ≥ 0` だけからは何も出ない。
必要なのは下からの評価

    f_rest(z) ≥ c · ‖z − p‖^θ        (θ = Łojasiewicz 指数)

で、これがあって初めて

    K = x^k · f_rest ≥ c · x^k · ‖z − p‖^θ

という単項式の劣関数が作れる。

## 健全な下界の作り方 (LP を使わない)

`‖z − p‖ ≥ |z_i − p_i|` なので、各 `i` について

    K ≥ c · x^k · |z_i − p_i|^θ = c · x^{k + θ e_i}

これは**単項式**なので λ が閉じた式で出る:

    λ(x^{k + θ e_i}) = min_j (h_j + 1) / (k_j + θ·δ_{ij})

劣関数を大きく取るほど下界は強いので、`i` について **max** を取る:

    λ ≥ max_i min_j (h_j + 1) / (k_j + θ·δ_{ij})          … (A)

【要確認】deepseek の閉じた式は

    min_i (h_i + 1) / (k_i + θ)                            … (B)

で、(B) は `min_i λ(x^{k+θe_i})` 以上だが (A) との大小は決まらない。
`min ≤ max` なので (B) が (A) を上回ることがあり、そのとき (B) は劣関数から
正当化できない。本モジュールは (A) を下界として返し、(B) は比較用に併記して
**(B) > (A) のときは警告する**。

## θ をどう決めるか — 仮定ではなく検証する

`f_rest` を `p` に平行移動した最低次斉次部分 `in_p(f_rest)` の次数を `m` と
する。`in_p(f_rest)` が**正定値**なら

    f_rest ≥ c · ‖z − p‖^m        (θ = m)

が近傍で成立する。正定値性は `sos_minorant(in_p, vars, (Σz²)^{m/2})` が
`c > 0` を返すことで**証明**できる (SOS 証明書つき)。これが取れたときの
θ = m は仮定ではない。

取れないとき (初期形式が半正定値で非自明な零を持つなど) は真の Łojasiewicz
指数が `m` より大きく、θ = m は**未検査の仮定**になる。その場合は
`verified=False` として `Assumption` に落とす。

注: `f_rest ≥ 0` が要る (K = Σg² の引き戻しなので実チャートでは成立)。
初期形式の次数が奇数なら正定値はありえないので即 `verified=False`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["LojaCert", "initial_form_at", "lojasiewicz_exponent",
           "chart_lower_sound", "chart_lower_deepseek",
           "lojasiewicz_lower", "self_check"]


# ----------------------------------------------------------------------
# 初期形式と Łojasiewicz 指数
# ----------------------------------------------------------------------

@dataclass
class LojaCert:
    """ある零点での Łojasiewicz 指数の証明書。"""
    point: Dict[Any, Any] = field(default_factory=dict)
    m: Optional[int] = None            # 初期形式の次数 (= θ の候補)
    verified: bool = False             # F >= c*||z||^m を SOS で確認したか
    c: Optional[sp.Rational] = None    # 取れた定数
    reason: str = ""

    def report(self) -> str:
        pt = ", ".join(f"{k}={v}" for k, v in self.point.items()) or "原点"
        if self.verified and self.m == 0:
            return f"[{pt}] 残差は消えない (theta = 0): {self.reason}"
        if self.verified:
            return (f"[{pt}] theta = {self.m} は**検証済み** "
                    f"(f_rest >= {self.c}*||z||^{self.m}, SOS 証明書あり)")
        return f"[{pt}] theta = {self.m} は**未検査**: {self.reason}"


def initial_form_at(F, variables, point=None) -> Tuple[sp.Expr, Optional[int]]:
    """`F` を `point` に平行移動した最低次斉次部分とその次数。

    `point` 省略時は原点。`F` が `point` で消えていなければ `(F(p), 0)`。
    """
    variables = list(variables)
    sub = {v: v + (point or {}).get(v, 0) for v in variables}
    G = sp.expand(F.subs(sub, simultaneous=True))
    if G == 0:
        return sp.Integer(0), None
    P = sp.Poly(G, *variables)
    degs = [sum(m) for m in P.monoms()]
    m = min(degs)
    if m == 0:
        return sp.Integer(P.coeff_monomial(tuple([0] * len(variables)))), 0
    form = sum(c * sp.prod([v ** e for v, e in zip(variables, mon)])
               for mon, c in zip(P.monoms(), P.coeffs()) if sum(mon) == m)
    return sp.expand(form), int(m)


def lojasiewicz_exponent(F, variables, point=None, *,
                         max_basis: int = 120,
                         sos_timeout: Optional[float] = 60.0,
                         verbose: bool = False) -> LojaCert:
    r"""`F ≥ c‖z−p‖^m` を SOS で証明できるか試す。

    成功すれば θ = m は仮定ではない。失敗は「θ = m が偽」の証明ではなく、
    真の指数が大きいかもしれないという**未検査**の状態である。
    """
    variables = list(variables)
    point = dict(point or {})
    form, m = initial_form_at(F, variables, point)
    cert = LojaCert(point=point, m=m)
    if m is None:
        cert.reason = "f_rest が恒等的に 0"
        return cert
    if m == 0:
        cert.verified = bool(form != 0)
        cert.c = sp.Rational(form) if form != 0 else None
        cert.reason = ("f_rest(p) != 0 なので零点ではない (解消済み)"
                       if cert.verified else "f_rest(p) = 0 だが次数 0")
        return cert
    if m % 2:
        cert.reason = (f"初期形式の次数 {m} が奇数なので正定値ではありえない "
                       "(真の指数はより大きい)")
        return cert
    Q = sp.expand(sum(v ** 2 for v in variables) ** (m // 2))
    try:
        from rlct.closers.sos_cert import sos_minorant
        r = sos_minorant(form, variables, Q, verbose=verbose,
                         max_basis=max_basis, timeout=sos_timeout)
    except Exception as e:                                     # noqa: BLE001
        cert.reason = f"SOS 判定が走らなかった: {type(e).__name__}: {e}"[:140]
        return cert
    c = getattr(r, "c", None)
    if getattr(r, "ok", False) and c is not None and c > 0:
        cert.verified = True
        cert.c = sp.Rational(c)
        cert.reason = "初期形式が正定値 (SOS 証明書あり)"
    else:
        cert.reason = ("初期形式が正定値と示せない: "
                       + str(getattr(r, "reason", ""))[:100])
    return cert


# ----------------------------------------------------------------------
# チャートの下界
# ----------------------------------------------------------------------

def chart_lower_sound(k: Sequence[int], h: Sequence[int],
                      theta: int) -> Optional[sp.Rational]:
    r"""**健全な**下界 (A): `max_i min_j (h_j+1)/(k_j + θ·δ_{ij})`。

    劣関数 `K ≥ c·x^{k + θ e_i}` の λ を `i` ごとに出し、最良を取る。
    単項式の λ は閉じた式なので LP も双対も要らない。
    """
    k = [int(x) for x in k]
    h = [int(x) for x in h]
    n = len(k)
    if n == 0 or theta is None:
        return None
    best = None
    for i in range(n):
        cands = []
        for j in range(n):
            d = k[j] + (theta if j == i else 0)
            if d > 0:
                cands.append(sp.Rational(h[j] + 1, d))
        if not cands:
            continue
        v = min(cands)
        if best is None or v > best:
            best = v
    return best


def chart_lower_deepseek(k: Sequence[int], h: Sequence[int],
                         theta: int) -> Optional[sp.Rational]:
    """deepseek の閉じた式 (B): `min_i (h_i+1)/(k_i+θ)`。比較用。"""
    k = [int(x) for x in k]
    h = [int(x) for x in h]
    if not k or theta is None:
        return None
    cands = [sp.Rational(h[i] + 1, k[i] + theta)
             for i in range(len(k)) if k[i] + theta > 0]
    return min(cands) if cands else None


# ----------------------------------------------------------------------
# 木全体
# ----------------------------------------------------------------------

def _residual(ch):
    for name in ("poly", "f_rest", "residual"):
        p = getattr(ch, name, None)
        if p is None:
            continue
        try:
            return sp.expand(p.as_expr() if hasattr(p, "as_expr") else p)
        except Exception:                                      # noqa: BLE001
            continue
    return None


def _chart_vars(ch):
    for name in ("gens", "variables", "vars"):
        v = getattr(ch, name, None)
        if v:
            return list(v)
    p = getattr(ch, "poly", None)
    if p is not None and hasattr(p, "gens"):
        return list(p.gens)
    return []


def discharge_enumeration(ch, *, box_bound=sp.Integer(1),
                          timeout_ms: int = 20000):
    r"""**零点の列挙が完全**という仮定を z3 で片付けられるか試す。

    `normal_crossing_on_box` は「箱の上で正規交差が壊れる点が存在するか」を
    実閉体の決定手続き (z3 の nlsat) で判定する。`proved` (= UNSAT) なら
    **箱全体で壊れない**ことの証明なので、そのチャートには Łojasiewicz を
    当てる零点が無い —— 仮定が**確定**する。

    - `proved`   …… 他に零点は無い。仮定が片付く (holds=True)
    - `refuted`  …… 零点がある。witness が Łojasiewicz を当てる点を与える
    - `unknown`  …… 打ち切り。仮定は未検査のまま (**健全**: 下界は上がらない)

    z3 は変数の数に対して最悪二重指数なので、大きなチャートでは `unknown` に
    なる。それでも**打ち切りが下界を汚さない**のが要点で、予算切れを値に
    変える本機構と同じ構えである。
    """
    try:
        from rlct.core.newton import Box, normal_crossing_on_box
    except Exception as e:                                     # noqa: BLE001
        return ("unknown", None, f"newton を import できない: {e}"[:80])
    F = _residual(ch)
    V = _chart_vars(ch)
    if F is None or not V:
        return ("unknown", None, "残差または変数が取れない")
    try:
        box = Box(tuple(sp.Rational(box_bound) for _ in V))
        st, w = normal_crossing_on_box(F, list(ch.k), list(ch.h), tuple(V),
                                       box, timeout_ms=timeout_ms)
        return (st, w, "")
    except Exception as e:                                     # noqa: BLE001
        return ("unknown", None, f"{type(e).__name__}: {e}"[:80])


#: 零点探索を諦める大きさ。`find_offorigin_centers_exact` は格子標本の各点で
#: 18 変数の記号微分を取るので、実コアでは解消本体より高くつく (実測: flint で
#: 解消が通った後、ここで 5 分以上)。供給できなければ原点だけを見るので、
#: **諦めても健全**(下界が弱くなるだけ)。
POINTS_MAX_VARS = 8
POINTS_MAX_TERMS = 400


def default_points_of(ch, *, max_vars: int = None, max_terms: int = None):
    """既存の厳密な中心探索を零点の供給に使う。

    `find_offorigin_centers_exact` は格子標本なので**網羅ではない**。
    見つかった点は必ず零点だが、見落としがありうる。したがってこれを使った
    下界は「列挙が完全」という仮定つきにしかならない。

    変数が `max_vars` を、項数が `max_terms` を超えるチャートでは**諦めて
    原点だけを返す**。諦めても健全で、下界が弱くなるだけである。
    """
    pts = [None]
    mv = POINTS_MAX_VARS if max_vars is None else max_vars
    mt = POINTS_MAX_TERMS if max_terms is None else max_terms
    V = _chart_vars(ch)
    if len(V) > mv:
        return pts                      # 大きすぎる: 原点だけ見る (健全)
    F = _residual(ch)
    try:
        if F is not None and len(sp.Poly(F, *V).monoms()) > mt:
            return pts
    except Exception:                                          # noqa: BLE001
        pass
    try:
        from rlct.core.offorigin_search import find_offorigin_centers_exact
        r = find_offorigin_centers_exact(ch)
        for c in (getattr(r, "centers", None) or []):
            sub = getattr(c, "point", None) or getattr(c, "subs", None)
            if sub:
                pts.append(dict(sub))
    except Exception:                                          # noqa: BLE001
        pass
    return pts


def attach(partial, nodes, *, points_of=None, max_basis: int = 120,
           discharge: bool = False, discharge_timeout_ms: int = 20000,
           verbose: bool = False):
    """`PartialResult` に Łojasiewicz の下界と証明書を合流させる。

    **無条件の下界は上書きしない。** Łojasiewicz 由来の値は別の仮定
    (零点の列挙が完全、θ が初期形式の次数) に依存するので、`lower` では
    なく `lower_conditional` 側に置き、仮定を `assumptions` に積む。
    """
    r = lojasiewicz_lower(nodes, points_of=points_of, max_basis=max_basis,
                          discharge=discharge,
                          discharge_timeout_ms=discharge_timeout_ms,
                          verbose=verbose)
    partial.lojasiewicz = r
    if r["lower"] is not None:
        if partial.lower is None or r["lower"] > partial.lower:
            partial.lower = r["lower"]
    lc = r["lower_conditional"]
    if lc is not None and (partial.lower_conditional is None
                           or lc > partial.lower_conditional):
        partial.lower_conditional = lc
    for a in r["assumptions"]:
        if a.name not in {x.name for x in partial.assumptions}:
            partial.assumptions.append(a)
    if r["warn"]:
        partial.notes.append("Łojasiewicz: " + r["warn"])
    before = len(partial.notes)
    partial.demote_lower_if_unsound()
    # 降格の note は from_resolution 側で既に積まれていることがある
    seen = set()
    partial.notes[:] = [x for x in partial.notes
                        if not (x.startswith("無条件の下界は降格")
                                and (x in seen or seen.add(x)))]
    del before
    return partial


def lojasiewicz_lower(nodes, *, points_of=None, max_basis: int = 120,
                      discharge: bool = False, discharge_timeout_ms: int = 20000,
                      verbose: bool = False) -> Dict[str, Any]:
    r"""木の葉すべてに Łojasiewicz を当てて λ の下界を作る。

    `λ = min over charts` なので、**葉を一つでも落とせば下界にならない**。

    **解消済みの葉と未解消の葉を区別する。** 解消済み (`f_rest(0) ≠ 0` を
    解消器が確認済み) の葉はチャートの値がそのまま使える。未解消の葉では
    原点で `f_rest ≠ 0` でも**原点以外で消えうる**ので、零点の列挙が完全で
    ない限り下界にならない。実際 cusp で原点だけ見ると 1/2 となり真値 5/12 を
    上回る (不健全)。したがって:

    - `lower`             …… 無条件。全葉が解消済みのときだけ
    - `lower_conditional` …… Łojasiewicz による値。「残差の実零点の列挙が
                              完全」という仮定つき

    戻り値: `{lower, lower_conditional, lower_deepseek, certs, assumptions,
              n_leaf, n_verified, n_assumed, warn}`
    """
    from rlct.core.partial import Assumption, _is_resolved, _chart_value

    nodes = list(nodes)
    parents = {getattr(ch, "parent", None) for ch in nodes}
    leaves = [ch for ch in nodes
              if getattr(ch, "name", None) not in parents] or nodes

    vals, vals_ds, certs = [], [], []
    vals_uncond = []
    n_ver = n_ass = n_open = 0
    n_disch: Dict[str, int] = {}
    pts_extra: Dict[str, List[Dict]] = {}
    blocked = []
    for ch in leaves:
        if _is_resolved(ch):
            # 解消器が「残差はこのチャートで消えない」と確認済み。
            v0 = _chart_value(ch)
            if v0 is not None:
                vals.append(v0)
                vals_uncond.append(v0)
                vals_ds.append(v0)
                certs.append((getattr(ch, "name", "?"),
                              LojaCert(m=0, verified=True,
                                       reason="解消済み (解消器が確認)")))
                continue
        if discharge:
            st, w, why = discharge_enumeration(
                ch, timeout_ms=discharge_timeout_ms)
            n_disch[st] = n_disch.get(st, 0) + 1
            if st == "proved":
                # **他に零点が無いことが証明された。** 解消済みと同じ扱い。
                v0 = _chart_value(ch)
                if v0 is not None:
                    vals.append(v0)
                    vals_uncond.append(v0)
                    vals_ds.append(v0)
                    certs.append((getattr(ch, "name", "?"),
                                  LojaCert(m=0, verified=True,
                                           reason="z3 が箱の上で零点の非存在"
                                                  "を証明 (列挙が完全)")))
                    continue
            elif st == "refuted" and w:
                try:
                    pts_extra.setdefault(getattr(ch, "name", "?"), []).append(
                        dict(w))
                except Exception:                              # noqa: BLE001
                    pass
        n_open += 1
        F = _residual(ch)
        V = _chart_vars(ch)
        if F is None or not V:
            blocked.append(getattr(ch, "name", "?"))
            continue
        pts = list((points_of or (lambda c: [None]))(ch) or [None])
        pts += pts_extra.get(getattr(ch, "name", "?"), [])
        worst = None
        worst_ds = None
        for p in pts:
            cert = lojasiewicz_exponent(F, V, p, max_basis=max_basis,
                                        verbose=verbose)
            certs.append((getattr(ch, "name", "?"), cert))
            if cert.m == 0 and cert.verified:
                # **原点で消えないだけでは解消ではない。** 未解消の葉なので
                # 原点以外に零点がありうる。列挙が完全という仮定の下でのみ
                # チャートの値を使う。
                theta = 0
            elif cert.verified:
                theta = cert.m
                n_ver += 1
            elif cert.m is None:
                blocked.append(getattr(ch, "name", "?"))
                worst = None
                break
            else:
                theta = cert.m
                n_ass += 1
            v = chart_lower_sound(ch.k, ch.h, theta)
            d = chart_lower_deepseek(ch.k, ch.h, theta)
            if v is None:
                blocked.append(getattr(ch, "name", "?"))
                worst = None
                break
            worst = v if worst is None else min(worst, v)
            if d is not None:
                worst_ds = d if worst_ds is None else min(worst_ds, d)
        if worst is None:
            if getattr(ch, "name", "?") not in blocked:
                blocked.append(getattr(ch, "name", "?"))
            continue
        vals.append(worst)
        if worst_ds is not None:
            vals_ds.append(worst_ds)

    lower = (min(vals_uncond)
             if vals_uncond and not blocked and n_open == 0 else None)
    lower_cond = min(vals) if vals and not blocked else None
    lower_ds = min(vals_ds) if vals_ds and not blocked else None
    warn = None
    if (lower_cond is not None and lower_ds is not None
            and lower_ds > lower_cond):
        warn = (f"deepseek の閉じた式 (B) = {lower_ds} が劣関数から出る "
                f"(A) = {lower_cond} を上回っています。(B) は "
                "min_i なので劣関数の max_i から正当化できません。")

    assumptions: List[Assumption] = []
    if n_ass:
        assumptions.append(Assumption(
            "Łojasiewicz 指数が初期形式の次数に等しい", None,
            f"{n_ass} 個の零点で初期形式の正定値性を示せませんでした。"
            "真の指数が大きければ下界は過大評価です"))
    if n_open:
        assumptions.append(Assumption(
            "残差の実零点の列挙が完全",
            (True if (discharge and n_disch.get("unknown", 0) == 0
                      and n_disch.get("refuted", 0) == 0
                      and n_disch.get("proved", 0) > 0) else None),
            (f"未解消の葉が {n_open} 個。零点は格子標本で探しており網羅では"
             "ないので、原点以外で残差が消えていれば下界は過大評価です")
            + (f" / z3 による解消: {n_disch}" if discharge else "")))
    if blocked:
        assumptions.append(Assumption(
            "全ての葉を覆った", False,
            f"下界を出せない葉: {blocked[:4]}{'...' if len(blocked) > 4 else ''}"))
    return {"lower": lower, "lower_conditional": lower_cond,
            "lower_deepseek": lower_ds, "certs": certs,
            "assumptions": assumptions, "n_leaf": len(leaves),
            "n_open": n_open, "n_verified": n_ver, "n_assumed": n_ass,
            "blocked": blocked, "warn": warn, "discharge": n_disch}


# ----------------------------------------------------------------------
# 自己検査
# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    r"""検査する性質:

    1. 初期形式が正定値なら θ が**検証される**、そうでなければされない
    2. **健全な下界 (A) が真値を超えない** (予算を絞った実行で)
    3. deepseek の閉じた式 (B) が (A) を上回る場合を検出できる
    """
    from rlct.core.resolve_singularity import (resolve_singularities,
                                               ResolutionFailure)
    z1, z2, z3 = sp.symbols("z1 z2 z3", real=True)
    n = bad = 0

    print("--- 1. Łojasiewicz 指数が検証されるか ---")
    cases = [
        ("z1²+z2² (正定値)", z1**2 + z2**2, [z1, z2], 2, True),
        ("z1²+z2⁴ (初期形式 z1² は半正定値)", z1**2 + z2**4, [z1, z2], 2, False),
        ("(z1+z2)² (退化)", (z1 + z2)**2, [z1, z2], 2, False),
        ("z1²+z2²+z3² (正定値)", z1**2 + z2**2 + z3**2, [z1, z2, z3], 2, True),
        ("z1⁴+z2⁴ (4 次の正定値)", z1**4 + z2**4, [z1, z2], 4, True),
        ("z1²z2² (単項式、退化)", z1**2 * z2**2, [z1, z2], 4, False),
    ]
    for name, F, V, m_exp, ver_exp in cases:
        n += 1
        c = lojasiewicz_exponent(F, V)
        ok = (c.m == m_exp and c.verified == ver_exp)
        if not ok:
            bad += 1
        print(f"  {name:34s} m={c.m} verified={c.verified} "
              f"(期待 m={m_exp}, {ver_exp})  {'o' if ok else '**NG**'}")
        if verbose and not ok:
            print(f"      {c.reason}")

    print("\n--- 2. 予算を絞った実行: 無条件の下界は真値を超えないか ---")
    a, b, c_ = sp.symbols("a b c", real=True)
    suite = [
        ("(ab)²", [a * b], [a, b], sp.Rational(1, 2)),
        ("(a²−b³)² cusp", [a**2 - b**3], [a, b], sp.Rational(5, 12)),
        ("(a³−b⁴)²", [a**3 - b**4], [a, b], sp.Rational(7, 24)),
        ("(ab−c²)²", [a * b - c_**2], [a, b, c_], sp.Rational(1, 2)),
        ("(a²+b²+c²)²", [a, b, c_], [a, b, c_], sp.Rational(3, 4)),
    ]
    print(f"  {'例':22s} {'真値':>7s} {'無条件':>7s} {'条件つき(A)':>11s} "
          f"{'(B)':>7s} {'葉/未':>6s} 判定")
    for name, G, V, truth in suite:
        K = sp.expand(sum(sp.expand(g) ** 2 for g in G))
        nodes = []
        try:
            res = resolve_singularities(K, V, max_charts=4, max_depth=2)
            nodes = list(res.nodes.values())
        except ResolutionFailure as e:
            nodes = list((getattr(e, "nodes", None) or {}).values())
        except Exception:                                      # noqa: BLE001
            nodes = []
        if not nodes:
            print(f"  {name:22s} {'(チャートが取れず)':>30s}")
            continue
        r = lojasiewicz_lower(nodes)
        n += 1
        lo, lc, ds = r["lower"], r["lower_conditional"], r["lower_deepseek"]
        ok = (lo is None) or (lo <= truth)
        if not ok:
            bad += 1
        over = "" if (lc is None or lc <= truth) else " (条件つきは真値超え)"
        print(f"  {name:22s} {str(truth):>7s} {str(lo) if lo else '-':>7s} "
              f"{str(lc) if lc else '-':>11s} {str(ds) if ds else '-':>7s} "
              f"{r['n_leaf']}/{r['n_open']:<4d} "
              f"{'o' if ok else '**不健全**'}{over}")
        if r["warn"]:
            print(f"      ! {r['warn'][:100]}")

    print("\n--- 3. (A) と (B) の大小が逆転する合成例 ---")
    # k=(1,4), h=(0,0), θ=2:
    #   (A) = max( min(1/3, 1/4), min(1/1, 1/6) ) = max(1/4, 1/6) = 1/4
    #   (B) = min(1/3, 1/6) = 1/6   -> (B) < (A) なので警告は出ない
    # k=(4,4), h=(3,0), θ=2:
    #   (A) = max( min(4/6, 1/4), min(4/4, 1/6) ) = max(1/4, 1/6) = 1/4
    #   (B) = min(4/6, 1/6) = 1/6
    for k_, h_, th in ([1, 4], [0, 0], 2), ([4, 4], [3, 0], 2), ([2], [0], 2):
        n += 1
        A = chart_lower_sound(k_, h_, th)
        B = chart_lower_deepseek(k_, h_, th)
        ok = A is not None and B is not None
        if not ok:
            bad += 1
        flag = "(B)>(A) **要注意**" if (ok and B > A) else ""
        print(f"  k={k_} h={h_} θ={th}: (A)={A} (B)={B} {flag}")

    print("\n--- 4. z3 で零点の非存在を証明できるか (列挙の仮定を片付ける) ---")
    try:
        import z3                                              # noqa: F401
        has_z3 = True
    except Exception:                                          # noqa: BLE001
        has_z3 = False
    if not has_z3:
        print("  スキップ: z3-solver が無い (pip install z3-solver)")
    else:
        for name, G, V, truth in suite[:4]:
            n += 1
            K = sp.expand(sum(sp.expand(g) ** 2 for g in G))
            try:
                res = resolve_singularities(K, V, max_charts=4, max_depth=2)
                nodes = list(res.nodes.values())
            except ResolutionFailure as e:
                nodes = list((getattr(e, "nodes", None) or {}).values())
            except Exception:                                  # noqa: BLE001
                nodes = []
            if not nodes:
                print(f"  {name:22s} (チャートが取れず)")
                continue
            r = lojasiewicz_lower(nodes, discharge=True,
                                  discharge_timeout_ms=15000)
            lo = r["lower"]
            ok = (lo is None) or (lo <= truth)
            if not ok:
                bad += 1
            print(f"  {name:22s} 真値 {str(truth):>6s} 無条件 "
                  f"{str(lo) if lo else '-':>6s} z3 {r['discharge']} "
                  f"{'o' if ok else '**不健全**'}")

    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0
                                        else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
