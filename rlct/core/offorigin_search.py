r"""offorigin_search.py — 原点以外の中心を数値で探し**厳密に検証する**

なぜ要るか
----------
`resolve_singularity._offorigin_centers()` は例外因子上の非正規交差点を

```python
sols = sp.solve(eqs, others, dict=True)      # 11 変数の多項式連立の記号解
```

で探す。これが `recenter_max_vars = 4` の実質的な理由である。12 変数の core
では `sp.solve` が返らないので、門を上げても中身がここで詰まる。

そして**この門が残った唯一のボトルネック**だと測定で確定している
(`claude/newton-fan-and-singular.md`):

- `newton_cert`(単一重みの SOS): `degenerate`。反例つきで 0.4 秒
- `newton_fan`(トーリック細分): 実コアで 0 チャート解消。**原理的に届かない**
- L2(Singular の b 関数、門を緩めて): `λ_core ≥ 1/2` が天井
- 解消器・層の公式・τ の三経路が **2** で一致する

**【撤回】ここには「真値は 2(三経路一致)」と書いてあったが誤りである。**
三つとも上界なので、一致しても下界にはならない
(`claude/recenter-and-retraction.md` §0)。したがって recenter に期待するのは
二つある:

  (1) 原点以外に中心が残っていなければ解消が完備になり、解消器の値が
      上界ではなく**等号**になる
  (2) 中心が残っていれば、それを潰して**上界が下がる**

実測は (2) だった。付け替えを有効にして 400 チャートで打ち切ると
`λ_core ≤ 767/511 ≈ 1.5010` となり、2 を下回る
(`exp/recenter_core.py`、2026-12-15)。参照値 3/2 と 0.001 しか違わない。

方針 — 数値で探し、厳密に検証する
----------------------------------
判定は厳密演算に載せ、数値は候補の発見にだけ使う(本件で繰り返し確認された
方針)。具体的には

  1. 例外因子の変数 `e`(`k_e > 0` または `h_e > 0`)ごとに
     `g = f_rest|_{e=0}` を作る。
  2. `S(x) = g² + Σ_v (∂g/∂v)²` を他の変数について数値的に最小化する
     (多点からの最小化)。`S = 0` が非正規交差点の条件。
  3. 近零の候補を**有理数に丸め**、以下を**すべて記号で**確認する。
       (a) `g(p) == 0`
       (b) `∂g/∂v (p) == 0`  (すべての v)
       (c) `p` が原点でない
       (d) **`phi(p) == 0`** — もとの原点に写る
     (d) が要る。例外因子でない座標超平面上の点は原点に写らず、原点での
     局所 RLCT には無関係である。
  4. 通った点だけを返す。

限界(明記)
------------
厳密な検証は有理数に丸めてから行うので、**無理数の点は原理的に検証できない**。
したがって「見つからない」は「無い」の証明ではない。`verified_complete`
フラグでこれを区別し、呼び出し側が厳密性を主張しないようにする。

過去の測定との違い
------------------
`exp/probe_offorigin.py` は以前「候補 800 個以上、厳密に検証できた点 0」で、
落ちた理由は**すべて `phi(p) ≠ 0`**(原点に写らない)だった。本モジュールは
同じ検証を**解消器の内側**で、各チャートの `f_rest` に対して行う。チャートの
例外因子上の点は構成上もとの原点に写るので、この失敗様式を避けられる。
"""
from __future__ import annotations

import itertools

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["CenterSearch", "lattice_zeros", "find_offorigin_centers",
           "multiplicity_at_origin", "multiplicity_at_point", "center_locus",
           "chart_invariant", "last_step_kind",
           "find_offorigin_centers_exact", "install",
           "exactness_report", "ExactnessReport", "self_check"]


# ----------------------------------------------------------------------

@dataclass
class CenterSearch:
    """探索の結果。"""

    points: List[Dict[sp.Symbol, sp.Rational]] = field(default_factory=list)
    n_candidates: int = 0
    n_verified: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)
    verified_complete: bool = False   # 「無い」と言えるか (有理点に限る)
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        L = [f"候補 {self.n_candidates} 個、厳密に検証できた点 {self.n_verified} 個"]
        if self.rejected:
            items = ", ".join(f"{k}: {v}" for k, v in
                              sorted(self.rejected.items(), key=lambda kv: -kv[1]))
            L.append(f"  棄却の理由: {items}")
        for n in self.notes:
            L.append(f"  - {n}")
        return "\n".join(L)


def _rat(x: float, max_den: int = 10 ** 6) -> sp.Rational:
    return sp.Rational(Fraction(float(x)).limit_denominator(max_den))


def _snap(x: float, max_den: int, snap_tol: float) -> sp.Rational:
    """単純な有理数に寄せる。0, ±1, ±1/2 などに近ければそれにする。"""
    for q in (1, 2, 3, 4, 6):
        for p in range(-4 * q, 4 * q + 1):
            v = p / q
            if abs(x - v) <= snap_tol:
                return sp.Rational(p, q)
    return _rat(x, max_den)


# ----------------------------------------------------------------------

def lattice_zeros(g: sp.Expr, others: Sequence[sp.Symbol], *,
                  vals: Sequence[sp.Rational] = (sp.Integer(1), sp.Integer(-1),
                                                 sp.Integer(2), sp.Integer(-2),
                                                 sp.Rational(1, 2),
                                                 sp.Rational(-1, 2)),
                  max_support: int = 2, max_hits: int = 8,
                  max_subs: int = 20000) -> List[Dict[sp.Symbol, sp.Rational]]:
    r"""`g = 0` となる**単純な有理点**を厳密に列挙する(支持の小さい順)。

    数値最小化よりこちらが本筋である。実測:

    - 数値最小化は `|x| ~ 37`、次数 8 で破綻する。倍精度の誤差が `3.5e-4` に
      なり、「最小値 `-8.6e-6`」は完全に誤差の中だった。緩い閾値
      (`S < 1e-9` = `|g| < 3e-5`)が**偽の候補**を量産していた。
    - 格子走査は**ミリ秒〜十数秒で厳密な零点**を出す。実コアで 46 個の
      零点、うち 17 個が本物の中心だった。

    構造化されたイデアル (ニューラルネットのファイバー) では中心が
    `±1`, `±2`, `±1/2` のような単純な点に乗りやすい。これは偶然ではなく、
    生成元が整数係数で、退化が「2 つの経路が打ち消す」形で起きるためである。

    **網羅的ではない。** 支持が `max_support` 以下で値が `vals` の点しか見ない
    ので、「見つからない」は「無い」の証明ではない。
    """
    out: List[Dict[sp.Symbol, sp.Rational]] = []
    n = len(others)
    subs_done = 0
    for sup in range(1, max_support + 1):
        for idx in itertools.combinations(range(n), sup):
            for vv in itertools.product(vals, repeat=sup):
                subs_done += 1
                if subs_done > max_subs:
                    return out
                pt = {v: sp.Integer(0) for v in others}
                for j, val in zip(idx, vv):
                    pt[others[j]] = val
                if sp.expand(g.subs(pt, simultaneous=True)) == 0:
                    out.append(pt)
                    if len(out) >= max_hits:
                        return out
    return out


#: **生成元の供給。** 上の層から注入される(`subvariety_center.install()`)。
#: チャートの `f_rest` は `(Σ_j (g_j∘φ)²)/(y^k·unit)` なので、中心の判定は
#: 920 項の `f_rest` とその勾配 12 本ではなく、**4 本の小さな生成元**で
#: できる。ここから `subvariety_center` を import すると循環になるので注入。
_GEN_HOOK = None


def install_generator_hook(fn):
    """中心の式を供給する関数を注入する。前の値を返す(復元用)。"""
    global _GEN_HOOK
    old = _GEN_HOOK
    _GEN_HOOK = fn
    return old


def _chart_generators(chart):
    if _GEN_HOOK is None:
        return None
    try:
        g = _GEN_HOOK(chart)
    except Exception:                                          # noqa: BLE001
        return None
    return g or None


def find_offorigin_centers_exact(chart, *, max_support: int = 2,
                                 max_points: int = 6, max_hits: int = 8,
                                 max_terms: int = 60000,
                                 verbose: bool = False) -> CenterSearch:
    r"""厳密な格子走査で原点以外の中心を探す。**数値を一切使わない。**

    中心の条件(`_offorigin_centers` と同じ):
    `g = f_rest|_{e=0}` について `g = 0`、`∇g = 0`、`p ≠ 0`、`phi(p) = 0`。
    """
    out = CenterSearch()
    gens = list(chart.gens)
    f = chart.f_rest()
    if f == 0 or not f.free_symbols:
        out.notes.append("f_rest が定数なので中心はありません")
        out.verified_complete = True
        return out
    if len(sp.Add.make_args(sp.expand(f))) > max_terms:
        out.notes.append(f"f_rest が大きすぎるので省略 (上限 {max_terms} 項)")
        return out
    exc = [v for v, kv, hv in zip(gens, chart.k, chart.h) if kv > 0 or hv > 0]
    if not exc:
        out.notes.append("例外因子がありません")
        out.verified_complete = True
        return out
    phi = dict(chart.phi)
    # **生成元が供給されていればそちらで判定する。**
    # f_rest = (Σ_j (g_j∘φ)²)/(y^k·unit) なので、単項式が 0 でない所では
    #     f_rest(p) = 0  <=>  すべての j で (g_j∘φ)(p) = 0
    # であり、平方和が消えるので **∇f_rest(p) = 0 も自動**に従う。
    # したがって 920 項の f_rest とその勾配 12 本を扱う代わりに、
    # 4 本の小さな生成元 (実測 3 本が単項式、1 本が 11 項) で済む。
    CG = _chart_generators(chart)
    for e in exc:
        others = [v for v in gens if v != e]
        if not others:
            continue
        scan = None
        rest_eqs: List[sp.Expr] = []
        use_gens = False
        if CG:
            Ge = [sp.expand(sp.sympify(x).subs({e: sp.Integer(0)}))
                  for x in CG]
            Ge = [x for x in Ge if x != 0 and x.free_symbols]
            if Ge:
                # 項数の少ない生成元で走査し、残りで篩う
                Ge.sort(key=lambda x: len(sp.Add.make_args(x)))
                scan, rest_eqs = Ge[0], Ge[1:]
                use_gens = True
                out.notes.append(
                    f"生成元で判定 ({len(Ge)} 本、走査は "
                    f"{len(sp.Add.make_args(scan))} 項)")
        if scan is None:
            scan = sp.expand(f.subs({e: sp.Integer(0)}))
            rest_eqs = []
        g = scan
        if g == 0 or not g.free_symbols:
            continue
        for pt in lattice_zeros(g, others, max_support=max_support,
                               max_hits=max_hits):
            out.n_candidates += 1
            if all(pt[v] == 0 for v in others):
                out.rejected["原点"] = out.rejected.get("原点", 0) + 1
                continue
            if use_gens:
                # **生成元で判定する道では勾配の条件を課さない。**
                # 中心の条件は「すべての生成元が消える」ことで、
                # f_rest は平方和なのでそのとき ∇f_rest も自動的に消える。
                # ここで ∇(走査に使った生成元) = 0 を要求するのは**誤り**で、
                # 生成元が 1 本のとき (f_rest ∝ g²) 本物の中心を
                # 取りこぼしていた (実測: 6 個の中心が 0 個になる)。
                if any(sp.expand(x.subs(pt, simultaneous=True)) != 0
                       for x in rest_eqs):
                    out.rejected["他の生成元が消えない"] = \
                        out.rejected.get("他の生成元が消えない", 0) + 1
                    continue
            elif any(sp.expand(sp.diff(g, v).subs(pt, simultaneous=True)) != 0
                     for v in others):
                out.rejected["grad g (p) != 0"] = \
                    out.rejected.get("grad g (p) != 0", 0) + 1
                continue
            full = dict(pt)
            full[e] = sp.Integer(0)
            if any(sp.expand(sp.sympify(ex).subs(full, simultaneous=True)) != 0
                   for ex in phi.values()):
                out.rejected["phi(p) != 0 (原点に写らない)"] = \
                    out.rejected.get("phi(p) != 0 (原点に写らない)", 0) + 1
                continue
            out.points.append(full)
            out.n_verified += 1
            if verbose:
                nz = {str(k): str(v) for k, v in full.items() if v != 0}
                print(f"    [center] {chart.name}: {nz}")
            if len(out.points) >= max_points:
                out.notes.append("中心が見つかりました (付け替えて再帰すること)")
                return out
    if out.points:
        out.notes.append("中心が見つかりました (付け替えて再帰すること)")
    else:
        out.notes.append(
            "格子 (支持 <= %d、値 ±1/±2/±1/2) に中心はありませんでした。"
            "**網羅的ではないので「無い」の証明ではありません**" % max_support)
    return out


def find_offorigin_centers(chart, *, starts: int = 160, max_points: int = 4,
                           tol: float = 1e-9, snap_tol: float = 1e-6,
                           max_den: int = 10 ** 6, seed: int = 0,
                           max_terms: int = 60000,
                           verbose: bool = False) -> CenterSearch:
    r"""`chart` の例外因子上の非正規交差点を数値で探し、厳密に検証して返す。

    `resolve_singularity._offorigin_centers` と**同じ条件**を課す:
    `g = f_rest|_{e=0}` について `g = 0` かつ `∇g = 0`、原点でない、
    そして `phi(p) = 0`(もとの原点に写る)。

    違いは探索の方法だけで、`sp.solve` の代わりに数値最小化 + 厳密検証を使う。
    """
    import numpy as np

    out = CenterSearch()
    gens = list(chart.gens)
    f = chart.f_rest()
    if f == 0 or not f.free_symbols:
        out.verified_complete = True
        out.notes.append("f_rest が定数なので中心はありません")
        return out
    if len(sp.Add.make_args(sp.expand(f))) > max_terms:
        out.notes.append(f"f_rest が {len(sp.Add.make_args(sp.expand(f)))} 項"
                         f" (上限 {max_terms}) なので探索を省略しました")
        return out

    exc = [v for v, kv, hv in zip(gens, chart.k, chart.h) if kv > 0 or hv > 0]
    if not exc:
        out.verified_complete = True
        out.notes.append("例外因子がありません")
        return out

    phi = dict(chart.phi)
    rng = np.random.default_rng(seed)
    seen: List[Tuple] = []

    for e in exc:
        others = [v for v in gens if v != e]
        if not others:
            continue
        g = sp.expand(f.subs({e: sp.Integer(0)}))
        if g == 0 or not g.free_symbols:
            continue
        grads = [sp.diff(g, v) for v in others]
        # S = g^2 + sum (dg/dv)^2 を**記号で展開してはいけない**。
        # f_rest は 178 項あり、2 乗すると万単位になって lambdify が詰まる
        # (実測: この展開のせいで 1 節点すら終わらなかった)。g と勾配を
        # 別々に lambdify し、S とその勾配は数値で合成する。
        #     dS/dv = 2 g g_v + 2 sum_w g_w g_wv
        try:
            gf = sp.lambdify(others, g, "numpy")
            gvf = [sp.lambdify(others, d, "numpy") for d in grads]
            hessf = [[sp.lambdify(others, sp.diff(d, v2), "numpy")
                      for v2 in others] for d in grads]
        except Exception:                                      # noqa: BLE001
            out.rejected["lambdify 失敗"] = \
                out.rejected.get("lambdify 失敗", 0) + 1
            continue

        def fun(x):
            try:
                gv = float(gf(*x))
                gg = np.array([float(h(*x)) for h in gvf])
                return gv * gv + float(gg @ gg)
            except Exception:                                  # noqa: BLE001
                return 1e30

        def jac(x):
            try:
                gv = float(gf(*x))
                gg = np.array([float(h(*x)) for h in gvf])
                H = np.array([[float(hessf[i][j](*x))
                               for j in range(len(x))]
                              for i in range(len(x))])
                return 2.0 * (gv * gg + H.T @ gg)
            except Exception:                                  # noqa: BLE001
                return np.zeros(len(x))

        from scipy.optimize import minimize
        m = len(others)
        for t in range(starts):
            scale = 10.0 ** rng.integers(-1, 2)
            x0 = rng.normal(size=m) * scale
            try:
                r = minimize(fun, x0, jac=jac, method="L-BFGS-B",
                             options=dict(maxiter=400))
            except Exception:                                  # noqa: BLE001
                continue
            if not np.isfinite(r.fun) or r.fun > tol:
                continue
            out.n_candidates += 1
            # --- ここから厳密検証 ---------------------------------
            pt = {e: sp.Integer(0)}
            for v, xv in zip(others, r.x):
                pt[v] = _snap(float(xv), max_den, snap_tol)
            key = tuple(sorted((str(k), str(v)) for k, v in pt.items()))
            if key in seen:
                continue
            seen.append(key)
            if all(pt[v] == 0 for v in others):
                out.rejected["原点"] = out.rejected.get("原点", 0) + 1
                continue
            if sp.expand(g.subs(pt, simultaneous=True)) != 0:
                out.rejected["g(p) != 0 (丸めで外れた)"] = \
                    out.rejected.get("g(p) != 0 (丸めで外れた)", 0) + 1
                continue
            bad = False
            for d in grads:
                if sp.expand(d.subs(pt, simultaneous=True)) != 0:
                    out.rejected["grad g (p) != 0"] = \
                        out.rejected.get("grad g (p) != 0", 0) + 1
                    bad = True
                    break
            if bad:
                continue
            # phi(p) = 0 : もとの原点に写ること
            bad_phi = False
            for src, expr in phi.items():
                val = sp.expand(sp.sympify(expr).subs(pt, simultaneous=True))
                if val != 0:
                    out.rejected["phi(p) != 0 (原点に写らない)"] = \
                        out.rejected.get("phi(p) != 0 (原点に写らない)", 0) + 1
                    bad_phi = True
                    break
            if bad_phi:
                continue
            out.points.append(pt)
            out.n_verified += 1
            if verbose:
                nz = {str(k): str(v) for k, v in pt.items() if v != 0}
                print(f"    [center] {chart.name}: {nz}")
            if len(out.points) >= max_points:
                return out
    # --- 完全性の判定 -------------------------------------------------
    # 棄却理由には性質の違う二種類がある。
    #   無害: phi(p) != 0 (原点に写らないので原点での局所 RLCT に無関係)、
    #         原点そのもの、grad g (p) != 0 (非正規交差点でないので付け替え不要)
    #   有害: g(p) != 0 (本物の零点だが有理数に丸めると外れる = 無理点の疑い)
    # 無害な理由だけで落ちたなら「有理点に中心は無い」と言えるが、
    # 有害な理由が一つでもあれば検証不能な候補が残っている。
    # 「他の生成元が消えない」も無害な棄却である: その点は中心の条件を
    # 満たさないだけで、探索の取りこぼしを示さない (勾配の棄却と同じ扱い)。
    HARMLESS = ("原点", "phi(p) != 0 (原点に写らない)", "grad g (p) != 0",
                "他の生成元が消えない")
    harmful = {k: v for k, v in out.rejected.items() if k not in HARMLESS}
    if out.points:
        out.verified_complete = False
        out.notes.append("中心が見つかったので完全ではありません "
                         "(付け替えて再帰すること)")
    elif harmful:
        out.verified_complete = False
        out.notes.append(
            "検証できなかった候補が残っています: "
            + ", ".join(f"{k} x{v}" for k, v in harmful.items())
            + "。**無理点の中心である可能性があり、有理数に丸める検証では"
              "原理的に判定できません**")
    else:
        out.verified_complete = True
        if out.n_candidates == 0:
            out.notes.append("数値探索で候補が一つも出ませんでした")
        else:
            out.notes.append(
                f"候補 {out.n_candidates} 個はすべて無害な理由で落ちました "
                "(原点に写らない / 非正規交差点でない) ので、"
                "**有理点に中心は無い**と言えます")
    return out



# ----------------------------------------------------------------------
# 付け替えの規則 — 不変量と「付け替え単独の禁止」
# ----------------------------------------------------------------------

def multiplicity_at_origin(chart) -> int:
    """`f_rest` の原点での消滅位数。単元なら 0。"""
    f = chart.f_rest()
    if f == 0:
        return 10 ** 9
    try:
        P = sp.Poly(sp.expand(f), *chart.gens)
    except Exception:                                          # noqa: BLE001
        return -1
    ms = P.monoms()
    return min(sum(m) for m in ms) if ms else 0


def multiplicity_at_point(chart, p: Dict[sp.Symbol, sp.Rational]) -> int:
    r"""`f_rest` の点 `p` での消滅位数。

    `p` を原点に移す平行移動 `x -> p + x` を入れてから最低次数を測る。
    """
    f = chart.f_rest()
    if f == 0:
        return 10 ** 9
    sub = {v: v + p.get(v, 0) for v in chart.gens}
    try:
        P = sp.Poly(sp.expand(f.subs(sub, simultaneous=True)), *chart.gens)
    except Exception:                                          # noqa: BLE001
        return -1
    ms = P.monoms()
    return min(sum(m) for m in ms) if ms else 0


def center_locus(chart, points: Optional[Sequence[Dict]] = None
                 ) -> Tuple[int, List[Dict]]:
    r"""このチャートの**中心軌跡**(= 重複度が最大の悪い点の集合)。

    返り値は `(最大重複度, その重複度を達成する点のリスト)`。原点が特異なら
    原点も候補に入れる(`f_rest(0) = 0` のとき)。`points` には格子走査で
    見つかった原点以外の中心を渡す。

    **ここが前版の誤りだった箇所**である。前版は重複度を**原点で**測っていた。
    解消済みチャートでは `f_rest(0) != 0` なので原点での重複度は常に 0 で、
    不変量は実質 `(0, 例外因子の数, 変数の数)` に退化していた。そして
    `例外因子の数` はブローアップで**増えるのが正常**なので、

        (0, 2, 12) -> (0, 3, 12)

    が「不変量が増えた = 中心の取り方が誤り」と誤判定され、
    「付け替え → 既存の座標変換 → 通常のブローアップ」の連鎖が
    一歩目で止められていた(実測の `invariant_violations`)。

    Hironaka の算法で減るのは**中心軌跡上で測った**量である。
    """
    cands: List[Dict] = []
    f0 = chart.f_rest()
    if f0 != 0 and sp.expand(f0).subs({v: 0 for v in chart.gens}) == 0:
        cands.append({})
    for p in (points or []):
        cands.append(dict(p))
    if not cands:
        return 0, []
    mults = [multiplicity_at_point(chart, p) for p in cands]
    mmax = max(mults)
    return mmax, [p for p, m in zip(cands, mults) if m == mmax]


def _affine_hull_dim(chart, pts: Sequence[Dict]) -> int:
    """点集合の**アフィン包の次元**。1 点以下なら 0。"""
    if len(pts) <= 1:
        return 0
    gens = list(chart.gens)
    rows = [[sp.Rational(p.get(v, 0)) for v in gens] for p in pts]
    base = rows[0]
    M = sp.Matrix([[a - b for a, b in zip(r, base)] for r in rows[1:]])
    return int(M.rank())


def chart_invariant(chart, points: Optional[Sequence[Dict]] = None
                    ) -> Tuple[int, int, int]:
    r"""ブローアップで**辞書式に減るべき**不変量 —— 中心軌跡上で測る。

    `(中心軌跡上の最大重複度, 中心軌跡のアフィン包の次元, その重複度の点の数)`。

    各項の根拠:

    - **最大重複度**: 許容中心のブローアップで最大重複度は増えない
      (標数 0 の標準事実)。真に減れば一歩前進。
    - **アフィン包の次元**: 最大重複度が同じとき、中心軌跡が線形なら
      `hull_center_indices` が軌跡**全体**を中心に取るので次元が落ちる。
    - **点の数**: 孤立点の軌跡では 1 点ずつ付け替えても最大重複度は減らないが、
      その重複度の点の数は少なくとも 1 つ減る。実コアで悪い点が 17 個あった
      のに最大値が動かなかった現象がこの項に対応する。

    `例外因子の数` と `変数の数` は**入れない**。例外因子の数はブローアップで
    増えるのが正常で、減少すべき量に混ぜてはならない(前版の誤り)。

    `points` を渡さないと軌跡は原点だけになり、解消済みチャートでは
    `(0, 0, 0)` を返す。付け替えの判定に使うときは必ず格子走査の結果を渡す。
    """
    mmax, pts = center_locus(chart, points)
    return (mmax, _affine_hull_dim(chart, pts), len(pts))


def last_step_kind(chart) -> str:
    st = getattr(chart, "steps", None)
    return getattr(st[-1], "kind", "") if st else ""


# ----------------------------------------------------------------------
# 解消器への差し込み
# ----------------------------------------------------------------------

def install(*, starts: int = 160, max_points: int = 2, seed: int = 0,
            verbose: bool = False, keep_symbolic: bool = True,
            numeric_fallback: bool = False, max_recenter_depth: int = 2,
            require_blowup_after_recenter: bool = True,
            check_invariant: bool = True):
    r"""`resolve_singularity._offorigin_centers` を本モジュールで置き換える。

    `keep_symbolic=True` なら、まず元の `sp.solve` 版を**短い時間だけ**試し、
    何も出なければ数値探索に回す(小さい系では記号解のほうが完全)。

    返り値は元の関数で、`restore()` に渡せば戻せる。
    """
    import rlct.core.resolve_singularity as RS
    orig = RS._offorigin_centers
    # all_complete: 全ての呼び出しで「中心は無い」と言えたか。これが証明書に
    # なるので、解消の**途中で**積算する。後から全節点を再検査するのは
    # 冗長で、しかも 101 節点 × starts=40 で予算を使い切った (実測)。
    stats = {"calls": 0, "symbolic": 0, "numeric": 0, "found": 0,
             "all_complete": True, "incomplete_charts": [], "capped": 0,
             "blocked_bare_recenter": 0, "invariant_violations": []}
    inv_at_recenter: Dict[str, Tuple[int, int, int]] = {}

    def hybrid(chart, max_solutions: int = 4):
        stats["calls"] += 1
        # **素朴な付け替えは終わらない。** 平行移動だけでは不変量が減らず、
        # 移動後に同じ退化が別の移動先に現れる。実測では
        #   ...r3-u_1_weight_2_1r3-u_1_weight_2_1r3-...
        # と同じ中心を付け替え続けて 1800 秒で打ち切りになった。
        # resolve_singularity の `seen` は f_rest を見るが、平行移動で f_rest が
        # 変わるので無限反復を検出できない。系列ごとに上限を置く。
        # (1) **付け替え単独を禁止する。** 直前の手が付け替えなら、まず
        #     ブローアップを通す。付け替えを連続させるのが無限ループの形。
        if require_blowup_after_recenter and last_step_kind(chart) == "recenter":
            stats["blocked_bare_recenter"] += 1
            return []
        nrec = sum(1 for st in getattr(chart, "steps", [])
                   if getattr(st, "kind", "") == "recenter")
        if nrec >= max_recenter_depth:
            stats["capped"] += 1
            return []
        if keep_symbolic and len(chart.gens) <= 5:
            try:
                pts = orig(chart, max_solutions=max_solutions)
            except Exception:                                  # noqa: BLE001
                pts = []
            if pts:
                stats["symbolic"] += 1
                stats["found"] += len(pts)
                return pts
        # **厳密な格子走査を主経路にする。** 数値最小化は次数 8・|x| ~ 37 で
        # 桁落ちして破綻し (倍精度の誤差 3.5e-4 に対し「最小値」-8.6e-6)、
        # 緩い閾値が偽の候補を量産していた。格子走査は実コアで 46 個の厳密な
        # 零点、うち 17 個の本物の中心を十数秒で出した。
        res = find_offorigin_centers_exact(
            chart, max_points=min(max_solutions, max_points), verbose=verbose)
        if not res.points and numeric_fallback:
            res = find_offorigin_centers(chart, starts=starts,
                                         max_points=max_solutions, seed=seed,
                                         verbose=verbose)
        stats["numeric"] += 1
        stats["found"] += len(res.points)
        if not res.verified_complete and not res.points:
            # 候補は出たが厳密に検証できなかった / 探索を省略した
            stats["all_complete"] = False
            if len(stats["incomplete_charts"]) < 8:
                stats["incomplete_charts"].append(
                    (chart.name, res.report().splitlines()[0]))
        # (2) **不変量の減少を検査する。** 中心軌跡が手に入ってから測る
        #     (前版は探索の**前**に原点で測っていたので、軌跡を見ていなかった)。
        #     前回の付け替え時点の不変量と比べ辞書式に減っていなければ、
        #     中心の選び方が原理的に誤り (= 点ではなく部分多様体を中心に
        #     取るべき) と報告して打ち切る。
        if res.points and check_invariant:
            inv = chart_invariant(chart, res.points)
            key = chart.name.split("r")[0]
            prev = inv_at_recenter.get(key)
            if prev is not None and inv >= prev:
                if len(stats["invariant_violations"]) < 8:
                    stats["invariant_violations"].append(
                        (chart.name[-44:], prev, inv))
                stats["capped"] += 1
                return []
            inv_at_recenter[key] = inv
        hybrid.last = res                                      # type: ignore
        return res.points

    hybrid.stats = stats                                       # type: ignore
    hybrid.original = orig                                     # type: ignore
    RS._offorigin_centers = hybrid
    return orig


def restore(orig):
    import rlct.core.resolve_singularity as RS
    RS._offorigin_centers = orig


# ----------------------------------------------------------------------
# 厳密性の判定
# ----------------------------------------------------------------------

@dataclass
class ExactnessReport:
    r"""`Resolution` の λ が**厳密**(上界であると同時に下界)かの判定。

    枝刈りは健全な下界 (`_subtree_lower_bound`) で切るので λ には影響しない
    (位数 m は `prune='ties'` で下限になりうる)。したがって λ の厳密性を
    妨げるのは次のものだけである。
    """

    exact: bool
    lam: Optional[sp.Rational] = None
    blockers: List[str] = field(default_factory=list)
    n_nodes: int = 0
    n_resolved: int = 0
    n_unverified: int = 0
    n_failed: int = 0
    recenter_ran: bool = False
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        L = ["######## 厳密性の判定 ########"]
        L.append(f"  lambda = {self.lam}")
        L.append(f"  節点 {self.n_nodes}、解消済み {self.n_resolved}、"
                 f"未検証 {self.n_unverified}、失敗 {self.n_failed}")
        L.append(f"  原点以外の中心付け替えが実行された: "
                 f"{'はい' if self.recenter_ran else 'いいえ'}")
        if self.exact:
            L.append(f"  **lambda = {self.lam} は厳密**"
                     f"(上界であると同時に下界)")
        else:
            L.append("  **厳密とは言えない**。妨げているもの:")
            for b in self.blockers:
                L.append(f"    - {b}")
        for n in self.notes:
            L.append(f"  - {n}")
        return "\n".join(L)


def exactness_report(resolution, *, center_search_complete: Optional[bool] = None
                     ) -> ExactnessReport:
    r"""解消の結果から λ の厳密性を判定する。

    `center_search_complete` : 原点以外の中心の探索が「無い」と言える形で
        終わったか。`find_offorigin_centers` の `verified_complete` を渡す。
        `None` なら不明として扱い、厳密とは言わない。
    """
    nodes = dict(getattr(resolution, "nodes", {}) or {})
    rep = ExactnessReport(exact=False, lam=getattr(resolution, "rlct", None),
                          n_nodes=len(nodes))
    unverified, failed, resolved = 0, 0, 0
    for nd in nodes.values():
        st = str(getattr(nd, "status", ""))
        if getattr(nd, "resolved", False):
            resolved += 1
        if "unverified" in st:
            unverified += 1
        if st.startswith("failed"):
            failed += 1
    rep.n_resolved, rep.n_unverified, rep.n_failed = resolved, unverified, failed
    rep.recenter_ran = any(
        s.kind == "recenter" for nd in nodes.values()
        for s in getattr(nd, "steps", [])
    )

    if rep.lam is None or rep.lam is sp.oo:
        rep.blockers.append("lambda が確定していません")
    if unverified:
        rep.blockers.append(
            f"{unverified} 個の chart が `-unverified`"
            " (引き戻しの恒等式が確認できていない)")
    if failed:
        rep.blockers.append(f"{failed} 個の chart が failed (未解消)")
    for w in getattr(resolution, "warnings", []) or []:
        if "一度も実行されていません" in w:
            rep.blockers.append("recenter が門前払いされている"
                                " (recenter_max_vars を上げること)")
        elif "recenter=False" in w:
            rep.blockers.append("recenter=False なので原点以外の中心が"
                                "残っている可能性がある")
        elif "過大評価" in w:
            rep.blockers.append(f"解消器の警告: {w[:60]}")
    if center_search_complete is None:
        rep.blockers.append("原点以外の中心の探索が「無い」と言える形で"
                            "終わっていません (center_search_complete=None)")
    elif not center_search_complete:
        rep.blockers.append("原点以外の中心が見つかっているか、探索が"
                            "打ち切られています")
    rep.notes.append("枝刈りは健全な下界で切るので lambda の厳密性には"
                     "影響しません (位数 m は prune='ties' で下限になりえます)")
    rep.notes.append("厳密な検証は有理数に丸めてから行うので、**無理数の点は"
                     "原理的に検証できません**。「見つからない」は「無い」の"
                     "証明ではありません")
    rep.exact = not rep.blockers
    return rep


# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    r"""真値既知の例で、**中心を見つけるべき場合に見つけるか**を検査する。

    何も見つけない探索器は無価値なので、陽性対照が本体である。
    """
    from rlct.core.resolve_singularity import resolve_singularities
    a, b, c = sp.symbols("a b c", real=True)
    cases = [
        # (名前, f, 変数, 真の λ, 中心が出るべきか)
        ("cusp (a²−b³)²", (a**2 - b**3)**2, [a, b], sp.Rational(5, 12), True),
        ("(a²−b²)²", (a**2 - b**2)**2, [a, b], sp.Rational(1, 2), False),
        ("(ab)²", (a * b)**2, [a, b], sp.Rational(1, 2), False),
        ("(a²+b²)²", (a**2 + b**2)**2, [a, b], sp.Rational(1, 2), False),
        ("(ab−c²)²", (a * b - c**2)**2, [a, b, c], None, None),
        # **陰性対照 — 例外因子上の双曲線は自動的に中心ではない。**
        # λ = lct(ab+c²)/2 = min(1, 3/2)/2 = 1/2 (3 変数の非退化 2 次形式)。
        # 解消木の C0-z-z は f_rest = (ab+1)² で、例外因子 c 上に双曲線
        # ab = −1 を持つ。しかし phi = (a c², b, c) なので c = 0 では
        # (0, b, 0) に写り、双曲線上では b != 0 ゆえ **phi(p) != 0**。
        # もとの原点に写らないので局所 RLCT には無関係で、中心ではない。
        # 実コアの双曲線 uv = −1 が本物の中心なのは phi(p) = 0 が成り立つから
        # であり、「双曲線の形」ではなく phi が判定条件である。
        ("(ab+c²)² 双曲線は非中心", (a * b + c**2)**2, [a, b, c],
         sp.Rational(1, 2), None),
    ]
    bad = 0
    for name, f, vs, truth, want_center in cases:
        # まず解消して chart を得る (recenter 無しで、残る中心を見たい)
        r = resolve_singularities(f, vs, recenter=False)
        total, nv = 0, 0
        for nd in r.nodes.values():
            s = find_offorigin_centers(nd, starts=40, seed=0)
            total += s.n_candidates
            nv += s.n_verified
        ok = True
        if truth is not None and r.rlct != truth:
            ok = False
        if want_center is True and nv == 0:
            ok = False
        if want_center is False and nv > 0:
            ok = False
        if not ok:
            bad += 1
        mark = "o" if ok else "**NG**"
        if verbose:
            print(f"  {name:18s} λ = {str(r.rlct):>6s} 真値 {str(truth):>6s} "
                  f"節点 {len(r.nodes):>2} 候補 {total:>3} 検証済み {nv:>2} "
                  f"{mark}")
    # 厳密性の判定の検査: recenter が門前払いされていれば exact=False
    r = resolve_singularities((a**2 - b**3)**2, [a, b], recenter=True,
                              recenter_max_vars=1)
    rep = exactness_report(r, center_search_complete=True)
    ok1 = not rep.exact and any("門前払い" in x for x in rep.blockers)
    r2 = resolve_singularities((a**2 + b**2)**2, [a, b], recenter=True,
                               recenter_max_vars=16)
    rep2 = exactness_report(r2, center_search_complete=True)
    ok2 = rep2.exact
    for nm, ok in (("門前払い -> exact=False", ok1),
                   ("完備 -> exact=True", ok2)):
        if not ok:
            bad += 1
        print(f"  厳密性の判定: {nm:28s} {'o' if ok else '**NG**'}")
    nb, bad2 = _invariant_self_check()
    bad += bad2
    n = len(cases) + 2 + nb
    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0 else
                                        f"**{bad} 件 失敗**"))
    return 1 if bad else 0


class _FakeChart:
    """不変量の算術だけを検査するための最小のチャート。"""

    def __init__(self, f, gens, k=None, h=None, name="c0"):
        self._f, self.gens, self.name = f, list(gens), name
        self.k = list(k) if k is not None else [0] * len(self.gens)
        self.h = list(h) if h is not None else [0] * len(self.gens)
        self.steps = []

    def f_rest(self):
        return self._f



def _invariant_self_check() -> Tuple[int, int]:
    r"""中心軌跡上の不変量の算術を検査する。

    **陰性対照を必ず入れる**: `例外因子の数` を変えても不変量が動かないこと。
    前版の誤りはまさにここで、`n_exc` が増えただけで違反と判定されていた。
    """
    u, v = sp.symbols("u v", real=True)
    ch = _FakeChart((u * v + 1)**2, [u, v])
    hyp = [{u: sp.Rational(a), v: -1 / sp.Rational(a)}
           for a in (1, -1, 2, -2, sp.Rational(1, 2))]
    line = [{u: sp.Integer(0), v: sp.Integer(t)} for t in (1, 2, 3)]
    chk = []

    # (1) 点での重複度: 原点では f_rest(0) = 1 != 0 なので 0、
    #     双曲線上の点では (uv+1) が消えて位数 2。
    chk.append(("原点での重複度 = 0", multiplicity_at_origin(ch) == 0))
    chk.append(("双曲線上の重複度 = 2",
                multiplicity_at_point(ch, hyp[0]) == 2))

    # (2) 中心軌跡: 原点は特異でないので入らない。双曲線上の 5 点が軌跡。
    mmax, pts = center_locus(ch, hyp)
    chk.append(("軌跡の最大重複度 = 2", mmax == 2))
    chk.append(("軌跡の点の数 = 5", len(pts) == 5))

    # (3) アフィン包の次元: 双曲線上の点は 2 次元に張る。直線上の点は 1 次元。
    chk.append(("双曲線のアフィン包 = 2", _affine_hull_dim(ch, hyp) == 2))
    chk.append(("直線のアフィン包 = 1", _affine_hull_dim(ch, line) == 1))
    chk.append(("1 点のアフィン包 = 0", _affine_hull_dim(ch, hyp[:1]) == 0))

    # (4) **陰性対照**: 例外因子の数 (k, h) を変えても不変量は動かない。
    ch2 = _FakeChart((u * v + 1)**2, [u, v], k=[3, 1], h=[2, 0])
    chk.append(("n_exc に依存しない",
                chart_invariant(ch, hyp) == chart_invariant(ch2, hyp)))

    # (5) 1 点ずつ付け替えると「その重複度の点の数」が減る = 辞書式に減少。
    i5 = chart_invariant(ch, hyp)
    i4 = chart_invariant(ch, hyp[:4])
    chk.append(("点が減れば不変量も減る", i4 < i5))

    # (6) 軌跡が空なら (0, 0, 0)。
    chk.append(("軌跡が空 -> (0,0,0)", chart_invariant(ch, []) == (0, 0, 0)))

    # (7) **陰性対照 (チャート単位)** — 例外因子上の双曲線で phi(p) != 0 の場合。
    #     (ab+c²)² の解消木の C0-z-z は f_rest = (ab+1)² で双曲線 ab = −1 を
    #     持つが phi = (a c², b, c) なので原点に写らない。中心 0 個が正解。
    from rlct.core.resolve_singularity import resolve_singularities as _rs
    a, b, c = sp.symbols("a b c", real=True)
    r = _rs((a * b + c**2)**2, [a, b, c], recenter=False)
    hyp_charts = [nd for nd in r.nodes.values()
                  if sp.factor(nd.f_rest()) == (a * b + 1)**2]
    chk.append(("双曲線チャートが存在する", len(hyp_charts) == 1))
    if hyp_charts:
        s = find_offorigin_centers_exact(hyp_charts[0])
        chk.append(("双曲線 & phi!=0 -> 中心 0 個", s.n_verified == 0))
        chk.append(("落ちた理由は phi(p)!=0",
                    any("phi(p) != 0" in k for k in s.rejected)))

    bad = 0
    for nm, ok in chk:
        if not ok:
            bad += 1
        print(f"  中心軌跡の不変量: {nm:28s} {'o' if ok else '**NG**'}")
    return len(chk), bad


if __name__ == "__main__":
    raise SystemExit(self_check())
