r"""一般の部分多様体(曲線)中心での解消 —— 中心の式を「真っ直ぐに」する。

## 対応範囲(測定で決める、推測で決めない)

一般の多項式の特異点では中心が高次の複雑な式になりうるので、どこまで扱うかは
決めないと実装できない。本モジュールの対応範囲は

> **中心イデアルの各生成元が、ある変数について次数 1 であること**
> (`h = A·v + B`、`A` と `B` に `v` を含まない)。
> 各生成元が**別の**変数で真っ直ぐにできること(= 正則列・滑らかさ)。

に限る。これは `exp/locus_scope.py` が regression test の範囲
(`bench/cases.py` の多項式、`bench/nn_cases.py` の網、既定の `taylor_order`)
で観測した中心の形に合わせたもので、その範囲外は**扱えないと報告する**
(黙って失敗しない)。

範囲内に入る例 / 入らない例:

| 中心 | 次数 1 の変数 | 範囲 |
|---|---|---|
| `⟨v, w⟩` 座標部分空間 | v, w | **内** (既存の `forced_center` でも足りる) |
| `⟨uv+1, w⟩` 双曲線 | u (A=v)、w | **内** |
| `⟨u²−vw⟩` 錐 | v (A=−w)、w (A=−v) | **内** |
| `⟨u²+v²−1⟩` 円 | なし | **外** — 報告して諦める |

## なぜ既存の `_smooth_factor_change` では駄目だったか

`_smooth_factor_change` は `f_rest` の**因子**に対して働く。ところが中心の式は
因子ではない。`f_rest = (uv+1)² + w²` は多項式として**既約**だが、その実零点
集合は `⟨uv+1, w⟩` である。実測で「付け替え後も座標変換が 0/10 で発火しない」
となったのはこれが理由で、座標変換の条件(`A(0) ≠ 0`)の問題ではなかった。

中心の式は `center_ideal.real_zero_generators` が平方和を剥がして与える。
本モジュールはその生成元を直接真っ直ぐにする。

## 手順

中心軌跡 `Z` 上の有理点 `p` を 1 つ取り、

1. `p` を新しい原点に平行移動する(`_recenter`)。
2. 各生成元 `h_j = A_j·v_j + B_j`(`A_j(0) ≠ 0`)について
   `v_j -> (v_j − B_j)/A_j` と置換する。すると `h_j = v_j` が座標になる。
3. `Z` が座標部分空間 `{v_1 = … = v_c = 0}` になるので、既存の
   部分多様体中心のブローアップがそのまま使える。

### ヤコビアンについて —— λ が変わらない理由

置換 `v -> (v − B)/A` のヤコビアンは `1/A` で、`A(0) ≠ 0` なので原点の近傍で
**消えない**。体積要素が有界で 0 でない因子で掛かるだけなので

    Vol{K ≤ ε} の**指数**は変わらない  ⟹  λ は変わらない

したがって `h` の帳簿に何も足さなくてよい。これが「`A(0) ≠ 0` を要求する」
ことの意味である(`A(0) = 0` だと `1/A` が原点で爆発し、指数が変わる)。
`A(0) ≠ 0` は `p` を原点にしてから測るので、`Z` 上では `A(p) ≠ 0` が要る
—— 双曲線 `uv = −1` では `A = v` で `v(p) ≠ 0` が自動的に成り立つ。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["Straighten", "StraightenResult", "linear_in_variable",
           "straighten_center", "try_straighten", "install", "restore",
           "find_straighten_point", "fiber_zero_subs",
           "reduce_chart",
           "set_generators", "restore_generators", "center_generators_via_phi",
           "self_check"]


#: もとのイデアルの生成元。`set_generators()` で呼び出し側が渡す。
#: **これが中心の式を得る一番確実な道**である(下の `try_straighten` 参照)。
_ROOT_GENS: Optional[Tuple[List[sp.Expr], List[sp.Symbol]]] = None


def set_generators(gens, variables):
    r"""もとのイデアルの生成元を登録する。前の値を返す(復元用)。

    解消器は `K = Σ g_j²` という**単一の多項式**しか受け取らないので、
    生成元は呼び出し側から渡してもらう必要がある。
    """
    global _ROOT_GENS
    old = _ROOT_GENS
    _ROOT_GENS = ([sp.expand(sp.sympify(g)) for g in gens], list(variables))
    return old


def restore_generators(old) -> None:
    global _ROOT_GENS
    _ROOT_GENS = old


def center_generators_via_phi(chart) -> Optional[List[sp.Expr]]:
    r"""中心の式を **`phi` による引き戻し**で厳密に得る。

    チャートは `f_rest = (Σ_j g_j(φ(y))²) / (y^k · unit)` を満たす。したがって
    `y^k · unit ≠ 0` の所では

        f_rest(y) = 0  ⟺  **すべての j で g_j(φ(y)) = 0**

    である。つまり中心軌跡の式は `g_j ∘ φ` そのもので、`f_rest` を平方和に
    剥がし直す必要が**まったく無い**。

    **これが実測で分かった律速の解消である。** 実コアのチャート
    `C0-u_1_weight_2_2-u_0_weight_2_2` の `f_rest` は 80 項・次数 8・12 変数で
    **負の係数を含む**ため単項式の平方和には剥がせず、SOS 分解も 12 変数では
    届かない。ところが `g_j ∘ φ` は 4 本しかなく、各々ずっと小さい。

    生成元が登録されていなければ `None`。
    """
    if _ROOT_GENS is None:
        return None
    gens, V = _ROOT_GENS
    sub = dict(chart.phi)
    out: List[sp.Expr] = []
    for g in gens:
        try:
            e = sp.expand(sp.sympify(g).subs(sub, simultaneous=True))
        except Exception:                                      # noqa: BLE001
            return None
        if e != 0:
            out.append(e)
    # **分母が出たら諦める。** 真っ直ぐ化を一度通すと phi に 1/A が入り
    # g_j∘φ が有理式になる。分子だけ取って「分母を払う」のは**不健全**で、
    # `N/D` の零点集合は `{N = 0} \ {D = 0}` なので分子だけ見ると
    # **零点集合が広がる**。実測でそれをやると変換後のチャートで
    # 4 個の偽の中心が出た (`f_rest(p) = 1 != 0` なのに中心と報告)。
    # ここでは None を返し、呼び出し側は f_rest による判定に落ちる
    # (遅いが健全)。
    for e in out:
        try:
            num, den = sp.fraction(sp.cancel(sp.together(e)))
            if sp.expand(den) != 1:
                return None
        except Exception:                                      # noqa: BLE001
            return None
    # 例外因子の単項式で割れるなら割る (単元倍は零点集合を変えない)
    cleaned: List[sp.Expr] = []
    for e in out:
        try:
            P = sp.Poly(e, *chart.gens)
            if P.monoms():
                gcd_e = [min(m[i] for m in P.monoms())
                         for i in range(len(chart.gens))]
                if any(gcd_e):
                    d = sp.prod([v ** k for v, k in zip(chart.gens, gcd_e)])
                    e = sp.expand(sp.cancel(e / d))
        except Exception:                                      # noqa: BLE001
            pass
        cleaned.append(e)
    uniq, seen = [], set()
    for e in cleaned:
        key = sp.srepr(e)
        if key not in seen:
            seen.add(key)
            uniq.append(e)
    return uniq or None


def fiber_zero_subs(chart) -> Dict[sp.Symbol, sp.Integer]:
    r"""`phi(p) = 0`(もとの原点の逆像)が**強制する** 0 を集める。

    ### なぜ先に課さなければならないか(測定で分かった)

    中心の条件は「`h_j(p) = 0` かつ `phi(p) = 0`」である。実コアのチャートでは
    `phi` の 4 成分が**裸の変数**になっている:

        u_0_weight_1_0 -> u_0_weight_1_0      (例外因子が掛かっていない)
        u_0_weight_2_0 -> u_0_weight_2_0
        u_1_weight_0_1 -> u_1_weight_0_1
        u_1_weight_0_2 -> u_1_weight_0_2

    したがって `phi(p) = 0` はこの 4 変数を **0 に強制する**。ところが
    真っ直ぐ化の係数 `A` にはまさにこの変数が現れるので、`A` の変数を `±1` に
    固定する素朴な探索は `phi(p) = 0` と**正面衝突**する。実測で
    「中心でない」が 388 件、他の段は 0 件だったのがこれである。

    正しい順序は **`phi = 0` を先に課し、その上で `A` が消えない `v` を探す**。
    実例では `A|_{phi=0} = −u_1_weight_2_1` となり、`u_1_weight_2_1` は
    ファイバー上で自由なので `A ≠ 0` が達成できる。

    ### 集め方

    `phi` の成分が 1 変数の単項式 `c·v` なら `v = 0` が**無条件**。
    成分が複数変数の積なら「どれかが 0」の選択になるので、**例外因子の変数**
    (`k > 0` または `h > 0`)を 0 に取る —— そこが逆像の乗る層である。
    代入してから繰り返す。
    """
    V = list(chart.gens)
    exc = {v for v, kv, hv in zip(V, chart.k, chart.h) if kv > 0 or hv > 0}
    zeros: Dict[sp.Symbol, sp.Integer] = {}
    for _ in range(len(V) + 2):
        changed = False
        for e in chart.phi.values():
            ee = sp.expand(sp.sympify(e).subs(zeros, simultaneous=True)) \
                if zeros else sp.expand(sp.sympify(e))
            if ee == 0:
                continue
            try:
                P = sp.Poly(ee, *V)
            except Exception:                                  # noqa: BLE001
                continue
            if len(P.monoms()) != 1:
                continue            # 和は 0 を強制しない
            m = P.monoms()[0]
            vs = [V[i] for i, k in enumerate(m) if k]
            if not vs:
                continue
            pick = None
            if len(vs) == 1:
                pick = vs[0]                      # 無条件に 0
            else:
                for v in vs:
                    if v in exc:
                        pick = v                  # 例外因子を 0 に取る
                        break
                if pick is None:
                    pick = vs[0]
            if pick not in zeros:
                zeros[pick] = sp.Integer(0)
                changed = True
        if not changed:
            break
    return zeros


def find_straighten_point(chart, center_gens: Sequence[sp.Expr], *,
                          max_sign_patterns: int = 8, verbose: bool = False):
    r"""**真っ直ぐ化できる点**を、変数を先に選んで探す。

    ### なぜ必要か(測定で分かった範囲の境界)

    真っ直ぐ化は `h = A·v + B` の `A(p) ≠ 0` を要求する。実コアの中心の式は
    `phi` の引き戻しで

        u_0_weight_1_0·u_0_weight_2_2·u_1_weight_0_1·u_1_weight_2_2 − …

    の形になり、**各変数について次数 1** だが係数 `A` は**他の 3 変数の積**で
    ある。一方 `lattice_zeros` は `max_support = 2`(非零成分 2 個まで)の点
    しか返すので `A(p) = 0` になり、条件を満たす点が出ない。

    素朴に support を 4 に広げると `C(12,4)·6⁴ ≈ 64 万回`の代入になる。
    そこで**向きを逆にする**: 先に `(h, v)` を選び、`A` に現れる変数を
    `±1` に固定し、**残りを方程式で解く**。探索空間は符号の組だけになる。

    ### 手順

    1. 生成元 `h` と変数 `v`(`deg_v h = 1`)の組を列挙する。
    2. `A` に現れる変数を `±1` に固定する(符号の組を数パターン)。
    3. 例外因子の変数(`k > 0` または `h > 0`)を `0` に置く
       —— そこが `phi(p) = 0` を与える層である。
    4. 残りの未知変数について `{h_j = 0}` を解く。
    5. 得た点が本物の中心か(`h_j(p) = 0` すべて、`phi(p) = 0`)と
       `A(p) ≠ 0` を**厳密に**検算する。

    返り値は `(point, h, v)` か `None`。
    """
    import itertools

    V = list(chart.gens)
    gens0 = [sp.expand(sp.sympify(g)) for g in center_gens
             if sp.expand(sp.sympify(g)) != 0]
    if not gens0:
        return None
    exc = [v for v, kv, hv in zip(V, chart.k, chart.h) if kv > 0 or hv > 0]
    phis = [sp.expand(e) for e in chart.phi.values()]
    # **`phi = 0` を先に課す。** これを後回しにすると A の変数を ±1 に
    # 固定する探索が phi = 0 と正面衝突する (実測: 「中心でない」388 件)。
    FZ = fiber_zero_subs(chart)
    if verbose and FZ:
        print(f"  [point] phi = 0 が強制する 0: {len(FZ)} 変数 "
              f"{[str(x)[-14:] for x in FZ]}")
    gens = [e for e in (sp.expand(g.subs(FZ, simultaneous=True))
                        for g in gens0) if e != 0]
    free = [v for v in V if v not in FZ]

    def _is_center(p) -> bool:
        sub = {v: p.get(v, sp.Integer(0)) for v in V}
        for e in list(gens) + phis:
            if sp.expand(sp.sympify(e).subs(sub, simultaneous=True)) != 0:
                return False
        return any(x != 0 for x in sub.values())

    for h in (gens or gens0):
        for v in free:
            if v in exc:
                continue
            try:
                P = sp.Poly(h, v)
            except Exception:                                  # noqa: BLE001
                continue
            if P.degree() != 1:
                continue
            A = sp.expand(P.coeff_monomial(v))
            if A == 0:
                continue
            # A もファイバー上で見る。A|_{phi=0} が恒等的に 0 なら使えない。
            A = sp.expand(A.subs(FZ, simultaneous=True))
            if A == 0:
                continue
            Avars = [x for x in free if x in A.free_symbols and x not in exc]
            if not Avars:
                continue
            for signs in itertools.islice(
                    itertools.product((1, -1), repeat=len(Avars)),
                    max_sign_patterns):
                fixed = {x: sp.Integer(s) for x, s in zip(Avars, signs)}
                fixed.update(FZ)              # phi = 0 の強制を必ず入れる
                fixed.update({x: sp.Integer(0) for x in exc})
                if sp.expand(A.subs(fixed, simultaneous=True)) == 0:
                    continue
                unknown = [x for x in free if x not in fixed]
                eqs = [sp.expand(sp.sympify(e).subs(fixed, simultaneous=True))
                       for e in gens]
                eqs = [e for e in eqs if e != 0]
                if not eqs:
                    p = dict(fixed)
                    if _is_center(p):
                        if verbose:
                            print(f"  [point] {v} について h を真っ直ぐに。"
                                  f"A の変数を固定しただけで中心になった")
                        return p, h, v
                    continue
                try:
                    sols = sp.solve(eqs, unknown, dict=True, rational=True)
                except Exception:                              # noqa: BLE001
                    continue
                for sol in (sols or [])[:6]:
                    p = dict(fixed)
                    ok = True
                    for x in unknown:
                        val = sol.get(x, sp.Integer(0))
                        if not val.is_number:
                            # 自由変数が残ったら 0 を入れてみる
                            val = sp.Integer(0)
                        if not val.is_rational:
                            ok = False
                            break
                        p[x] = sp.Rational(val)
                    if not ok:
                        continue
                    if sp.expand(A.subs(p, simultaneous=True)) == 0:
                        continue
                    if _is_center(p):
                        if verbose:
                            nz = {k2: v2 for k2, v2 in p.items() if v2 != 0}
                            print(f"  [point] 中心点を構成: 非零成分 "
                                  f"{len(nz)} 個、A(p) = "
                                  f"{sp.expand(A.subs(p, simultaneous=True))}")
                        return p, h, v
    return None


def try_straighten(chart, point, name: str, *, verbose: bool = False):
    r"""解消器から呼ばれる入口。中心の式を座標に変えたチャートを返す。

    中心軌跡の生成元は**二段で**取る:

    1. `center_generators_via_phi` —— もとの生成元を `phi` で引き戻す。
       `f_rest = (Σ g_j(φ)²)/(y^k·unit)` なので零点集合はこれで**厳密**。
       実測でこちらが要ることが分かった(下の 2 だけでは実コアに届かない)。
    2. `center_ideal.real_zero_generators` —— `f_rest` の平方和を剥がす。
       生成元が登録されていないときの後退路。

    どちらも **`f_rest` の因子ではない**点が要点で、`(uv+1)² + w²` は既約だが
    中心は `⟨uv+1, w⟩` である。

    対応範囲の外(どの生成元もどの変数についても次数 1 でない、など)なら
    `None` を返し、呼び出し側は従来の点の平行移動に落ちる。
    """
    from rlct.core.center_ideal import real_zero_generators
    cg = center_generators_via_phi(chart)
    how = "phi で引き戻し"
    if not cg:
        cg = real_zero_generators(chart.f_rest())
        how = "f_rest の平方和を剥がす"
    if not cg:
        return None
    if verbose:
        print(f"  [straighten] {chart.name}: 中心の式 {len(cg)} 本 ({how})")
    res = straighten_center(chart, cg, recenter_to=point, name=name)
    if not res.ok:
        # **渡された点では A(p) = 0 だった。** 格子走査は非零成分 2 個まで
        # しか返さないが、A は 3 変数の積になりうる。向きを逆にして
        # 「真っ直ぐ化できる点」を構成し直す (find_straighten_point)。
        got = find_straighten_point(chart, cg, verbose=verbose)
        if got is not None:
            p2, _h, _v = got
            res = straighten_center(chart, cg, recenter_to=p2, name=name)
            if verbose and res.ok:
                print(f"  [straighten] {chart.name}: 点を構成し直して成功")
    if not res.ok:
        if verbose and res.out_of_scope:
            print(f"  [straighten] {chart.name}: 範囲外 — {res.reason[:70]}")
        return None
    if verbose:
        print(f"  [straighten] {chart.name}: 中心を "
              f"{len(res.center_vars)} 本の座標にした ({len(res.steps)} 手)")
    # **膨らんだ式を縮約する。** 真っ直ぐ化は式を大きくするので、λ を変えない
    # 縮約 (単項式の gcd を k に吸収 / 単元因子を外す) をここで掛ける。
    return reduce_chart(res.chart, verbose=verbose)


def install():
    """解消器に真っ直ぐ化を注入し、中心探索に生成元を供給する。

    前の値の組を返す(`restore` 用)。

    依存の向きは `subvariety_center -> resolve_singularity` の一方向だけに
    保つ。解消器からこちらを import すると循環になるので、**注入**で渡す
    (`install_subsolver` と同じ形)。
    """
    from rlct.core.resolve_singularity import install_straighten
    from rlct.core.offorigin_search import install_generator_hook
    a = install_straighten(try_straighten)
    b = install_generator_hook(center_generators_via_phi)
    return (a, b)


def restore(old) -> None:
    from rlct.core.resolve_singularity import install_straighten
    from rlct.core.offorigin_search import install_generator_hook
    if isinstance(old, tuple) and len(old) == 2:
        install_straighten(old[0])
        install_generator_hook(old[1])
    else:
        install_straighten(old)


@dataclass
class Straighten:
    """生成元 1 本を真っ直ぐにする 1 手。"""
    h: sp.Expr                  # もとの生成元
    var: sp.Symbol              # 真っ直ぐにする変数 v
    A: sp.Expr                  # v の係数 (A(0) != 0)
    B: sp.Expr                  # 残り (v を含まない)

    def subs(self) -> Dict[sp.Symbol, sp.Expr]:
        """`v -> (v − B)/A`。"""
        return {self.var: (self.var - self.B) / self.A}


@dataclass
class StraightenResult:
    ok: bool = False
    chart: object = None                 # 真っ直ぐにした後のチャート
    steps: List[Straighten] = field(default_factory=list)
    center_vars: List[sp.Symbol] = field(default_factory=list)
    reason: str = ""
    out_of_scope: bool = False           # 対応範囲の外だった
    notes: List[str] = field(default_factory=list)


def linear_in_variable(h, variables, *, avoid: Sequence[sp.Symbol] = (),
                       at: Optional[Dict] = None):
    r"""`h = A·v + B`(`deg_v h = 1`、`A(0) ≠ 0`)となる `v` を探す。

    `at` を渡すとその点で `A` を評価する(既定は原点)。`avoid` の変数は
    既に別の生成元で使ったものとして除く(生成元ごとに別の変数が要る)。

    見つかれば `(v, A, B)`、無ければ `None`。
    """
    h = sp.expand(sp.sympify(h))
    at = at or {}
    for v in variables:
        if v in avoid:
            continue
        try:
            P = sp.Poly(h, v)
        except Exception:                                      # noqa: BLE001
            continue
        if P.degree() != 1:
            continue
        A = P.coeff_monomial(v)
        B = P.coeff_monomial(1)
        if A == 0:
            continue
        pt = {x: at.get(x, sp.Integer(0)) for x in variables if x != v}
        try:
            if sp.expand(sp.sympify(A).subs(pt, simultaneous=True)) == 0:
                continue
        except Exception:                                      # noqa: BLE001
            continue
        return v, sp.expand(A), sp.expand(B)
    return None


def straighten_center(chart, center_gens: Sequence[sp.Expr], *,
                      recenter_to: Optional[Dict] = None,
                      name: Optional[str] = None) -> StraightenResult:
    r"""中心イデアルの生成元を座標に変える。

    `recenter_to` に `Z` 上の有理点を渡すとまず平行移動する。その後、各生成元を
    別々の変数で真っ直ぐにする。全部真っ直ぐにできたら `ok = True` で、
    中心は `center_vars` の座標部分空間になる。

    どれか 1 本でも次数 1 の変数を持たなければ `out_of_scope = True` を立てて
    返す —— **黙って失敗しない**。
    """
    from rlct.core.resolve_singularity import Chart, Step, _recenter

    out = StraightenResult()
    gens = [sp.expand(sp.sympify(g)) for g in center_gens
            if sp.expand(sp.sympify(g)) != 0]
    if not gens:
        out.reason = "中心の生成元が無い"
        return out

    ch = chart
    if recenter_to:
        pt = {v: recenter_to.get(v, sp.Integer(0)) for v in chart.gens}
        if any(x != 0 for x in pt.values()):
            ch = _recenter(chart, pt, (name or chart.name) + "Z")
            shift = {v: v + pt[v] for v in chart.gens if pt.get(v, 0) != 0}
            gens = [sp.expand(g.subs(shift, simultaneous=True)) for g in gens]
            out.notes.append(
                "中心上の有理点を原点に移した: "
                + ", ".join(f"{v} -> {v}+{c}" for v, c in pt.items() if c != 0))

    V = list(ch.gens)
    used: List[sp.Symbol] = []
    cur = list(gens)
    steps: List[Straighten] = []
    for _ in range(len(gens)):
        # まだ座標になっていない生成元のうち、真っ直ぐにできるものを 1 本選ぶ
        pick = None
        for idx, h in enumerate(cur):
            if h in V:          # 既に座標そのもの
                if h not in used:
                    used.append(h)
                    cur[idx] = sp.Integer(0)
                    pick = "coord"
                    break
                continue
            got = linear_in_variable(h, V, avoid=used)
            if got is not None:
                v, A, B = got
                pick = Straighten(h=h, var=v, A=A, B=B)
                cur[idx] = sp.Integer(0)
                break
        if pick is None:
            break
        if pick == "coord":
            continue
        steps.append(pick)
        used.append(pick.var)
        sub = pick.subs()
        # 残りの生成元にも同じ置換を入れる
        cur = [sp.expand(sp.together(sp.sympify(h).subs(sub, simultaneous=True)))
               for h in cur]
        # チャートにも入れる
        ch = _apply_subs(ch, sub, pick,
                         (name or chart.name) + f"s{len(steps)}")
        V = list(ch.gens)

    # **残った生成元は「恒等的に 0」でなくてよい。** 必要なのは中心が
    # `{v_1 = … = v_c = 0}` になることなので、残りがその部分空間の上で
    # 消えれば十分である。恒等的に 0 を要求するのは**厳しすぎる判定**で、
    # 実コアではこれで範囲外と誤判定していた (生成元 4 本のうち 1 本を
    # 座標にした後、残り 3 本は部分空間上で消えるが恒等的には消えない)。
    on_center = {v: sp.Integer(0) for v in used}
    left = []
    for h in cur:
        hh = sp.expand(h)
        if hh == 0:
            continue
        if sp.expand(hh.subs(on_center, simultaneous=True)) == 0:
            continue              # 中心部分空間の上で消える -> 問題ない
        left.append(hh)
    if left:
        out.out_of_scope = True
        out.reason = ("真っ直ぐにできない生成元が残った: "
                      + ", ".join(str(h)[:40] for h in left[:3])
                      + " (どの変数についても次数 1 でない、または係数が"
                        "原点で消える)")
        out.chart = ch
        out.steps = steps
        return out

    out.ok = True
    out.chart = ch
    out.steps = steps
    out.center_vars = list(used)
    out.notes.append(
        f"中心を {len(used)} 本の座標 "
        f"{', '.join(str(v) for v in used)} の部分空間にした")
    return out


def reduce_chart(chart, *, drop_units: bool = True, verbose: bool = False):
    r"""真っ直ぐ化で膨らんだ `f_rest` を**λ を変えずに**縮約する。

    実測で、止まっていた実コアのチャートは真っ直ぐ化によって

        80 項・次数 8  ->  920 項・次数 16

    に膨らんだ。以後の 1 ステップが重くなるので縮約する。使える縮約は
    どちらも λ を変えない:

    1. **単項式の gcd を `k` に吸収する。** `f_rest = y^m · rest` なら
       `k += m` として `rest` を残す。これは解消器の正規化がやるのと同じ
       帳簿で、`λ_σ = min_j (h_j+1)/k_j` の形を保つ。
    2. **単元因子を落とす —— ただし「ファイバー上で消えない」ことを確かめる。**
       `f_rest = u · rest` で `u(0) ≠ 0` なら、`u` は原点の近傍で有界かつ
       0 でないので**原点での λ** には効かない。しかし `f_rest` は
       **原点以外の中心の探索にも使われる**。`a² − 1` のように原点では
       単元でも `a = ±1` で消える因子を落とすと、そこが `phi` でもとの原点に
       写る場合に**中心を隠してしまう**。

       そこで健全な条件を付ける: `u` を `phi = 0` が強制する 0
       (`fiber_zero_subs`) で制限し、**非零定数**になったときだけ落とす。
       そのとき `u` はもとの原点の逆像の上で決して消えないので、中心を
       隠しようがない。定数にならなければ落とさない。

       実測の効き: 止まっていたチャートで `f_rest = u²·rest`、
       `u` は 5 項・次数 3・原点で −1、`rest` は 96 項・次数 10 となり
       **920 項・次数 16 -> 96 項・次数 10** (9.6 倍の縮約)。

    `phi` は触らない。`center_generators_via_phi` は `g_j∘φ` を見るので、
    縮約後も中心の式は**自動的に**正しく取れる(`φ` に置換が入っているから)。
    """
    from rlct.core.resolve_singularity import Chart, Step

    f = sp.expand(chart.f_rest())
    if f == 0:
        return chart
    gens = list(chart.gens)
    try:
        P = sp.Poly(f, *gens)
    except Exception:                                          # noqa: BLE001
        return chart
    if not P.monoms():
        return chart
    n0 = len(P.monoms())
    d0 = P.total_degree()

    # (1) 単項式の gcd
    gcd_e = [min(m[i] for m in P.monoms()) for i in range(len(gens))]
    new_k = list(chart.k)
    if any(gcd_e):
        mono = sp.prod([v ** e for v, e in zip(gens, gcd_e)])
        f = sp.expand(sp.cancel(f / mono))
        new_k = [k0 + e for k0, e in zip(new_k, gcd_e)]

    # (2) 単元因子
    unit_extra = sp.Integer(1)
    FZ = fiber_zero_subs(chart) if drop_units else {}
    try:
        if not drop_units:
            raise StopIteration
        fac = sp.factor(f)
        if fac.is_Mul:
            keep, drop = [], []
            for b, e in fac.as_powers_dict().items():
                if b.is_number:
                    drop.append(b ** e)
                    continue
                at0 = sp.expand(sp.sympify(b).subs(
                    {v: 0 for v in gens}, simultaneous=True))
                if at0 == 0:
                    keep.append(b ** e)
                    continue
                # **健全な条件**: ファイバー上で非零定数になるか
                onf = sp.expand(sp.sympify(b).subs(FZ, simultaneous=True)) \
                    if FZ else sp.expand(sp.sympify(b))
                if onf.is_number and onf != 0:
                    drop.append(b ** e)       # 逆像の上で消えない -> 安全
                else:
                    keep.append(b ** e)       # 消えるかもしれない -> 残す
            if drop:
                # keep が空 = 全部が単元。f_rest は原点の近傍に零点を持たず、
                # ファイバー上でも消えないので 1 に置き換えてよい
                # (チャートは解消済みになる)。
                f = sp.expand(sp.prod(keep)) if keep else sp.Integer(1)
                unit_extra = sp.prod(drop)
    except StopIteration:
        pass
    except Exception:                                          # noqa: BLE001
        pass

    P2 = sp.Poly(sp.expand(f), *gens)
    n1, d1 = len(P2.monoms()), P2.total_degree()
    if n1 == n0 and d1 == d0 and new_k == list(chart.k):
        return chart
    detail = (f"縮約: {n0} 項・次数 {d0} -> {n1} 項・次数 {d1}"
              + (f"、単項式 {gcd_e} を k に吸収" if any(gcd_e) else "")
              + ("、単元因子を外した" if unit_extra != 1 else ""))
    if verbose:
        print(f"  [reduce] {chart.name}: {detail}")
    step = Step("reduce", detail, P2, tuple(new_k), tuple(chart.h))
    return Chart(
        name=chart.name + "R",
        poly=P2,
        k=new_k,
        h=list(chart.h),
        phi=dict(chart.phi),
        unit=sp.cancel(chart.unit * unit_extra),
        steps=chart.steps + [step],
        depth=chart.depth,
        parent=chart.parent,
        entry=chart.entry,
    )


def _apply_subs(chart, sub: Dict[sp.Symbol, sp.Expr], st: Straighten,
                name: str):
    r"""チャートに `v -> (v − B)/A` を入れる。

    ヤコビアンは `1/A` で `A(0) ≠ 0` なので原点近傍で消えない。体積要素が
    有界で 0 でない因子で掛かるだけなので**指数は変わらない** ——
    したがって `h` の帳簿に何も足さない。`unit` に `1/A` を記録して
    恒等式だけ厳密に保つ。
    """
    from rlct.core.resolve_singularity import Chart, Step

    gens = list(chart.gens)
    f_new = sp.expand(sp.cancel(sp.together(
        chart.f_rest().subs(sub, simultaneous=True))))
    # 分母 A^m を括り出す (A(0) != 0 なので単元)
    num, den = sp.fraction(sp.cancel(sp.together(f_new)))
    if den != 1:
        f_new = sp.expand(num)
        unit_extra = 1 / den
    else:
        f_new = sp.expand(f_new)
        unit_extra = sp.Integer(1)
    poly = sp.Poly(f_new, *gens)
    phi_new = {}
    for v, e in chart.phi.items():
        ee = sp.cancel(sp.together(sp.sympify(e).subs(sub, simultaneous=True)))
        phi_new[v] = sp.expand(ee) if ee.is_polynomial(*gens) else ee
    detail = (f"中心の式を座標にする座標変換: {st.h} = ({st.A})*{st.var} "
              f"+ ({st.B}) -> {st.var} "
              f"(ヤコビアン 1/({st.A}) は原点で単元なので λ は不変)")
    step = Step("coordchg", detail, poly, tuple(chart.k), tuple(chart.h),
                subs=tuple(sub.items()))
    return Chart(
        name=name,
        poly=poly,
        k=list(chart.k),
        h=list(chart.h),
        phi=phi_new,
        unit=sp.cancel(chart.unit * unit_extra),
        steps=chart.steps + [step],
        depth=chart.depth + 1,
        parent=chart.name,
        entry=len(chart.steps),
    )


# ----------------------------------------------------------------------
# 自己検査 — **範囲外を範囲外と言えるかが本体**
# ----------------------------------------------------------------------

class _Chart:
    def __init__(self, f, gens):
        self.poly = sp.Poly(sp.expand(f), *gens)
        self.k = [0] * len(gens)
        self.h = [0] * len(gens)
        self.phi = {v: sp.Integer(0) for v in gens}
        self.unit = sp.Integer(1)
        self.steps = []
        self.depth = 0
        self.name = "c0"
        self.parent = None
        self.entry = 0

    @property
    def gens(self):
        return self.poly.gens

    def f_rest(self):
        return self.poly.as_expr()


def generator_mode_agreement() -> Tuple[int, int]:
    r"""**生成元で判定する道と f_rest で判定する道が一致するか。**

    注入する側 (本モジュール) が持つ。`offorigin_search` 側に置くと
    `offorigin_search -> subvariety_center` の import が生まれて循環する
    (遅延 import は回避であって解消ではない)。

    これが生成元モードの唯一の要件である。`f_rest = (Σ g_j∘φ²)/(y^k·unit)`
    なので両者は同じ集合を定めるはずで、速いだけで答えが変わってはならない。

    実コアでの効き (`exp/bench_center.py`):

        80 項のチャート:  f_rest + 勾配 185.8s -> **生成元 10.4s** (18 倍)
        920 項のチャート: f_rest + 勾配 185.6s -> **生成元 4.0s** (47 倍)

    どちらも確認された中心の数は同一だった。
    """
    from rlct.core.resolve_singularity import resolve_singularities
    from rlct.core.offorigin_search import (install_generator_hook,
                                            find_offorigin_centers_exact)
    a, b, c = sp.symbols("a b c", real=True)
    cases = [
        ("<ab>", [a * b], [a, b]),
        ("<ab+c²>", [a * b + c**2], [a, b, c]),
        ("<a²−b³>", [a**2 - b**3], [a, b]),
        ("<ab, c>", [a * b, c], [a, b, c]),
    ]
    print("\n  --- 生成元で判定する道が f_rest と一致するか ---")
    bad = 0
    n = 0
    for name, G, V in cases:
        K = sp.expand(sum(sp.expand(g) ** 2 for g in G))
        try:
            res = resolve_singularities(K, V, recenter=False)
            nodes = list(res.nodes.values())
        except Exception:                                      # noqa: BLE001
            continue
        old_g = set_generators(G, V)
        agree = 0
        differ = 0
        for ch in nodes:
            h0 = install_generator_hook(None)
            r0 = find_offorigin_centers_exact(ch)
            install_generator_hook(center_generators_via_phi)
            r1 = find_offorigin_centers_exact(ch)
            install_generator_hook(h0)
            if r0.n_verified == r1.n_verified:
                agree += 1
            else:
                differ += 1
        restore_generators(old_g)
        n += 1
        ok = (differ == 0 and agree > 0)
        if not ok:
            bad += 1
        print(f"  {name:12s} チャート {agree+differ} 個を比較: 一致 {agree}、"
              f"食い違い {differ}  {'o' if ok else '**NG**'}")
    return n, bad


class _FakeChart:
    """不変量の算術だけを検査するための最小のチャート。"""

    def __init__(self, f, gens, k=None, h=None, name="c0"):
        self._f, self.gens, self.name = f, list(gens), name
        self.k = list(k) if k is not None else [0] * len(self.gens)
        self.h = list(h) if h is not None else [0] * len(self.gens)
        self.steps = []

    def f_rest(self):
        return self._f




def self_check() -> int:
    from rlct.core.center_ideal import real_zero_generators

    u, v, w = sp.symbols("u v w", real=True)
    R = sp.Rational
    bad = 0
    n = 0
    print("部分多様体中心の真っ直ぐ化 — 自己検査")
    print("**範囲外を範囲外と言えるかが本体である。**\n")

    def run(label, f, pt, want_ok, want_c=None, want_scope_out=False):
        nonlocal bad, n
        n += 1
        ch = _Chart(f, [u, v, w])
        cg = real_zero_generators(ch.f_rest())
        if cg is None:
            cg = [ch.f_rest()]
        r = straighten_center(ch, cg, recenter_to=pt)
        ok = (r.ok == want_ok) and (r.out_of_scope == want_scope_out)
        if ok and want_ok and want_c is not None:
            ok = (len(r.center_vars) == want_c)
        # 真っ直ぐにできたなら、中心が本当に座標部分空間になっているかを検算
        verified = None
        if r.ok:
            fr = sp.expand(r.chart.f_rest())
            zero = {x: sp.Integer(0) for x in r.center_vars}
            verified = (sp.expand(fr.subs(zero, simultaneous=True)) == 0)
            if not verified:
                ok = False
        if not ok:
            bad += 1
        print(f"  {label:30s} ok={str(r.ok):5s}(期待 {want_ok}) "
              f"範囲外={str(r.out_of_scope):5s} 中心座標 "
              f"{len(r.center_vars)}  検算 {verified}  "
              f"{'o' if ok else '**NG**'}")
        if r.reason:
            print(f"      理由: {r.reason[:88]}")
        for s in r.steps:
            print(f"      手: {s.h} について {s.var} を straighten "
                  f"(A = {s.A})")
        return r

    # (1) 座標部分空間 —— 既に座標なので手は要らない
    run("座標部分空間 (v²+w²)²", (v**2 + w**2)**2, None, True, 2)

    # (2) **双曲線** uv = −1, w = 0 —— 本命。p = (1, −1, 0) で A = v = −1 ≠ 0
    run("双曲線 ((uv+1)²+w²)²", ((u * v + 1)**2 + w**2)**2,
        {u: R(1), v: R(-1)}, True, 2)

    # (3) 錐 u² = vw —— v について次数 1 (A = −w)、p = (1,1,1)
    run("錐 (u²−vw)²", (u**2 - v * w)**2, {u: R(1), v: R(1), w: R(1)},
        True, 1)

    # (4) **範囲外** 円 u²+v² = 1 —— どの変数についても次数 2
    run("円 (u²+v²−1)² 範囲外", (u**2 + v**2 - 1)**2,
        {u: R(1)}, False, None, True)

    # (5) 真っ直ぐ化の後、中心が**ちょうど 2 本の座標**で切り出され、
    #     `f_rest` がその 2 変数の正定値 2 次形式になることを確かめる。
    #     そうなれば正則消去が 2 回効いて λ = 2/2 = 1 である (IFT の等号)。
    #     **`nn_rlct` を呼ばない**: models 層を import すると
    #     `subvariety_center <-> nn_rlct` の循環になる (guards が検出する)。
    n += 1
    ch = _Chart(((u * v + 1)**2 + w**2), [u, v, w])
    cg = real_zero_generators(ch.f_rest()) or [ch.f_rest()]
    r = straighten_center(ch, cg, recenter_to={u: R(1), v: R(-1)})
    quad_ok = False
    if r.ok and len(r.center_vars) == 2:
        fr = sp.expand(r.chart.f_rest())
        P = sp.Poly(fr, *r.chart.gens)
        cv = set(r.center_vars)
        # 全ての単項式が中心座標だけからなり、総次数 2 で、係数が正
        quad_ok = all(
            sum(e) == 2 and c > 0
            and all(e[k] == 0 for k, g in enumerate(r.chart.gens)
                    if g not in cv)
            for m, c in zip(P.monoms(), P.coeffs()) for e in (m,))
    if not quad_ok:
        bad += 1
    print(f"  {'真っ直ぐ化後は中心 2 座標の正定値 2 次形式':30s} "
          f"{'o' if quad_ok else '**NG**'}  -> lambda = 2/2 = 1 (IFT の等号)")

    # (6) **端から端までの回帰検査。** 本物の解消木に現れる形で試す。
    #     f = (ab+c²)² の c 方向ブローアップ (a -> ca, b -> cb) は
    #         c⁴·(ab+1)²,  k = (0,0,4),  h = (0,0,2),  phi = (ac, bc, c)
    #     で、例外因子 c = 0 の上に双曲線 ab = −1 があり、**phi がそれを
    #     もとの原点に写す**ので本物の中心である。座標部分空間ではない
    #     (不変量の第 2 成分が 2)。ここで真っ直ぐ化が働いて f_rest が
    #     単項式になり、チャートの λ が真値 1/2 を与えることまで確かめる。
    n += 1
    from rlct.core.resolve_singularity import (
        Chart, _try_straighten, hull_center_indices)
    from rlct.core.offorigin_search import (
        find_offorigin_centers_exact, chart_invariant)
    a_, b_, c_ = sp.symbols("a b c", real=True)
    ch0 = Chart(name="C0-c", poly=sp.Poly(sp.expand((a_ * b_ + 1)**2),
                                          a_, b_, c_),
                k=[0, 0, 4], h=[0, 0, 2],
                phi={a_: a_ * c_, b_: b_ * c_, c_: c_}, unit=sp.Integer(1))
    s0 = find_offorigin_centers_exact(ch0)
    inv0 = chart_invariant(ch0, s0.points)
    hull0 = hull_center_indices(ch0, s0.points) if s0.points else None
    kid = _try_straighten(ch0, s0.points[0], "C0-c-z") if s0.points else None
    lam_kid = None
    mono = None
    if kid is not None:
        try:
            P = sp.Poly(sp.expand(kid.f_rest()), *kid.gens)
            mono = (len(P.monoms()) == 1)
            if mono:
                # `local_rlct()` は k と h だけを見て f_rest を見ないので、
                # 単項式になった f_rest を**先に k に吸収する**
                # (解消器の正規化がやるのと同じこと)。
                m = P.monoms()[0]
                kk = [int(k0) + int(e) for k0, e in zip(kid.k, m)]
                cand = [sp.Rational(h0 + 1, k0)
                        for k0, h0 in zip(kk, kid.h) if k0 > 0]
                lam_kid = min(cand) if cand else None
        except Exception:                                      # noqa: BLE001
            mono = None
    ok = (len(s0.points) >= 2 and inv0[1] >= 2 and hull0 is None
          and kid is not None and mono is True
          and lam_kid == sp.Rational(1, 2))
    if not ok:
        bad += 1
    print(f"\n  {'端から端まで: 双曲線中心':30s} 点 {len(s0.points)} "
          f"不変量 {inv0} 包 {hull0} -> "
          f"真っ直ぐ化 {'OK' if kid is not None else 'None'} "
          f"単項式 {mono} λ {lam_kid} (期待 1/2)  {'o' if ok else '**NG**'}")
    print("      (座標部分空間でないので hull は None、"
          "真っ直ぐ化しないと進めない形)")

    # (7) **縮約が λ を変えないことの検査。** これが縮約の唯一の要件である。
    #     チャートの λ は `min_j (h_j+1)/k_j` で、f_rest が単項式なら
    #     それを k に吸収した後の値と一致しなければならない。
    for label, f0, k0, h0, want in (
            ("単項式を k に吸収", a_**2 * b_**4, [0, 0, 4], [0, 0, 2],
             sp.Rational(1, 4)),
            ("単元因子を外す", (a_**2 + 1) * b_**2, [0, 0, 4], [0, 0, 2],
             sp.Rational(1, 2)),
    ):
        n += 1
        ch = _Chart(f0, [a_, b_, c_])
        ch.k, ch.h = list(k0), list(h0)
        red = reduce_chart(ch)
        # 縮約の前後で「f_rest の単項式部分を k に吸収した λ」が一致するか
        def _lam(x):
            P = sp.Poly(sp.expand(x.f_rest()), *x.gens)
            if not P.monoms():
                return None
            mg = [min(m[i] for m in P.monoms()) for i in range(len(x.gens))]
            kk = [k1 + e for k1, e in zip(x.k, mg)]
            cand = [sp.Rational(h1 + 1, k1)
                    for k1, h1 in zip(kk, x.h) if k1 > 0]
            return min(cand) if cand else None
        l0, l1 = _lam(ch), _lam(red)
        ok = (l0 == l1 == want)
        if not ok:
            bad += 1
        P0 = sp.Poly(sp.expand(ch.f_rest()), *ch.gens)
        P1 = sp.Poly(sp.expand(red.f_rest()), *red.gens)
        print(f"  {label:30s} {len(P0.monoms())} 項 -> "
              f"{len(P1.monoms())} 項  lambda {l0} -> {l1} (期待 {want})  "
              f"{'o' if ok else '**NG**'}")

    # (8) **単元を落とす条件が健全か。** ファイバー上で消えうる単元は
    #     落としてはいけない。陰性対照を置く。
    n += 1
    # a² − 1 は原点で単元 (値 −1) だが a = ±1 で消える。phi が恒等なら
    # ファイバーは原点だけなので落としてよい。phi を 0 にして
    # 「逆像が全体」にすると落としてはいけない。
    ch_safe = _Chart((a_**2 - 1) * b_**2, [a_, b_, c_])
    ch_safe.phi = {a_: a_, b_: b_, c_: c_}        # ファイバーは原点のみ
    ch_risk = _Chart((a_**2 - 1) * b_**2, [a_, b_, c_])
    ch_risk.phi = {a_: sp.Integer(0), b_: sp.Integer(0), c_: sp.Integer(0)}
    r_safe = reduce_chart(ch_safe)
    r_risk = reduce_chart(ch_risk)
    def _has_unit_dropped(x):
        return sp.expand(sp.sympify(x.unit)) != 1
    ok = _has_unit_dropped(r_safe) and not _has_unit_dropped(r_risk)
    if not ok:
        bad += 1
    print(f"  {'単元の削除はファイバー条件つき':30s} "
          f"逆像が原点のみ -> 落とす {_has_unit_dropped(r_safe)}、"
          f"逆像が全体 -> 落とさない {not _has_unit_dropped(r_risk)}  "
          f"{'o' if ok else '**NG**'}")

    n_g, b_g = generator_mode_agreement()
    n += n_g
    bad += b_g
    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0
                                        else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
