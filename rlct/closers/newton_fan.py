r"""newton_fan.py — Newton 扇の細分(トーリック・チャート)による λ の**厳密値**

動機
----
`newton_cert.newton_exact()` は τ の LP 最適重み `w` 一つで

    in_w(K) − c·Q が平方和   ⟹   λ ≥ Σw/(2d) = τ   ⟹   λ = τ

を示すが、`in_w(K)` が `Q > 0` の点で消えると `c > 0` は原理的に無理で
`degenerate` を返して終わる。実物の (3,3,3) コアがまさにそれ(LP 最適重みが
退化部分空間 `L` を含む 12 変数で 0 になる)。

本モジュールは**その先**をやる。重み空間(錐)を細分し、各錐の
**トーリック・チャート**で引き戻しを単項式化する。

原理
----
錐 `σ` の光線 `r_1, …, r_n`(`n` = 変数の数)を行とする行列 `R` を取り、
単項式写像

    z_i = Π_j y_j^{R_{j,i}}          (det R ≠ 0)

で引き戻す。すると

    K(z(y)) = y^A · G(y),     A_j = min_{α ∈ mon(K)} ⟨r_j, α⟩

で、**`G(0) ≠ 0`(単元)ならこのチャートは解消済み**である。ヤコビアンは

    |det Dz/Dy| = |det R| · Π_j y_j^{(Σ_i R_{j,i}) − 1}

なので `h_j + 1 = Σ_i R_{j,i}`、したがってこのチャートの寄与は

    λ_σ = min_{j : A_j > 0} (Σ_i R_{j,i}) / A_j

(`A_j = 0` の方向は縮尺されないので `ε^0` しか寄与せず、min から除く)。
全チャートで解消できれば

    **λ = min_σ λ_σ**(厳密。上界でも下界でもある)

ここで重要な点が二つある。

- **単模性 (det R = ±1) は要らない。** `det R ≠ 0` なら写像は有限次
  (次数 `|det R|`)の被覆で、体積の**指数**は有限被覆で変わらない。
  ヤコビアンの単項式も `|det R|` 倍の定数しか違わない。
- 単元判定は「引き戻して `y^A` を括り出し `y = 0` を代入して非零か」だけで、
  **凸包も Gröbner も要らない**。`newton_nondegenerate` が面を全列挙して
  12 次元の凸包で詰まっていた問題が消える。

細分の進め方
------------
標準錐 `⟨e_1, …, e_n⟩`(= 恒等チャート、ブローアップなし)から始め、
解消できない錐を**その内部の光線で星状細分**する。星状細分は

    σ = ⟨r_1, …, r_n⟩  に内部光線 w を入れて
    σ_i = ⟨r_1, …, r̂_i, …, r_n, w⟩   (i = 1..n)

で、`σ` を覆う(`cover_check` で `det ≠ 0` と覆いの必要条件を検査する)。
入れる光線は

  1. τ の LP 最適重み(ここが効くことが多い)
  2. 失敗した錐の反例(`y^A` を括った後 `y=0` で消える方向)から作る光線

の順で選ぶ。深さと錐数に上限を置き、打ち切ったら `unknown` を返す
(「λ がその値でない」ではなく「示せなかった」)。

限界(明記)
------------
- 細分は有限回で止める。全チャートが解消できなければ λ は確定しない。
  その場合でも**解消できたチャートの最小は上界**として報告できる
  (各チャートは `{K ≤ ε}` の一部を覆うので、体積の下界 = λ の上界)。
  **下界は全チャートが揃って初めて出る。** 報告でこれを区別する。
- 12 次元で星状細分を繰り返すと錐が指数的に増える。`max_cones` で止める。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .newton_cert import tau_weights

__all__ = ["Cone", "ChartCert", "FanResult", "toric_chart",
           "subdivide_and_certify", "lambda_via_fan", "self_check",
           "ConeCert", "FanLower", "cone_sos_lower", "cone_sos_lower_best",
           "cone_sos_lower_linear"]


# ----------------------------------------------------------------------

@dataclass
class Cone:
    """重み空間の単体錐。光線 `rays`(n 本)の非負結合。"""

    rays: List[Tuple[int, ...]]
    depth: int = 0
    note: str = ""

    def matrix(self) -> sp.Matrix:
        return sp.Matrix([list(r) for r in self.rays])

    def interior(self) -> Tuple[int, ...]:
        """内部の点(光線の和)。"""
        n = len(self.rays[0])
        return tuple(sum(r[i] for r in self.rays) for i in range(n))

    def __repr__(self) -> str:
        return f"Cone(depth={self.depth}, {self.note})"


@dataclass
class ChartCert:
    cone: Cone
    resolved: bool          # G(0) != 0 (λ_σ は**上界**として健全)
    strict: bool = False    # 例外因子の上でも完備 (下界にも使える)
    lam: Optional[sp.Rational] = None
    A: Optional[Tuple[int, ...]] = None       # y^A の指数
    hp1: Optional[Tuple[int, ...]] = None     # h_j + 1 = Σ_i R_ji
    det: Optional[int] = None
    reason: str = ""
    bad_dirs: List[int] = field(default_factory=list)  # G(0)=0 を招く方向


@dataclass
class FanResult:
    tau: Optional[sp.Rational] = None
    lam: Optional[sp.Rational] = None       # 全チャート解消時の厳密値
    upper: Optional[sp.Rational] = None     # 解消したチャートの最小 (上界)
    exact: bool = False
    charts: List[ChartCert] = field(default_factory=list)
    status: str = ""                        # 'exact' | 'upper' | 'unknown'
    reason: str = ""
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        L = ["######## Newton 扇の細分 (トーリック・チャート) ########"]
        L.append(f"  τ (LP の上界) = {self.tau}")
        ok = [c for c in self.charts if c.resolved]
        L.append(f"  チャート {len(self.charts)} 個、解消できたもの {len(ok)} 個")
        for c in self.charts[:24]:
            if c.resolved:
                L.append(f"    [深さ {c.cone.depth}] λ = {c.lam}  "
                         f"A = {c.A}, h+1 = {c.hp1}, det = {c.det}"
                         f"  {c.cone.note}")
            else:
                L.append(f"    [深さ {c.cone.depth}] **未解消**: "
                         f"{c.reason[:56]}  {c.cone.note}")
        if len(self.charts) > 24:
            L.append(f"    ... 他 {len(self.charts)-24} 個")
        if self.status == "exact":
            L.append(f"  **λ = {self.lam} が確定**"
                     f"(全チャート解消、上界でも下界でもある)")
        elif self.status == "upper":
            L.append(f"  **上界 λ ≤ {self.upper}**(未解消のチャートがあるので"
                     f"下界は出ない)")
        else:
            L.append(f"  **unknown**: {self.reason}")
        for n in self.notes:
            L.append(f"  - {n}")
        return "\n".join(L)


# ----------------------------------------------------------------------
# トーリック・チャート
# ----------------------------------------------------------------------

def _pullback(K: sp.Expr, variables, R: sp.Matrix, ys) -> sp.Expr:
    """z_i = Π_j y_j^{R_ji} を代入する。"""
    sub = {}
    n = len(variables)
    for i, v in enumerate(variables):
        e = sp.Integer(1)
        for j in range(R.rows):
            p = int(R[j, i])
            if p:
                e *= ys[j] ** p
        sub[v] = e
    return sp.expand(K.subs(sub, simultaneous=True))


def _positive_on_octant(G: sp.Expr, ys, *, max_basis: int = 80,
                        sos_timeout: Optional[float] = 60.0) -> bool:
    r"""`G > 0` が閉象限 `[0,∞)^m` 全体で成り立つことを厳密に示す。

    `y_i ≥ 0 ⟺ y_i = u_i²` を使うと象限上の正値性が `R^m` 全体の正値性に
    なり、素朴な SOS が使える:

        G(u²) − c が平方和 (c > 0 の有理数)   ⟹   G > 0 on [0,∞)^m

    失敗は「G が象限で 0 になる」の証明ではない(SOS は十分条件)。
    呼び出し側は失敗を**厳密性を主張しない**側に倒す。
    """
    from .sos_cert import sos_minorant
    # 速い十分条件: 係数が全て非負で定数項が正なら、y ≥ 0 で明らかに正。
    # これで実際のチャートのほとんどが即決し、SOS を呼ばずに済む。
    try:
        P = sp.Poly(sp.expand(G), *ys)
        coeffs = [sp.Rational(c) for c in P.coeffs()]
        const = sp.Rational(sp.expand(G).subs({y: 0 for y in ys}))
        if all(c >= 0 for c in coeffs) and const > 0:
            return True
        if all(c <= 0 for c in coeffs) and const < 0:
            return False          # 象限で負 (正とは示せない)
    except Exception:                                          # noqa: BLE001
        pass
    us = sp.symbols(f"u0:{len(ys)}", real=True)
    H = sp.expand(G.subs({y: u ** 2 for y, u in zip(ys, us)},
                         simultaneous=True))
    if H.is_number:
        return bool(sp.Rational(H) > 0)
    r = sos_minorant(H, list(us), sp.Integer(1),
                     max_basis=max_basis, timeout=sos_timeout)
    return bool(r.ok)


def toric_chart(K: sp.Expr, variables, cone: Cone, *,
                max_terms: int = 200000, strict: bool = True) -> ChartCert:
    r"""錐 `σ` のトーリック・チャートで `K` が単項式化するかを判定する。

    `K(z(y)) = y^A · G(y)` と書く。`λ_σ = min_{A_j > 0} (Σ_i R_{j,i}) / A_j`。

    **判定の強さが二段ある(ここを間違えると不健全になる)。**

    - `G(0) ≠ 0`: このチャートの**原点近傍**で `K ≍ y^A` なので、
      `λ_σ` は λ の**上界**として健全(領域を一つ示したことになる)。
    - `strict`: さらに各 `j`(`A_j > 0`)について `G|_{y_j = 0}` が
      **閉象限で零点を持たない**ことを要求する。これが通れば例外因子の
      上で単項式化が完備で、`λ_σ` は下界側にも使える。

    `G(0) ≠ 0` だけで「厳密」と言うと**不健全**である。実測した反例:
    `gens = [a+b]`(真値 λ = 1/2、τ = 1)では、錐 `⟨e_1,(1,1)⟩` で
    `G = (y_0 − 1)²` となり `G(0) = 1 ≠ 0` だが `y_0 = 1, y_1 = 0` は
    **原点に写る**点で `G` が消える。その点での局所指数は 1/2 で、
    `G(0) ≠ 0` だけを見ると 1 を「確定」と誤って報告してしまう。
    """
    variables = list(variables)
    n = len(variables)
    R = cone.matrix()
    if R.rows != n or R.cols != n:
        return ChartCert(cone, False, reason=f"光線が {R.rows} 本 (n = {n} 本必要)")
    det = R.det()
    if det == 0:
        return ChartCert(cone, False, reason="det R = 0 (単体錐でない)")
    ys = sp.symbols(f"y0:{n}", positive=True)
    F = _pullback(K, variables, R, ys)
    if F == 0:
        return ChartCert(cone, False, det=int(det), reason="引き戻しが 0")
    nt = len(sp.Add.make_args(F))
    if nt > max_terms:
        return ChartCert(cone, False, det=int(det),
                         reason=f"引き戻しが {nt} 項 (上限 {max_terms})")
    P = sp.Poly(F, *ys)
    monoms = P.monoms()
    A = tuple(min(m[j] for m in monoms) for j in range(n))
    # y^A を括り出す
    G = sp.expand(F / sp.prod([ys[j] ** A[j] for j in range(n)]))
    G0 = sp.expand(G.subs({y: 0 for y in ys}))
    hp1 = tuple(int(sum(R[j, i] for i in range(n))) for j in range(n))
    if G0 == 0:
        # どの方向が原因かを報告する (G が y_j で割れる方向はもう無いので、
        # G(0) = 0 は「定数項が無い」= すべての単項式が何かの y_j を含む)
        PG = sp.Poly(G, *ys)
        bad = [j for j in range(n)
               if all(m[j] > 0 for m in PG.monoms())]
        return ChartCert(cone, False, A=A, hp1=hp1, det=int(det),
                         bad_dirs=bad,
                         reason="G(0) = 0 (単元でない)。細分が必要")
    cand = [sp.Rational(hp1[j], A[j]) for j in range(n) if A[j] > 0]
    if not cand:
        return ChartCert(cone, False, A=A, hp1=hp1, det=int(det),
                         reason="A が全て 0 (K が原点で消えていない)")
    lam = min(cand)
    # ここまでで λ_σ は**上界**として健全。下界に使うには例外因子の上でも
    # 単項式化が完備である必要がある。
    strict_ok, why = True, "y^A × 単元 (原点のみ)"
    if strict:
        for j in range(n):
            if A[j] <= 0:
                continue
            rest = [ys[t] for t in range(n) if t != j]
            Gj = sp.expand(G.subs({ys[j]: 0}))
            if Gj == 0:
                strict_ok, why = False, f"G|_{{y{j}=0}} = 0"
                break
            if not rest:
                if sp.Rational(Gj) <= 0:
                    strict_ok, why = False, f"G|_{{y{j}=0}} ≤ 0"
                    break
                continue
            if not _positive_on_octant(Gj, rest):
                strict_ok = False
                why = (f"G|_{{y{j}=0}} が閉象限で正と示せません"
                       f" (原点以外の中心が残っている可能性)")
                break
        if strict_ok:
            why = "y^A × 単元 (例外因子の上でも完備)"
    return ChartCert(cone, True, lam=lam, A=A, hp1=hp1, det=int(det),
                     strict=strict_ok, reason=why)


# ----------------------------------------------------------------------
# 星状細分
# ----------------------------------------------------------------------

def _primitive(v: Sequence[sp.Rational]) -> Tuple[int, ...]:
    """有理ベクトルを原始整数ベクトルにする(方向は不変)。"""
    rs = [sp.Rational(x) for x in v]
    den = 1
    for r in rs:
        den = sp.ilcm(den, r.q)
    ints = [int(r * den) for r in rs]
    g = 0
    for x in ints:
        g = sp.igcd(g, abs(x))
    if g > 1:
        ints = [x // g for x in ints]
    return tuple(ints)


def star_subdivide(cone: Cone, w: Tuple[int, ...], *,
                   note: str = "") -> List[Cone]:
    """錐 `σ = ⟨r_1..r_n⟩` を内部光線 `w` で星状細分する。

    `σ_i = ⟨r_1, …, r̂_i, …, r_n, w⟩`(i = 1..n)。`σ` を覆う。
    `det = 0` になる面(`w` がその面上にある)は捨てる。
    """
    out = []
    n = len(cone.rays)
    for i in range(n):
        rays = [r for k, r in enumerate(cone.rays) if k != i] + [w]
        c = Cone(rays=rays, depth=cone.depth + 1,
                 note=(note or f"star@{w}") + f" /{i}")
        if c.matrix().det() != 0:
            out.append(c)
    return out


def tie_rays(cone: Cone, monoms: Sequence[Tuple[int, ...]], *,
             max_pairs: int = 400) -> List[Tuple[int, ...]]:
    r"""「2 つの単項式が釣り合う壁」と錐の辺の交点を光線として集める。

    `α, β` を `K` の単項式、`δ = α − β` とすると壁は `⟨w, δ⟩ = 0`。
    錐の光線で `s_i = ⟨r_i, δ⟩` の符号が変わるとき、その壁は錐を切る。
    辺 `[r_i, r_j]`(`s_i > 0 > s_j`)との交点は

        w = (−s_j)·r_i + s_i·r_j      (係数はどちらも正なので錐の内部)

    これが Newton 扇の壁そのもので、ここで星状細分すると**扇が進む**。
    重心で細分すると `(1,1,2) → (1,2,3) → (1,3,4) → …` と漂流して
    終わらない(実測で確認した)。
    """
    rays = cone.rays
    n = len(rays)
    out: List[Tuple[int, ...]] = []
    seen = {tuple(r) for r in rays}
    pairs = 0
    for ai in range(len(monoms)):
        for bi in range(ai + 1, len(monoms)):
            pairs += 1
            if pairs > max_pairs:
                return out
            delta = [monoms[ai][k] - monoms[bi][k]
                     for k in range(len(monoms[ai]))]
            if not any(delta):
                continue
            s = [sum(r[k] * delta[k] for k in range(len(delta)))
                 for r in rays]
            pos = [i for i in range(n) if s[i] > 0]
            neg = [i for i in range(n) if s[i] < 0]
            if not pos or not neg:
                continue
            for i in pos:
                for j in neg:
                    w = _primitive([(-s[j]) * rays[i][k] + s[i] * rays[j][k]
                                    for k in range(len(delta))])
                    if w in seen or not any(w):
                        continue
                    seen.add(w)
                    out.append(w)
    return out


def cover_check(kids: List[Cone], parent: Cone, w) -> Tuple[bool, str]:
    """星状細分の健全性の検査。

    (1) 各子錐は親の光線のうち n−1 本 + w を持つ
    (2) w は親の錐の**内部**にある(非負結合で表せ、係数が全て正)
    どちらも破れたら覆いが保証されないので細分を使わない。
    """
    M = parent.matrix().T                     # 列が光線
    try:
        sol = M.solve(sp.Matrix(list(w)))
    except Exception:                                          # noqa: BLE001
        return False, "w を親の光線の結合で表せません"
    if any(x < 0 for x in sol):
        return False, f"w が親の錐の外 (係数 {list(sol)})"
    pr = {tuple(r) for r in parent.rays}
    for c in kids:
        kr = {tuple(r) for r in c.rays}
        if tuple(w) not in kr:
            return False, "子錐に w が入っていません"
        if len(kr & pr) != len(parent.rays) - 1:
            return False, "子錐が親の光線を n−1 本持っていません"
    return True, ""


# ----------------------------------------------------------------------
# 本体
# ----------------------------------------------------------------------

def subdivide_and_certify(gens, variables, *, max_depth: int = 4,
                          max_cones: int = 64, max_terms: int = 200000,
                          strict: bool = True, all_octants: bool = False,
                          verbose: bool = False) -> FanResult:
    r"""標準錐から始めて、解消できない錐を星状細分しながら λ を決める。

    全チャートが解消できれば `λ = min_σ λ_σ` が**厳密**に出る。
    """
    variables = list(variables)
    n = len(variables)
    K = sp.expand(sum(sp.expand(g) ** 2 for g in gens))
    out = FanResult()
    if K == 0:
        out.status, out.reason = "unknown", "K = 0"
        return out
    tau, w0, _d0 = tau_weights(gens, variables, verbose=False)
    out.tau = tau
    w_lp = _primitive([w0[v] for v in variables]) if tau is not sp.oo else None
    # 壁を作るのに使う単項式。K の support を使う (生成元より細かい壁も拾う)
    K_monoms = [tuple(int(e) for e in m)
                for m in sp.Poly(K, *variables).monoms()]

    root = Cone(rays=[tuple(1 if j == i else 0 for j in range(n))
                      for i in range(n)], depth=0, note="標準錐")
    stack: List[Cone] = [root]
    charts: List[ChartCert] = []
    n_done = 0
    while stack:
        if n_done >= max_cones:
            out.notes.append(f"チャート数の上限 {max_cones} に達しました")
            break
        cone = stack.pop()
        n_done += 1
        cert = toric_chart(K, variables, cone, max_terms=max_terms,
                           strict=strict)
        if verbose:
            print(f"  [深さ {cone.depth}] {cone.note}: "
                  + (f"λ = {cert.lam}" if cert.resolved
                     else f"未解消 ({cert.reason[:36]})"))
        if cert.resolved:
            charts.append(cert)
            continue
        if cone.depth >= max_depth or cert.det is None:
            charts.append(cert)
            continue
        # 細分に入れる光線を選ぶ。**壁 (tie 超平面) が第一候補**で、
        # 重心は最後の手段(重心だと扇が進まず漂流する)。
        cands: List[Tuple[int, ...]] = []
        cands.extend(tie_rays(cone, K_monoms))
        if w_lp is not None:
            M = cone.matrix().T
            try:
                sol = M.solve(sp.Matrix(list(w_lp)))
                if all(x >= 0 for x in sol) and any(x > 0 for x in sol):
                    cands.append(w_lp)
            except Exception:                                  # noqa: BLE001
                pass
        cands.append(_primitive(cone.interior()))              # 重心 (最後)
        chosen, kids = None, []
        for w in cands:
            k = star_subdivide(cone, w)
            good, why = cover_check(k, cone, w)
            if k and good:
                chosen, kids = w, k
                break
        if chosen is None:
            charts.append(cert)
            out.notes.append(f"細分できませんでした ({cone.note})")
            continue
        for c in kids:
            c.note = f"{cone.note} -> star@{chosen}"
        stack.extend(kids)
    out.charts = charts
    ok = [c for c in charts if c.resolved]
    bad = [c for c in charts if not c.resolved]
    loose = [c for c in charts if c.resolved and not c.strict]
    if ok:
        out.upper = min(c.lam for c in ok)
    if not ok:
        out.status, out.reason = "unknown", "チャートが一つもありません"
        return out
    if bad:
        out.status = "upper"
        out.reason = (f"{len(bad)}/{len(charts)} 個のチャートが未解消。"
                      " 下界は全チャートが揃って初めて出ます")
        out.notes.append(f"解消できたチャートの最小 {out.upper} は"
                         f"**上界**として健全(τ = {out.tau} と比較)")
        return out
    if loose:
        out.status = "upper"
        out.reason = (f"{len(loose)}/{len(charts)} 個のチャートで"
                      " 例外因子の上の完備性が示せませんでした"
                      " (原点以外の中心が残っている)")
        out.notes.append("**上界としては健全**。下界にするには原点以外の"
                         "中心での再帰 (recenter) が必要")
        return out
    if not all_octants:
        out.status = "upper"
        out.reason = ("正の象限しか覆っていません。実 RLCT には符号の"
                      " 組み合わせが効くので下界は出ません")
        out.notes.append("all_octants=True にすると 2^n 象限を回ります"
                         " (n が小さいときだけ現実的)")
        return out
    out.lam = out.upper
    out.exact, out.status = True, "exact"
    return out


# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    """真値既知の例。**厳密と言ってよい場合だけ厳密と言えるか**が本体。

    `gens=[a+b]` は τ = 1 だが真値 λ = 1/2。`G(0) != 0` だけを見ていた
    初版はここで 1 を「確定」と誤報した。この例が回帰検査の本体である。
    """
    a, b, c_ = sp.symbols("a b c", real=True)
    cases = [
        # (名前, gens, 変数, 真の λ, 厳密と言ってよいか)
        ("<a, b>", [a, b], [a, b], sp.Integer(1), True),
        ("<a²+b²>", [a**2 + b**2], [a, b], sp.Rational(1, 2), True),
        ("<ab> (交差)", [a * b], [a, b], sp.Rational(1, 2), True),
        ("<a², b⁴>", [a**2, b**4], [a, b], sp.Rational(3, 8), True),
        ("<ab, c>", [a * b, c_], [a, b, c_], sp.Integer(1), True),
        # 原点以外の中心が残る: 上界だけ出せばよい (厳密と言ってはいけない)
        ("<a+b> (**反例**)", [a + b], [a, b], sp.Rational(1, 2), False),
        ("<a²−b²>", [a**2 - b**2], [a, b], sp.Rational(1, 2), False),
        ("<a²−b³> (cusp)", [a**2 - b**3], [a, b], sp.Rational(5, 12), False),
        ("<a³−b⁴>", [a**3 - b**4], [a, b], sp.Rational(7, 24), False),
        ("<a²+b²+c²>", [a**2 + b**2 + c_**2], [a, b, c_],
         sp.Rational(3, 4), True),
    ]
    bad = 0
    for name, gens, vs, truth, want_exact in cases:
        r, _per = lambda_via_fan(gens, vs, max_depth=5, max_cones=64)
        ok = True
        # (1) 上界は健全でなければならない: upper >= truth
        if r.upper is None or sp.Rational(r.upper) < truth:
            ok = False
        # (2) 厳密と言うなら真値と一致しなければならない
        if r.status == "exact" and sp.Rational(r.lam) != truth:
            ok = False
        # (3) 厳密と言ってよい例では厳密と言えること
        if want_exact and r.status != "exact":
            ok = False
        # (4) 厳密と言ってはいけない例で厳密と言わないこと
        if (not want_exact) and r.status == "exact":
            ok = False
        if not ok:
            bad += 1
        mark = "o" if ok else "**NG**"
        got = (f"λ = {r.lam} 確定" if r.status == "exact"
               else f"上界 {r.upper} のみ")
        print(f"  {name:22s} τ = {str(r.tau):>6s} 真値 {str(truth):>5s} "
              f"{mark:6s} {got}")
    nlow, bad_low = _cone_lower_self_check(cases)
    bad += bad_low
    tot = len(cases) + nlow
    print(f"\n自己検査: {tot-bad}/{tot} "
          + ("通過" if bad == 0 else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


def _cone_lower_self_check(cases) -> Tuple[int, int]:
    r"""`cone_sos_lower_best` の検査。**健全性が本体**である。

    下界なので検査すべきは「真値を超えないこと」。超えたら不健全で、
    値が弱いだけなら正しい(弱い下界は正しい下界である)。

    `<a+b>` は τ = 1、真値 1/2 で**単一重みでは退化**する例。深さ 0 では
    証明できず深さ 1 で初めて 1/2 が出るので、**細分が効いていることの
    回帰検査**になっている。
    """
    print("\n  --- 錐ごとの SOS 下界 (cone_sos_lower_best) ---")
    bad = 0
    n = 0
    hit = 0
    for name, gens, vs, truth, _we in cases:
        r = cone_sos_lower_best(gens, vs, depths=(0, 1, 2))
        n += 1
        unsound = r.lower is not None and sp.Rational(r.lower) > truth
        if unsound:
            bad += 1
        if r.lower is not None and sp.Rational(r.lower) == truth:
            hit += 1
        print(f"  {name:22s} 下界 {str(r.lower):>6s} 真値 {str(truth):>5s} "
              f"錐 {r.n_cones:>2} {'**不健全**' if unsound else 'o'}")
    # **細分が効いていることの検査。** 0 件を合格扱いにしないため、
    # 深さ 0 で出ず深さ 1 で出る例が実在することを確かめる。
    a, b = sp.symbols("a b", real=True)
    d0 = cone_sos_lower([a + b], [a, b], max_depth=0)
    d1 = cone_sos_lower([a + b], [a, b], max_depth=1)
    n += 1
    ok = (d0.lower is None and d1.lower == sp.Rational(1, 2))
    if not ok:
        bad += 1
    print(f"  {'<a+b> 細分が救う':22s} 深さ0 {str(d0.lower):>6s} -> "
          f"深さ1 {str(d1.lower):>6s} {'o' if ok else '**NG**'}")
    print(f"  ({n} 件を調べ、真値に一致 {hit} 件、不健全 {bad} 件)")
    return n, bad




# ----------------------------------------------------------------------
# 符号の象限をまたぐ入口
# ----------------------------------------------------------------------

def lambda_via_fan(gens, variables, *, max_depth: int = 4,
                   max_cones: int = 64, max_terms: int = 200000,
                   max_sign_vars: int = 8, verbose: bool = False):
    r"""2^n 個の符号象限すべてでトーリック細分を行い、λ を決める。

    トーリック単項式写像は `y ≥ 0` なので**正の象限しか覆わない**。実 RLCT では
    零点集合が座標超平面の外にありうるので、各象限 `ε ∈ {±1}^n` について
    変数を `z_i → ε_i z_i`(λ 不変な線形変換)で振り、それぞれの正象限を見る。
    体積は象限ごとの和なので

        λ = min_ε λ(ε)

    **上界だけなら象限を全部見る必要はない**(各チャートは実際の領域なので、
    見た分だけで上界は健全)。**下界には全象限が必要。**

    Returns (FanResult, 象限ごとの結果の辞書)
    """
    variables = list(variables)
    n = len(variables)
    if n > max_sign_vars:
        r = subdivide_and_certify(gens, variables, max_depth=max_depth,
                                  max_cones=max_cones, max_terms=max_terms,
                                  all_octants=False, verbose=verbose)
        r.notes.append(f"変数 {n} 本 > max_sign_vars={max_sign_vars} なので"
                       f" 2^n 象限は回していません。**上界のみ**")
        return r, {}
    best: Optional[FanResult] = None
    per: Dict[Tuple[int, ...], FanResult] = {}
    all_exact = True
    seen_K = set()
    for bits in range(1 << n):
        eps = tuple(1 if not (bits >> i) & 1 else -1 for i in range(n))
        sub = {v: eps[i] * v for i, v in enumerate(variables)}
        g2 = [sp.expand(sp.sympify(g).subs(sub, simultaneous=True))
              for g in gens]
        key = sp.srepr(sp.expand(sum(x ** 2 for x in g2)))
        if key in seen_K:
            continue                      # 同じ K になる象限は一度だけ
        seen_K.add(key)
        r = subdivide_and_certify(g2, variables, max_depth=max_depth,
                                  max_cones=max_cones, max_terms=max_terms,
                                  all_octants=True, verbose=verbose)
        per[eps] = r
        if r.status != "exact":
            all_exact = False
        if r.upper is not None and (best is None or best.upper is None
                                    or r.upper < best.upper):
            best = r
    if best is None:
        out = FanResult(status="unknown", reason="象限が一つも解けませんでした")
        return out, per
    out = FanResult(tau=best.tau, upper=min(r.upper for r in per.values()
                                            if r.upper is not None),
                    charts=best.charts)
    out.notes.append(f"象限 {len(per)} 個(符号の重複を除いた数)を回りました")
    if all_exact:
        out.lam, out.exact, out.status = out.upper, True, "exact"
    else:
        out.status = "upper"
        nb = [e for e, r in per.items() if r.status != "exact"]
        out.reason = (f"{len(nb)}/{len(per)} 象限で厳密性が示せませんでした"
                      f" -> **上界のみ**")
        for e in nb[:4]:
            out.notes.append(f"象限 {e}: {per[e].reason[:60]}")
    return out, per


# ----------------------------------------------------------------------
# 各錐ごとの SOS 証明書 — **下界**を錐ごとに積み上げる
# ----------------------------------------------------------------------

@dataclass
class ConeCert:
    """1 つの錐での下界の証明書。"""
    cone: Cone
    w: Tuple[int, ...]
    lam_Q: Optional[sp.Rational] = None   # λ(Q_σ) = Σ 1/k_i
    ok: bool = False                      # SOS が通ったか
    c: Optional[sp.Rational] = None
    ks: Tuple[int, ...] = ()
    reason: str = ""


@dataclass
class FanLower:
    """錐ごとの証明書から出る λ の下界。"""
    lower: Optional[sp.Rational] = None
    n_cones: int = 0            # **調べた錐の数。0 件は合格ではない**
    n_ok: int = 0               # 証明書が通った錐の数
    covered: bool = False       # 錐が近傍を覆っているか
    certs: List[ConeCert] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _cone_interior_weight(cone: Cone) -> Tuple[int, ...]:
    """錐の内部の重み。光線の和(重心方向)を原始ベクトルにする。"""
    n = len(cone.rays[0])
    s = [sum(r[i] for r in cone.rays) for i in range(n)]
    return _primitive([sp.Integer(x) for x in s])


def cone_sos_lower(gens, variables, *, max_depth: int = 3,
                   max_cones: int = 32, max_basis: int = 120,
                   verbose: bool = False, sos_timeout: Optional[float] = 60.0) -> FanLower:
    r"""錐ごとに SOS 証明書を当てて λ の**下界**を積み上げる。

    `claude/lambda-lower-bounds.md` §6 の「次の一手」の実装である。

    ### 原理

    錐 `σ` の内部の重み `w`、`d = min_{α ∈ mon(K)} ⟨w, α⟩`、`k_i = 2d/w_i` に
    対し `Q_σ = Σ_{w_i > 0} z_i^{k_i}` と置くと `λ(Q_σ) = Σ_i 1/k_i`。

        in_w(K) − c·Q_σ が SOS   (c > 0 の有理数)
          ⟹ 錐 σ の領域で K ≥ (c/2)·Q_σ (原点近傍)
          ⟹ Vol({K ≤ ε} ∩ region_σ) ≤ Vol{Q_σ ≤ 2ε/c} ≍ ε^{λ(Q_σ)}

    錐が近傍を**覆っている**なら有限和なので

        Vol{K ≤ ε} ≤ Σ_σ C ε^{λ(Q_σ)} ≍ ε^{min_σ λ(Q_σ)}
          ⟹ **λ ≥ min_σ λ(Q_σ)**

    ### 単一の重みとの違い

    `newton_cert.newton_exact` は τ 最適な**一つの**重みでしか証明できず、
    実コアでは `degenerate`(反例つき)だった。錐ごとなら退化方向を別の錐に
    分離できる可能性がある —— それが細分の狙いである。

    ### 健全性の注意

    **一つでも証明できない錐があれば下界は出ない。** 覆いの一部が欠けると
    そこでの体積が押さえられないからである。`n_ok < n_cones` のとき
    `lower` は `None` を返す。`n_cones` を必ず報告するのは、**0 件の検査を
    合格扱いにしない**ためである。
    """
    from rlct.closers.sos_cert import sos_minorant
    from rlct.closers.newton_cert import initial_form

    variables = list(variables)
    n = len(variables)
    K = sp.expand(sum(sp.expand(g) ** 2 for g in gens))
    out = FanLower()
    if K == 0:
        out.notes.append("K = 0")
        return out
    K_monoms = [tuple(int(e) for e in m)
                for m in sp.Poly(K, *variables).monoms()]

    # 標準錐から始めて、SOS が通らない錐を壁で細分する
    root = Cone(rays=[tuple(1 if j == i else 0 for j in range(n))
                      for i in range(n)], depth=0, note="標準錐")
    stack: List[Cone] = [root]
    leaves: List[Cone] = []
    while stack and len(leaves) + len(stack) <= max_cones:
        cone = stack.pop()
        w = _cone_interior_weight(cone)
        if cone.depth >= max_depth:
            leaves.append(cone)
            continue
        # 壁があるなら細分してから判定する (壁の上では初期形式が退化しやすい)
        rays = tie_rays(cone, K_monoms)
        if not rays:
            leaves.append(cone)
            continue
        kids = star_subdivide(cone, rays[0])
        ok, _why = cover_check(kids, cone, rays[0])
        if not ok or not kids:
            leaves.append(cone)
            continue
        stack.extend(kids)
    leaves.extend(stack)

    worst: Optional[sp.Rational] = None
    for cone in leaves:
        w = _cone_interior_weight(cone)
        out.n_cones += 1
        wd = {v: sp.Integer(w[i]) for i, v in enumerate(variables)}
        degs = [sum(wd[v] * e for v, e in zip(variables, m)) for m in K_monoms]
        d = min(degs)
        if d <= 0:
            out.certs.append(ConeCert(cone, w, reason="d <= 0 (K が原点で消えない)"))
            continue
        # **Q は in_w(K) と同じ w-次数でなければならない。** そうでないと
        # `z -> t^w·z` のスケーリングで片側が必ず勝つ: LHS は
        # `t^d·in_w(K)(z) − c·t^{d'}·Q(z)` で、`d' < d` なら `t -> 0`、
        # `d' > d` なら `t -> ∞` で負になる。in_w(K) は w-斉次だからである。
        #
        # 変数ごとに 1 単項式 `z_i^{k_i}` に限ると `k_i = d/w_i` が正の偶整数
        # である必要があり、**細分した錐の重みでは一般に成り立たない**
        # (実測: `<a,b>` の細分後 w=(2,1) で d/w_0 = 1 が奇数)。これが
        # `lambda-lower-bounds.md` §6 の素朴な形が動かない理由である。
        #
        # 正しい一般化: **w-次数がちょうど `d` の単項式の和**に広げる。
        # in_w(K) の support のうち**指数が全て偶数**のものを取れば
        # `z^α ⪰ 0` かつ w-次数は `d` で自動的に整合する。
        # λ(Q) は単項式イデアルの λ なので τ の LP で**厳密に**出る
        # (単項式イデアルは自明に Newton 非退化)。
        inw = initial_form(K, variables, wd, d)
        if inw == 0:
            out.certs.append(ConeCert(cone, w, reason="in_w(K) = 0"))
            continue
        Pin = sp.Poly(inw, *variables)
        even = [m for m in Pin.monoms() if all(e % 2 == 0 for e in m)]
        if not even:
            out.certs.append(ConeCert(
                cone, w, reason="in_w(K) に指数が全て偶数の単項式が無い "
                                "(Q ⪰ 0 を w-斉次に作れない)"))
            continue
        Q = sum(sp.prod([v ** e for v, e in zip(variables, m)]) for m in even)
        # λ(Q): Q = Σ (z^{α/2})² なので τ の LP に半分の指数で渡す
        half = [sp.prod([v ** (e // 2) for v, e in zip(variables, m)])
                for m in even]
        lamQ, _wq, _dq = tau_weights(half, variables)
        if lamQ is sp.oo:
            out.certs.append(ConeCert(cone, w, reason="λ(Q) の LP が非有界"))
            continue
        ks = tuple(sorted({int(e) for m in even for e in m if e}))
        res = sos_minorant(inw, variables, Q, max_basis=max_basis,
                           timeout=sos_timeout)
        cert = ConeCert(cone, w, lam_Q=lamQ, ok=bool(res.ok),
                        c=getattr(res, "c", None), ks=tuple(ks),
                        reason=(res.reason if not res.ok else "SOS 成立"))
        out.certs.append(cert)
        if cert.ok:
            out.n_ok += 1
            worst = lamQ if worst is None else min(worst, lamQ)
        if verbose:
            print(f"   錐 depth={cone.depth} w={w} λ(Q)={lamQ} "
                  f"{'OK' if cert.ok else cert.reason[:40]}")

    out.covered = (out.n_ok == out.n_cones and out.n_cones > 0)
    if out.covered:
        out.lower = worst
        out.notes.append(f"{out.n_cones} 錐すべてで SOS 成立 -> λ ≥ {worst}")
    else:
        out.notes.append(
            f"{out.n_cones} 錐を調べ {out.n_ok} 錐で成立。"
            "**覆いが欠けるので下界は出ない**(欠けた錐での体積が押さえられない)")
    return out


def cone_sos_lower_best(gens, variables, *, depths=(0, 1, 2),
                        max_cones: int = 32, max_basis: int = 120,
                        verbose: bool = False) -> FanLower:
    r"""細分の深さを振って**最良の**下界を取る。

    各深さの結果はそれぞれ独立に健全(錐が近傍を覆っているので)なので、
    最大値を取ってよい —— `Est.max_lower` と同じ理屈である。

    ### 深さを振る理由(実測)

    | 例 | 真値 | d=0 | d=1 | d=2 |
    |---|---|---|---|---|
    | `<a,b>` | 1 | **1** | 1/2 | 1/2 |
    | `<a²+b²>` | 1/2 | **1/2** | 1/4 | 1/4 |
    | `<a+b>` | 1/2 | **証明できず** | **1/2** | 1/2 |
    | `<a²−b³>` cusp | 5/12 | **1/4** | 1/6 | 1/6 |

    **細分は下界を弱める。** `min_σ λ(Q_σ)` が歪んだ重みの錐に引き下げられる
    からである。ところが `<a+b>`(τ = 1、真値 1/2 で単一重みでは退化)は
    深さ 0 では証明できず、**深さ 1 で初めて 1/2 が出る**。つまり

    > 細分は**非退化な例の下界を弱め、退化した例だけを救う**。

    したがって片方の深さに決めるのではなく、両方試して最良を取るのが正しい。
    """
    best: Optional[FanLower] = None
    tried = 0
    for d in depths:
        r = cone_sos_lower(gens, variables, max_depth=d, max_cones=max_cones,
                           max_basis=max_basis, verbose=verbose)
        tried += r.n_cones
        if r.lower is None:
            continue
        if best is None or best.lower is None or r.lower > best.lower:
            best = r
    if best is None:
        out = FanLower(n_cones=tried)
        out.notes.append(
            f"深さ {list(depths)} を試し、合計 {tried} 錐を調べたが"
            "下界は出なかった")
        return out
    best.notes.append(f"深さ {list(depths)} を試し、合計 {tried} 錐を調べた")
    return best


def cone_sos_lower_linear(gens, variables, *, mats=None, depths=(0, 1),
                          max_cones: int = 32, max_basis: int = 120,
                          n_random: int = 0, seed: int = 0,
                          verbose: bool = False):
    r"""**線形変換を入れた座標**で錐ごとの SOS 下界を取り、最良を返す。

    これが `lambda-lower-bounds.md` §6 の「非単項式 minorant」の実体である。

    ### なぜ新しい族になるのか

    `λ` は**正則線形変換で不変**である(ヤコビアンが 0 でない定数なので
    体積が定数倍されるだけで指数は変わらない)。一方 **Newton 多面体は
    座標に依存する**。したがって

        T を入れた座標での単項式 minorant  =  もとの座標での**非単項式** minorant

    であり、`T` を振ることは minorant の族を単項式から広げることと同じ
    になる。`newton-fan-and-singular.md` §9 の

    > 障害が線形代数的な退化のとき、トーリック(単項式)の方法は原理的に
    > 届かない。必要なのは線形座標変換か、原点以外の中心での再帰である。

    の「線形座標変換」側がこれである。

    ### 健全性

    各 `T` について `cone_sos_lower_best(gens∘T, …)` は `λ(K∘T) = λ(K)` の
    健全な下界なので、**最大値を取ってよい**(`Est.max_lower` と同じ)。

    `mats` を省略すると (1) 恒等、(2) 2 次部分の共通核 `L` に適合する基底
    (`nn_rlct._adapted_basis`)、(3) `n_random` 個の乱数正則整数行列を試す。
    """
    import itertools as _it
    from rlct.core.adapted_basis import adapted_basis

    variables = list(variables)
    n = len(variables)
    cands: List[Tuple[str, Optional[sp.Matrix]]] = [("恒等", None)]
    if mats is None:
        B, dimL = adapted_basis(gens, variables)
        if B is not None:
            cands.append((f"L 適合基底 (dim L = {dimL})", B))
        # **乱数の密な行列は変数が多いと代入で破裂する。** 実コア (12 変数、
        # K が 80 項) で `n_random=4` にしたら SIGKILL (OOM) になった。
        # 密な一次結合を 12 変数に代入すると項数が組合せ的に増えるためで、
        # 門を立てる。`force_random=True` で外せる。
        if n_random and n > 8:
            n_random = 0
        if n_random:
            rng = __import__("random").Random(seed)
            for t in range(n_random):
                for _try in range(20):
                    M = sp.Matrix(n, n,
                                  lambda i, j: rng.randint(-1, 1))
                    if M.det() != 0:
                        cands.append((f"乱数 {t}", M))
                        break
    else:
        cands += [(f"指定 {i}", sp.Matrix(M)) for i, M in enumerate(mats)]

    best = None
    best_tag = ""
    rows = []
    for tag, M in cands:
        if M is None:
            g2 = list(gens)
        else:
            sub = {}
            for i, v in enumerate(variables):
                sub[v] = sum(M[i, j] * variables[j] for j in range(n))
            g2 = [sp.expand(sp.sympify(g).subs(sub, simultaneous=True))
                  for g in gens]
        r = cone_sos_lower_best(g2, variables, depths=depths,
                                max_cones=max_cones, max_basis=max_basis)
        rows.append((tag, r.lower, r.n_cones, r.n_ok))
        if verbose:
            print(f"   {tag:28s} 下界 {r.lower}  錐 {r.n_cones}/{r.n_ok}")
        if r.lower is not None and (best is None or r.lower > best):
            best, best_tag = r.lower, tag
    return best, best_tag, rows


if __name__ == "__main__":
    raise SystemExit(self_check())
