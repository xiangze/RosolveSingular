r"""中心軌跡を**イデアルとして**特定する —— 標本ではなく記号計算で。

## なぜ要るか

`chart_invariant` の第 2 成分は「**標本点**のアフィン包の次元」である
(`offorigin_search._affine_hull_dim`)。標本は `lattice_zeros` が返す有限集合
(`max_support ≤ 2`、値は `±1, ±2, ±1/2`)なので、

    dim_hull ≥ 2  ⟹  軌跡は直線に含まれない        (**証明になる**)
    dim_hull = 1  ⟹  標本点が同一直線上にあるだけ   (**直線の証明にはならない**)

である。したがって「一般の曲線中心の実装が必要か」を標本から判定することは
**原理的にできない**。軌跡そのものを求める必要がある。

## 中心軌跡のイデアル

チャート `ch` 上で点 `p` が中心であるための条件は

    f_rest(p) = 0,   ∇f_rest(p) = 0,   phi(p) = 0

の三つである(前二つで重複度 ≥ 2、三つめで**もとの原点に写る**)。したがって

    I_center = ⟨ f_rest, ∂f_rest/∂v_1, …, ∂f_rest/∂v_n, phi_1, …, phi_m ⟩

の零点集合が中心軌跡である。重複度 `≥ m` の軌跡が欲しいときは `m-1` 階まで
の偏微分すべてを入れる(`order=m`)。

## Singular に聞くこと

| 問い | コマンド | 返り |
|---|---|---|
| 軌跡の次元 | `dim(std(I))` | Krull 次元。`-1` は空 |
| 既約成分 | `minAssGTZ(I)` | 極小素イデアル。成分ごとに次元と**生成元の次数**が出る |

**判定の要点**: 各成分の生成元が全て 1 次なら線形部分空間で、既存の
`hull_center_indices` / `forced_center` の射程内。2 次以上の生成元が要る成分が
あれば**一般の部分多様体中心が必要**である。

これが「一般の曲線中心を実装すべきか」に答えられる唯一の測定である。
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["Component", "CenterIdeal", "center_ideal_generators",
           "real_zero_generators", "nonlinearity_witness",
           "analyze_center_ideal", "self_check"]


def real_zero_generators(f) -> Optional[List]:
    r"""`{f = 0}` の**実**零点集合を定める生成元を返す。できなければ `None`。

    ### なぜ必要か

    Singular は**複素**零点集合を扱う。ところが RLCT の中心軌跡は**実**零点
    集合である。両者は大きく違う:

        v² + w² = 0   複素では 2 平面 (次元 2)、実では原点を通る軸 (次元 1)

    したがって「複素成分の生成元が 2 次だから非線形」とは**言えない**。
    実零点集合が線形部分空間でも複素では非線形な既約成分になりうる。

    ### 剥がし方

    `f ≥ 0` の形(平方や平方和)は実零点集合が素直に書ける:

        f = g^{2k}        ⟹  {f = 0}_ℝ = {g = 0}_ℝ         (g に再帰)
        f = Σ c_i h_i²    ⟹  {f = 0}_ℝ = ∩_i {h_i = 0}_ℝ   (c_i > 0)

    後者は実数体でのみ成り立つ(複素では偽)。単項式 `c·z^α`(`c > 0`、
    指数が全て偶数)も `h = z^{α/2}` の平方として扱える。

    返り値の生成元たちの**共通零点**が `{f = 0}` の実零点集合である。
    剥がせない形(符号が混じる和など)では `None` を返し、呼び出し側は
    微分イデアルによる**片側だけ健全**な判定に落とす。
    """
    f = sp.sympify(f)
    if sp.expand(f) == 0:
        return []
    if f.is_number:
        return None

    def _dedup(gs):
        uniq, seen = [], set()
        for g in gs:
            key = sp.srepr(sp.expand(g))
            if key not in seen:
                seen.add(key)
                uniq.append(g)
        return uniq

    def _zeros_of(g):
        """`{g = 0}` の実零点集合の生成元。g は符号が任意でよい。"""
        sub = _sos_peel(g)                 # g が平方和なら更に分解できる
        return sub if sub is not None else [sp.expand(g)]

    def _sos_peel(g, depth=0):
        """`g ≥ 0` の形を剥がして `{g = 0}` の実零点集合の生成元を返す。"""
        if depth > 6:
            return None
        g = sp.sympify(g)
        if sp.expand(g) == 0:
            return []
        if g.is_number:
            return None
        # (1) 偶数乗の因子
        fac = sp.factor(g)
        if fac.is_Pow and fac.exp.is_Integer and fac.exp > 0 \
                and fac.exp % 2 == 0:
            return _dedup(_zeros_of(fac.base))
        if fac.is_Mul:
            parts = [(b, e) for b, e in fac.as_powers_dict().items()
                     if not b.is_number]
            if len(parts) == 1 and parts[0][1] % 2 == 0:
                return _dedup(_zeros_of(parts[0][0]))
            return None                     # 積の零点は和集合 -> 扱わない
        # (2) 項ごとに平方であることを見る (展開しない形で)
        terms = sp.Add.make_args(fac if fac.is_Add else g)
        hs: List = []
        good = True
        for t in terms:
            c, rest = t.as_coeff_Mul()
            if c <= 0 or rest == 1:
                good = False
                break
            p = sp.factor(rest)
            if p.is_Pow and p.exp.is_Integer and p.exp > 0 \
                    and p.exp % 2 == 0:
                hs.append(p.base ** (p.exp // 2))
                continue
            try:
                P = sp.Poly(rest)
                m = P.monoms()
                if len(m) == 1 and all(e % 2 == 0 for e in m[0]):
                    hs.append(sp.prod([x ** (e // 2)
                                       for x, e in zip(P.gens, m[0])]))
                    continue
            except Exception:                                  # noqa: BLE001
                pass
            good = False
            break
        if good and hs:
            out: List = []
            for h in hs:
                out.extend(_zeros_of(h))
            return _dedup(out)
        # (3) 構文で剥がせない場合は SOS 分解に頼る。
        #     f = Σ σ_k²  ⟹  {f = 0}_ℝ = ∩_k {σ_k = 0}  (実数体でのみ)
        #     `sos_cert` は数値で探して**有理数で厳密に検算**する。
        try:
            ge = sp.expand(g)
            P = sp.Poly(ge)
            if len(P.monoms()) <= 60 and len(P.gens) <= 8:
                from rlct.closers.sos_cert import is_sos
                r = is_sos(ge, list(P.gens), max_basis=80)
                if r.ok and r.squares:
                    out = []
                    for s in r.squares:
                        out.extend(_zeros_of(s))
                    return _dedup(out)
        except Exception:                                      # noqa: BLE001
            pass
        return None

    return _sos_peel(f)


def _singular_available() -> bool:
    try:
        pr = subprocess.run(["Singular", "-q", "--version"],
                            capture_output=True, text=True, timeout=20)
        return pr.returncode == 0
    except Exception:                                          # noqa: BLE001
        return False


def _spoly(p, X) -> str:
    """sympy の多項式を Singular の文法に直す。"""
    e = sp.expand(sp.sympify(p))
    if e == 0:
        return "0"
    P = sp.Poly(e, *X)
    out = []
    for mon, c in zip(P.monoms(), P.coeffs()):
        r = sp.Rational(c)
        term = f"({r.p}/{r.q})" if r.q != 1 else f"({r.p})"
        for v, k in zip(X, mon):
            if k:
                term += f"*{v}^{k}"
        out.append(term)
    return "+".join(out)


@dataclass
class Component:
    """中心軌跡の既約成分 1 つ。"""
    dim: Optional[int] = None
    max_gen_degree: Optional[int] = None
    linear: Optional[bool] = None        # 生成元が全て 1 次か
    gens_text: str = ""


@dataclass
class CenterIdeal:
    dim: Optional[int] = None            # 軌跡全体の次元。-1 は空
    empty: Optional[bool] = None
    components: List[Component] = field(default_factory=list)
    all_linear: Optional[bool] = None    # 全成分が線形部分空間か
    n_gens: int = 0
    timed_out: bool = False
    peeled: bool = False         # 平方和を剥がして実軌跡に近い生成元にできたか
    #: **否定側の反証。** 軌跡上の実点のアフィン結合が軌跡から外れた証拠。
    #: `(p0, p1, 外れた点)`。これがあるとき軌跡は線形部分空間ではない。
    nonlinear_witness: Optional[Tuple[Dict, Dict, Dict]] = None
    notes: List[str] = field(default_factory=list)

    def verdict(self) -> str:
        r"""「一般の部分多様体中心が必要か」の判定。**片側だけ健全**である。

        Singular は**複素**零点集合を扱うので、

            全成分が線形 (ℂ)  ⟹  実零点集合も線形          **健全**
            非線形な成分がある (ℂ)  ⟹  実零点集合は不明      **結論できない**

        である(`v² + w²` は複素では 2 平面だが実では軸)。したがって
        否定側で「一般の中心が必要」と言えるのは、`real_exact = True`
        —— 平方和を剥がして**実**零点集合の生成元が得られた場合だけである。
        """
        if self.nonlinear_witness is not None:
            return ("**実点の反証あり: 軌跡は線形部分空間でない "
                    "-> 一般の中心が必要** (健全)")
        if self.timed_out:
            return "不明 (時間切れ)"
        if self.empty:
            return "軌跡は空"
        if self.all_linear is None:
            return "不明"
        if self.all_linear:
            return "全成分が線形 (ℂ) -> 実軌跡も線形 -> forced_center の射程内 (健全)"
        return ("不明 (複素では非線形。実部分は線形かもしれない。"
                "反証が見つかっていない)")


def center_ideal_generators(chart, *, order: int = 2) -> Tuple[List, List]:
    r"""中心軌跡のイデアルの生成元と、チャートの変数を返す。

    `order = m` なら重複度 `≥ m` の軌跡 —— `m-1` 階までの偏微分すべてを入れる。
    `phi` の各成分も入れる(もとの原点に写る条件)。
    """
    V = list(chart.gens)
    f = chart.f_rest()
    gens: List = []
    # **まず実零点集合を厳密に剥がせるか試す。** 剥がせたらその生成元が
    # 実軌跡を定めるので、微分を取る必要が無い(`h_i = 0` が既に重複度の
    # 条件を含む: f = Σh_i² なら h_i = 0 で f も ∇f も消える)。
    rz = real_zero_generators(f) if sp.expand(f) != 0 else []
    if rz is not None:
        gens.extend(rz)
        for e in chart.phi.values():
            e = sp.expand(e)
            if e != 0:
                gens.append(e)
        uniq, seen = [], set()
        for g in gens:
            key = sp.srepr(sp.expand(g))
            if key not in seen:
                seen.add(key)
                uniq.append(g)
        return uniq, V
    if f != 0:
        cur = [f]
        gens.append(f)
        for _ in range(max(0, order - 1)):
            nxt = []
            for g in cur:
                for v in V:
                    d = sp.expand(sp.diff(g, v))
                    if d != 0:
                        nxt.append(d)
                        gens.append(d)
            cur = nxt
            if not cur:
                break
    for e in chart.phi.values():
        e = sp.expand(e)
        if e != 0:
            gens.append(e)
    # 重複を落とす(符号違いも含めない方が安全なのでそのまま)
    uniq, seen = [], set()
    for g in gens:
        key = sp.srepr(sp.expand(g))
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    return uniq, V


def nonlinearity_witness(chart, points: Sequence[Dict], *, order: int = 2):
    r"""軌跡が線形部分空間で**ない**ことの実点による反証を探す。

    ### なぜこれが要るか

    否定側(「一般の部分多様体中心が必要」)は Singular だけでは**原理的に
    健全にできない**。Singular は複素零点集合を扱うので、複素で非線形な既約
    成分があっても実部分は線形になりうる(`⟨u²+v²⟩` は複素で 2 直線、実では
    原点のみ)。平方和を剥がしても、剥がせたこと自体は非線形性の証明に
    ならない。

    ### 健全な反証

    軌跡 `Z` が線形部分空間なら、`Z` の任意の 2 点のアフィン結合も `Z` に
    属する。したがって

        p0, p1 ∈ Z,  q = (1−t)p0 + t·p1 ∉ Z   となる有理 t が 1 つあれば
        **Z は線形部分空間でない**

    が厳密に言える。双曲線 `uv = −1` なら `p0 = (1,−1)`、`p1 = (2,−1/2)`、
    中点 `(3/2, −3/4)` で `uv = −9/8 ≠ −1` となり即座に反証できる。

    判定は `f_rest(q) = 0` と `∇f_rest(q) = 0`(重複度 ≥ order)と
    `phi(q) = 0` を**有理数で厳密に**評価する。
    """
    pts = [dict(p) for p in points]
    if len(pts) < 2:
        return None
    V = list(chart.gens)
    f = sp.expand(chart.f_rest())
    conds = [f]
    cur = [f]
    for _ in range(max(0, order - 1)):
        nxt = []
        for g in cur:
            for v in V:
                d = sp.expand(sp.diff(g, v))
                if d != 0:
                    nxt.append(d)
                    conds.append(d)
        cur = nxt
    conds.extend(sp.expand(e) for e in chart.phi.values())

    def _in_locus(q) -> bool:
        s = {v: q.get(v, sp.Integer(0)) for v in V}
        for c in conds:
            if sp.expand(c.subs(s, simultaneous=True)) != 0:
                return False
        return True

    ts = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(2, 3),
          sp.Integer(2), sp.Integer(-1)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            p0, p1 = pts[i], pts[j]
            for t in ts:
                q = {v: (1 - t) * p0.get(v, sp.Integer(0))
                     + t * p1.get(v, sp.Integer(0)) for v in V}
                if any(x != 0 for x in q.values()) and not _in_locus(q):
                    return (p0, p1, {k: x for k, x in q.items() if x != 0})
    return None


def analyze_center_ideal(chart, *, order: int = 2, timeout: int = 120,
                         want_components: bool = True,
                         points: Optional[Sequence[Dict]] = None) -> CenterIdeal:
    r"""中心軌跡の次元と既約成分を Singular で求める。

    **標本に依存しない。** `chart_invariant` の第 2 成分(標本点のアフィン包)
    とは別物で、こちらが軌跡そのものの情報である。
    """
    out = CenterIdeal()
    gens, V = center_ideal_generators(chart, order=order)
    out.n_gens = len(gens)
    f0 = chart.f_rest()
    out.peeled = (sp.expand(f0) == 0) or (real_zero_generators(f0) is not None)
    if not out.peeled:
        out.notes.append(
            "f_rest を平方和に剥がせなかったので微分イデアルで判定する。"
            "複素の答えは実軌跡を**上から**近似するだけになる")
    # **否定側は実点の反証でしか健全に言えない。**
    if points:
        out.nonlinear_witness = nonlinearity_witness(chart, points,
                                                     order=order)
    if not gens:
        out.notes.append("生成元が無い (f_rest = 0 かつ phi = 0)")
        return out
    if not _singular_available():
        out.notes.append("Singular が無い")
        return out

    names = ",".join(str(v) for v in V)
    body = ",".join(_spoly(g, V) for g in gens)
    comp = ""
    if want_components:
        comp = (
            'LIB "primdec.lib";\n'
            "list pd = minAssGTZ(I);\n"
            'printf("NCOMP %s", string(size(pd)));\n'
            "int t;\n"
            "for (t=1; t<=size(pd); t++) {\n"
            "  ideal C = std(pd[t]);\n"
            '  printf("CDIM %s %s", string(t), string(dim(C)));\n'
            '  printf("CDEG %s %s", string(t), string(maxdeg1(C)));\n'
            "}\n"
        )
    script = (
        f"ring r=0,({names}),dp;\n"
        f"ideal I = {body};\n"
        "ideal J = std(I);\n"
        'printf("DIM %s", string(dim(J)));\n'
        + comp +
        "quit;\n"
    )
    try:
        pr = subprocess.run(["Singular", "-q"], input=script, text=True,
                            capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        out.timed_out = True
        out.notes.append(f"Singular が {timeout}s で返りませんでした")
        return out
    except Exception as exc:                                   # noqa: BLE001
        out.notes.append(f"Singular の呼び出しに失敗 ({type(exc).__name__})")
        return out

    dims: Dict[int, int] = {}
    degs: Dict[int, int] = {}
    for line in pr.stdout.splitlines():
        s = line.strip()
        try:
            if s.startswith("DIM "):
                out.dim = int(s[4:])
            elif s.startswith("CDIM "):
                _, i, d = s.split()
                dims[int(i)] = int(d)
            elif s.startswith("CDEG "):
                _, i, d = s.split()
                degs[int(i)] = int(d)
        except Exception:                                      # noqa: BLE001
            continue
    if out.dim is None:
        out.notes.append(f"dim が読めませんでした: {pr.stdout[-200:]}")
        return out
    out.empty = (out.dim == -1)
    for i in sorted(set(dims) | set(degs)):
        d = degs.get(i)
        out.components.append(Component(
            dim=dims.get(i), max_gen_degree=d,
            linear=(None if d is None else d <= 1)))
    if out.components and all(c.linear is not None for c in out.components):
        out.all_linear = all(c.linear for c in out.components)
    elif out.empty:
        out.all_linear = True
    return out


# ----------------------------------------------------------------------
# 自己検査 — **非線形を非線形と言えるかが本体**
# ----------------------------------------------------------------------

class _Chart:
    """検査用の最小のチャート。"""

    def __init__(self, f, gens, phi=None):
        self._f, self.gens = f, list(gens)
        self.phi = phi if phi is not None else {v: v for v in self.gens}
        self.k = [0] * len(self.gens)
        self.h = [0] * len(self.gens)
        self.steps = []
        self.name = "c0"

    def f_rest(self):
        return self._f


def self_check() -> int:
    u, v, w = sp.symbols("u v w", real=True)
    zero_phi = {u: sp.Integer(0), v: sp.Integer(0), w: sp.Integer(0)}
    R = sp.Rational
    # (f_rest, 期待次元, 期待「全成分線形(ℂ)」, 軌跡上の実点)
    cases = [
        # 実軌跡 {v = w = 0} = 座標軸。複素では v²+w² が 2 直線になるが、
        # 平方和を剥がすと ⟨v, w⟩ で次元 1・線形が出る。
        ("座標軸 (v²+w²)²", (v**2 + w**2)**2, 1, True,
         [{u: R(1)}, {u: R(2)}, {u: R(-1)}]),
        # 実軌跡が原点だけ
        ("原点 (u²+v²+w²)²", (u**2 + v**2 + w**2)**2, 0, True, []),
        # 実軌跡が平面 {w = 0}
        ("平面 w⁴", w**4, 2, True,
         [{u: R(1)}, {v: R(1)}, {u: R(1), v: R(1)}]),
        # 実軌跡が双曲線 {uv = −1, w = 0}。**反証が出るべき唯一の例。**
        ("双曲線 ((uv+1)²+w²)²", ((u * v + 1)**2 + w**2)**2, 1, False,
         [{u: R(1), v: R(-1)}, {u: R(2), v: R(-1, 2)},
          {u: R(-1), v: R(1)}]),
        # 錐 {u² = vw}。複素でも実でも非線形で、反証も出る。
        ("錐 (u²−vw)²", (u**2 - v * w)**2, 2, False,
         [{u: R(1), v: R(1), w: R(1)}, {u: R(2), v: R(4), w: R(1)}]),
    ]

    bad = 0
    print("中心軌跡のイデアル — 自己検査")
    print("**実零点集合と複素零点集合を混同しないことが本体である。**")
    print("Singular は複素を扱う。肯定側 (全成分が線形) は健全だが、")
    print("否定側は**実点の反証**でしか健全に言えない。\n")
    for name, f, want_dim, want_lin, pts in cases:
        ch = _Chart(f, [u, v, w], zero_phi)
        r = analyze_center_ideal(ch, order=2, timeout=120, points=pts)
        ok_d = (want_dim is None or r.dim == want_dim)
        ok_l = (want_lin is None or r.all_linear == want_lin)
        if not (ok_d and ok_l):
            bad += 1
        print(f"  {name:24s} 次元 {str(r.dim):>3s}(期待 {want_dim}) "
              f"線形 {str(r.all_linear):>5s}(期待 {want_lin}) "
              f"剥がせた {str(r.peeled):>5s} "
              f"{'o' if ok_d and ok_l else '**NG**'}")
        print(f"      判定: {r.verdict()}")
        if r.nonlinear_witness is not None:
            p0, p1, q = r.nonlinear_witness
            print(f"      反証: {p0} と {p1} のアフィン結合 {q} が軌跡の外")

    # --- 健全性の核: 反証が出るべき例 / 出てはいけない例 -----------------
    extra = []
    # (a) 双曲線では反証が出る (線形でないことが**厳密に**言える)
    ch = _Chart(((u * v + 1)**2 + w**2)**2, [u, v, w], zero_phi)
    wit = nonlinearity_witness(ch, [{u: R(1), v: R(-1)},
                                    {u: R(2), v: R(-1, 2)}])
    extra.append(("双曲線で反証が出る", wit is not None))
    # (b) **座標軸では反証が出てはいけない** (軌跡は線形なので)
    ch = _Chart((v**2 + w**2)**2, [u, v, w], zero_phi)
    wit = nonlinearity_witness(ch, [{u: R(1)}, {u: R(2)}, {u: R(-1)}])
    extra.append(("座標軸で反証が出ない", wit is None))
    # (c) 平面でも反証が出てはいけない
    ch = _Chart(w**4, [u, v, w], zero_phi)
    wit = nonlinearity_witness(ch, [{u: R(1)}, {v: R(1)},
                                    {u: R(1), v: R(1)}])
    extra.append(("平面で反証が出ない", wit is None))
    # (d) v²+w² を剥がすと ⟨v, w⟩ になる (複素/実の取り違えの回帰検査)
    rz = real_zero_generators((v**2 + w**2)**2)
    extra.append(("(v²+w²)² -> ⟨v, w⟩",
                  rz is not None and {sp.expand(x) for x in rz} == {v, w}))
    print()
    for nm, ok in extra:
        if not ok:
            bad += 1
        print(f"  {nm:34s} {'o' if ok else '**NG**'}")

    n = len(cases) + len(extra)
    print(f"\n自己検査: {n-bad}/{n} " + ("通過" if bad == 0
                                        else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
