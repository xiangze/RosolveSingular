r"""
resolve_singularity.py
======================

多項式 f(x_1, ..., x_n) の特異点を「ブローアップ（変数変換）+ 正規化
(renormalization: 単項式因子の括り出し)」の反復で解消し、

  * 式変形の履歴 (chart ごとの座標変換の合成 phi と各ステップの記録)
  * 実対数閾値 RLCT (real log canonical threshold) lambda とその位数 m

を計算する。一定回数 (max_depth) 繰り返しても正規交差にできない chart が
残った場合は ResolutionFailure 例外を送出して終了する。

------------------------------------------------------------------
理論的背景
------------------------------------------------------------------
ゼータ関数
        zeta(z) = \int |f(x)|^z phi(x) dx      (phi は原点近傍の台をもつ)
に対し、特異点解消定理により固有写像 g: U -> W が存在して局所座標で

        f(g(u)) = a(u) * u^{k},      |g'(u)| = b(u) * u^{h}
        (a, b は単元, u^{k} = prod_j u_j^{k_j})

と表せる。このとき zeta の最大の極は

        lambda = min_{j : k_j > 0} (h_j + 1) / k_j
        m      = その最小値を達成する j の個数

で与えられる (chart が複数あるときは lambda は chart 上の最小値、
m はそれを達成する chart 上の最大値)。本プログラムは各 chart について
(k, h) を厳密に追跡することでこれを計算する。

------------------------------------------------------------------
アルゴリズム
------------------------------------------------------------------
各 chart は (f_rest, k, h) の三つ組で表される。恒等的に

        f (現在の座標での引き戻し) = x^{k} * f_rest
        ヤコビアン                 = 単元 * x^{h}

が成り立つように更新していく。

1. 正規化 (renormalize)
   (a) f_rest から単項式の最大公約因子 x^{a} を括り出し、k <- k + a。
   (b) 原点で消えない因子 (単元) を因数分解で取り除く。|f|^z の原点での
       特異性に単元は寄与しないので落としてよい。

2. 停止判定
   f_rest(0) != 0 ならば f_rest は原点で単元。すなわち f は正規交差型
   x^{k} * (単元) になっており、この chart は解消済み。

3. 滑らかな因子の座標化 (smooth_coords)
   f_rest が原点で滑らかな因子 g をもち、g がある変数 x_v について 1 次
   (係数 A は原点で非零)、かつ x_v が例外因子に使われていない
   (k_v = h_v = 0) とき、x_v = (x_v' - B)/A という座標変換で g -> x_v'。
   ヤコビアンは単元 1/A。特異点集合が正の次元をもつ場合
   ((x-y)^2, (a1 b1 + a2 b2)^2 など) にブローアップの無限反復を防ぐ。

4. ブローアップ
   中心 {x_j = 0 : j in J} でブローアップする。J は既定 (center='min') では
   「f_rest の全単項式が J の変数を少なくとも 1 つ含む」ような最小の集合
   (最小ヒッティング集合、分枝限定で厳密に計算)。これは中心が零点集合に
   含まれる最大次元の座標部分空間に対応し、点中心のブローアップより
   ずっと停止しやすい。chart i (i in J) は

        x_i = y_i,   x_j = y_i * y_j   (j in J, j != i)

   で与えられ、ヤコビアン因子として y_i^{|J| - 1} が生じる。単項式の
   置換は指数ベクトルの線形変換なので、k, h も同じ規則で押し出す:

        k_i <- k_i + sum_{j in J, j != i} k_j,
        h_i <- h_i + sum_{j in J, j != i} h_j + (|J| - 1)

   多項式の変換も指数ベクトルの操作だけで済むので、数十変数でも高速。

5. 中心の付け替え (recenter, 省略可)
   例外因子 {x_e = 0} 上の原点以外の点でも f_rest が消え、しかも正規交差
   でないことがある。そのような点

        { f_rest = 0 } かつ { grad_{j != e} f_rest = 0 }  on {x_e = 0}

   を sympy.solve で探し、見つかればそこへ平行移動して探索を続ける。
   平行移動で x_j -> x_j + c_j (c_j != 0) となった方向の単項式因子
   (x_j + c_j)^{k_j} は単元に吸収されるので k_j, h_j は 0 に落とす。
   変数が多いと solve が現実的でないため、既定では変数が少ない場合のみ
   有効 (recenter_max_vars)。

6. 停止しない場合
   * 同じ chart 系列で同一の f_rest が再出現 -> 無限反復と判定して例外
   * ブローアップの反復が max_depth を超過 -> 例外
   * chart 数が max_charts を超過 -> 例外
   いずれも ResolutionFailure(reason=...) を送出する。

------------------------------------------------------------------
重み付きブローアップ (weighted=True)
------------------------------------------------------------------
中心の各方向に重み w_j > 0 を付けて

    x_i = s * y_i^{w_i},   x_j = y_i^{w_j} * y_j   (j in J, j != i)

とする。単項式の指数は e_i' = sum_{j in J} w_j e_j に移り、ヤコビアンは
w_i * y_i^{(sum_{j in J} w_j) - 1}。重みはニュートン多面体のファセット法線
(Newton 距離を決めるファセット、LP の双対変数) から取り、f_rest がその重みに
ついて擬斉次なときだけ使う (そうでないと反復が増えて逆効果)。

これで擬斉次な孤立特異点が 1 回で単項式化できる。例えば x^3+y^4+z^5 は
w = (20,15,12) で f = x^60 (1 + y^4 + z^5) となり、通常のブローアップでは
何回反復しても止まらないのに 5 chart で終わる (lambda = 47/60)。
w_i が偶数の chart は y_i -> y_i^{w_i} が実数体で負の側を覆えないので、
符号 s = +-1 の 2 chart に分ける。

------------------------------------------------------------------
分枝限定 (prune=True / 'ties')
------------------------------------------------------------------
lambda は「全 chart の最小値」なので、最小化問題として分枝限定が使える。
解消そのもの (Hironaka 流) では被覆全体が必要なため枝刈りできないが、
RLCT だけが欲しい場合は不要な部分木を捨てられる。

* 上界 UB (primal bound) — ニュートン多面体の LP:

      maximize sum_a nu_a  s.t.  sum_a nu_a * a_j <= h_j + 1,  nu >= 0

  ここで {a} は f = x^k * f_rest の指数ベクトル。単項式なら値は
  min_j (h_j+1)/k_j に退化し、一般には真の RLCT の上界 (非退化なら等号)。
  どの節点で計算しても大域最小値の上界になるので incumbent に使える。
  pulp -> CBC、または scipy(HiGHS) で解く。

* 下界 LB (dual bound) — メディアント不等式:

      (h_i'+1)/k_i' = sum_{j in J}(h_j+1) / (sum_{j in J} k_j + a)
                    >= min_j (h_j+1)/(k_j + a)

  つまりブローアップ単体では比は下がらず、下がるのは正規化で括り出される
  order a の分だけ。残り反復で加算されうる order を budget M で抑えれば
  lambda(部分木) >= min_j (h_j+1)/(k_j+M)。Hironaka の解消不変量が
  「停止性を保証する単調量」であるのに対し、ここでは同じ量を
  「枝刈りのための双対限界」として使っていることになる。

* LB > UB なら展開を打ち切る。厳密な不等号なので lambda も位数 m も保存
  される。prune='ties' にすると到達済みの値と同値の部分木も刈る
  (lambda は正しいまま、m は下限になりうる) 代わりに探索が劇的に縮み、
  x^3+y^4+z^5 のように素の探索では停止しない例も 1 chart で片づく。

* 中心の選択 (最小ヒッティング集合) も 0-1 整数計画として pulp に投げる
  (変数や単項式が多い場合)。内部の分枝限定はフォールバック。

------------------------------------------------------------------
Graphviz による可視化
------------------------------------------------------------------
探索した chart はすべて記録され (keep_tree=True)、

    res = resolve_singularities(f, gens)
    res.render_tree("tree", "png")     # 画像を書き出す
    print(res.to_dot())                # DOT 形式の文字列

で場合分けの木を描ける。各ノードには
  * ブローアップの中心 {x_j = 0 : j in J} と、どの chart か (x_i = y_i)
  * ブローアップ直後の式 (正規化前)
  * 正規化で括り出した単項式と、その後の式
  * その時点の指数ベクトル k, h
  * 解消済みなら lambda と位数、枝刈りならその下界と上界
が書き込まれる。色は 解消済み=緑 / 枝刈り=灰 / 未解消=赤 / 座標変換=青
/ 中心の付け替え=橙。lambda の最小値を与える chart は赤枠で強調される。
ResolutionFailure にも途中までの木が入っているので e.render_tree() で
どこで詰まったかを見られる。

------------------------------------------------------------------
注意 (limitation)
------------------------------------------------------------------
* 本実装は「座標部分空間を中心とするブローアップ + 局所的な座標変換」
  であり、Hironaka / Bierstone-Milman の一般的な解消アルゴリズムでは
  ない。例えば x^3 + y^4 + z^5 のように、例外因子と厳密変換の接触が
  何度ブローアップしても解消しない例では停止せず例外になる (仕様)。
* recenter を切った場合、例外因子上の原点以外に非正規交差点が残ると
  lambda を過大評価する (= 真の値より大きい値を返す) 可能性がある。
* ニュートン多面体に関して非退化な f では newton_rlct() (線形計画、
  多変数でも高速) と一致するので、クロスチェックに使うとよい。退化して
  いる場合 (実数体上ではしばしば起こる) はブローアップ側が正しい。
* 枝刈りの下界は「各ステップで括り出される order <= 現在の重複度、かつ
  重複度はブローアップで増えない」という標準的な仮定に依る。完全に網羅
  したい場合は prune=False とする (その分だけ chart 数は増える)。
* 変数が数十個ある場合、chart 数は分岐の積で増えるため max_charts で
  打ち切る。単元因子の除去と最小中心の選択がこの爆発をかなり抑える。

------------------------------------------------------------------
使い方
------------------------------------------------------------------
    import sympy as sp

    from resolve_singularity import resolve_singularities, ResolutionFailure

    x, y = sp.symbols("x y", real=True)
    res = resolve_singularities(x**2 + y**3, (x, y), max_depth=20)
    print(res.rlct, res.multiplicity)   # 5/6 1
    res.print_report()                  # 式変形の履歴

    python resolve_singularity.py       # デモ一式

依存: sympy (必須)、pulp (LP/ILP、pip install pulp で CBC も入る)、
      scipy (探索ループ内の高速な LP に使用、任意)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

# ニュートン多面体の層は newton.py に分離した (REORG_PLAN.ja.md §2)。
# 既存の呼び出し側との互換のためここでも再公開する (同じオブジェクト)。
from rlct.core.newton import (
    _ilp_min_hitting_set,
    _ilp_min_hitting_set_scipy,
    _lp_newton_value,
    _lp_var,
    _pick_backend,
    newton_rlct,
)


# ----------------------------------------------------------------------
# LP / ILP バックエンド (pulp -> CBC などのソルバー、scipy は高速な代替)
# ----------------------------------------------------------------------
try:
    import pulp as _pulp
    _HAS_PULP = True
except Exception:      # pragma: no cover
    _pulp = None
    _HAS_PULP = False

try:
    from scipy.optimize import linprog as _linprog
    _HAS_SCIPY = True
except Exception:      # pragma: no cover
    _linprog = None
    _HAS_SCIPY = False

try:
    from rlct.core.timing import timed as _timed
except Exception:      # pragma: no cover
    from contextlib import contextmanager as _cm

    @_cm
    def _timed(_name):           # 計時モジュールが無くても動く
        yield


__all__ = [
    "ResolutionFailure",
    "charts_to_dot",
    "render_charts",
    "Chart",
    "Resolution",
    "resolve_singularities",
    "newton_rlct",
]


# ----------------------------------------------------------------------
# 例外
# ----------------------------------------------------------------------
class ResolutionFailure(Exception):
    """一定回数の反復では特異点を解消できなかった場合に送出される。"""

    def __init__(self, message: str, *, chart: "Chart" = None, reason: str = "",
                 bound=None, lower=None, nodes=None):
        super().__init__(message)
        self.chart = chart
        self.reason = reason
        self.bound = bound   # 分枝限定で得られている lambda の上界 (あれば)
        self.lower = lower   # 未解消 chart の下界 (あれば)
        self.nodes = nodes or {}   # 途中までの chart 木 (Graphviz 描画用)

    def to_dot(self, **kw) -> str:
        """途中までの探索木を DOT 形式で返す。"""
        return charts_to_dot(self.nodes, **kw)

    def render_tree(self, path: str = "resolution_tree", fmt: str = "png", **kw):
        return render_charts(self.nodes, path=path, fmt=fmt, **kw)


# ----------------------------------------------------------------------
# 履歴 / chart
# ----------------------------------------------------------------------
@dataclass
class Step:
    """1 回の式変形の記録。"""

    kind: str          # 'init' | 'blowup' | 'normalize' | 'coordchg' | 'recenter'
    detail: str        # 人間可読な説明
    f_rest: object     # 変形後の単元候補 (Poly のまま保持し、表示時に変換)
    k: Tuple[int, ...]
    h: Tuple[int, ...]
    subs: Tuple[Tuple[sp.Symbol, sp.Expr], ...] = ()   # この変形の座標置換

    def expr(self) -> sp.Expr:
        """表示用。Poly -> Expr の変換 (expr_from_dict) は重いので遅延する。"""
        f = self.f_rest
        return f.as_expr() if isinstance(f, sp.Poly) else f
    center: Tuple[sp.Symbol, ...] = ()                 # blow-up の中心 (変数の組)
    weights: Tuple[int, ...] = ()                      # 重み付きブローアップの重み

    def __str__(self) -> str:
        return (f"[{self.kind:<9}] {self.detail}\n            "
                f"f_rest = {self.expr()}\n            k = {self.k}, h = {self.h}")


@dataclass
class Chart:
    """解消の途中/結果を表す局所座標系。"""

    name: str
    poly: sp.Poly                       # f_rest (現在の座標)
    k: List[int]                        # f から括り出した単項式の指数
    h: List[int]                        # ヤコビアンの単項式の指数
    phi: Dict[sp.Symbol, sp.Expr]       # 現在の座標 -> もとの座標 への写像
    unit: sp.Expr = sp.S.One            # 途中で落とした単元 (恒等式を厳密に保つ)
    steps: List[Step] = field(default_factory=list)
    depth: int = 0
    resolved: bool = False
    seen: frozenset = frozenset()   # この系列で現れた f_rest (無限反復の検出用)
    parent: Optional[str] = None    # 親 chart の名前 (木の描画用)
    status: str = "internal"        # 'resolved'|'pruned'|'blowup'|'coordchg'|'recenter'|'failed'
    entry: int = 0                  # 親から引き継いだ steps の本数 (自分の steps はこれ以降)
    note: str = ""                  # 枝刈りの理由など (木の描画用)
    closed: Optional[Tuple[sp.Rational, int, str]] = None
    # closed = (lambda, m, 根拠) : 単元にしないまま値を確定させた chart。
    # いまのところ根拠は 'newton' (Varchenko の定理) のみ。

    def own_steps(self) -> List[Step]:
        """この chart で行われた変形だけを取り出す。"""
        return self.steps[self.entry:]

    # -- 便利メソッド ---------------------------------------------------
    @property
    def gens(self) -> Tuple[sp.Symbol, ...]:
        return self.poly.gens

    def f_rest(self) -> sp.Expr:
        # Poly -> Expr の変換 (expr_from_dict) はプロファイル上で最も重い。
        # 同じ chart で何度も呼ばれるのでキャッシュする。
        c = getattr(self, "_f_rest_cache", None)
        if c is not None and c[0] is self.poly:
            return c[1]
        e = self.poly.as_expr()
        object.__setattr__(self, "_f_rest_cache", (self.poly, e))
        return e

    def identity(self) -> Tuple[sp.Expr, sp.Expr]:
        """恒等式 f(phi(y)) = y^k * unit * f_rest の右辺を組み立てる。"""
        return (self.monomial() * self.unit * self.f_rest())

    def monomial(self) -> sp.Expr:
        """f = monomial * f_rest となる単項式 x^k。"""
        return sp.prod([v ** e for v, e in zip(self.gens, self.k)])

    def jacobian(self) -> sp.Expr:
        """ヤコビアンの単項式部分 x^h。"""
        return sp.prod([v ** e for v, e in zip(self.gens, self.h)])

    def local_rlct(self) -> Tuple[sp.Rational, int]:
        """この chart の (lambda, 位数)。k がすべて 0 なら (oo, 0)。

        ニュートン高速パスで閉じた chart は、そこで求めた厳密値を返す
        (f_rest が単元でなくても Varchenko の定理から値が確定している)。
        """
        if self.closed is not None:
            return (self.closed[0], self.closed[1])
        cand = [
            (sp.Rational(hj + 1, kj), j)
            for j, (kj, hj) in enumerate(zip(self.k, self.h))
            if kj > 0
        ]
        if not cand:
            return (sp.oo, 0)
        lam = min(c[0] for c in cand)
        mult = sum(1 for c in cand if c[0] == lam)
        return (lam, mult)

    def report(self) -> str:
        lam, mult = self.local_rlct()
        lines = [f"=== chart {self.name} (depth={self.depth}) ==="]
        for i, s in enumerate(self.steps):
            lines.append(f"  ({i}) {s}")
        lines.append("  -- 座標変換 phi (現在の座標 -> もとの座標) --")
        for v, e in self.phi.items():
            lines.append(f"      {v} = {sp.factor(e)}")
        lines.append(f"  f o phi = ({self.monomial()}) * ({self.f_rest()})")
        lines.append(f"  |det phi'| = (unit) * ({self.jacobian()})")
        lines.append(f"  lambda = {lam}, multiplicity = {mult}")
        return "\n".join(lines)


@dataclass
class Resolution:
    """resolve_singularities の返り値。"""

    f: sp.Expr
    gens: Tuple[sp.Symbol, ...]
    charts: List[Chart]
    rlct: sp.Rational
    multiplicity: int
    n_blowups: int
    n_pruned: int = 0
    n_lp: int = 0
    n_newton: int = 0          # ニュートン高速パスで閉じた chart 数
    n_newton_tests: int = 0    # 非退化を試した chart 数
    n_product: int = 0         # 積の分解で閉じた chart 数
    n_cache: int = 0           # キャッシュで閉じた chart 数
    cache_candidates: List[tuple] = field(default_factory=list)
    # (k, h, poly, lambda, m): 部分木の値。証明できたときだけ保存する。
    warnings: List[str] = field(default_factory=list)
    nodes: Dict[str, "Chart"] = field(default_factory=dict)

    # --- Graphviz ---------------------------------------------------
    def _minimal_charts(self):
        return [c.name for c in self.charts if c.local_rlct()[0] == self.rlct]

    def to_dot(self, **kw) -> str:
        """探索木 (chart の場合分け) を DOT 形式の文字列で返す。

        既定では lambda の最小値を与える chart を赤枠で強調する。
        """
        kw.setdefault("highlight", self._minimal_charts())
        kw.setdefault("title", f"f = {self.f}   ->   lambda = {self.rlct},"
                               f" m = {self.multiplicity}")
        return charts_to_dot(self.nodes, **kw)

    def to_lean(self, directory: str = "lean_out", **kw):
        """Lean 4 の証明義務として書き出す (lean_export.py が必要)。"""
        from rlct.export.lean_export import export_lean
        return export_lean(self, directory, **kw)

    def render_tree(self, path: str = "resolution_tree", fmt: str = "png", **kw):
        """Graphviz で画像に描画する (graphviz パッケージか dot コマンドが必要)。

        戻り値は生成したファイルのパス。
        """
        kw.setdefault("highlight", self._minimal_charts())
        kw.setdefault("title", f"f = {self.f}   ->   lambda = {self.rlct},"
                               f" m = {self.multiplicity}")
        return render_charts(self.nodes, path=path, fmt=fmt, **kw)

    def report(self, only_minimal: bool = False) -> str:
        lines = [
            "#############################################################",
            f"# f = {self.f}",
            f"# 変数: {list(self.gens)}",
            f"# chart 数: {len(self.charts)},  ブローアップ回数: {self.n_blowups},"
            f"  枝刈り: {self.n_pruned},  LP 呼び出し: {self.n_lp}"
            + (f",  Newton 打ち切り: {self.n_newton}/{self.n_newton_tests}"
               if self.n_newton_tests else "")
            + (f",  積の分解: {self.n_product}" if self.n_product else "")
            + (f",  キャッシュ: {self.n_cache}" if self.n_cache else ""),
            f"# RLCT lambda = {self.rlct}  (= {sp.nsimplify(self.rlct)}"
            + (f" ~ {float(self.rlct):.6f}" if self.rlct.is_Number and self.rlct.is_finite else "")
            + f"),  位数 m = {self.multiplicity}",
            "#############################################################",
        ]
        for c in self.charts:
            if only_minimal and c.local_rlct()[0] != self.rlct:
                continue
            lines.append(c.report())
        for w in self.warnings:
            lines.append(f"[warning] {w}")
        return "\n".join(lines)

    def print_report(self, only_minimal: bool = False) -> None:
        print(self.report(only_minimal=only_minimal))


# ----------------------------------------------------------------------
# 低レベル操作
# ----------------------------------------------------------------------
def _to_poly(f, gens) -> sp.Poly:
    p = sp.Poly(sp.expand(f), *gens)
    if p.is_zero:
        raise ValueError("f が恒等的に 0 です。")
    return p


def _monomial_content(p: sp.Poly) -> Tuple[List[int], sp.Poly]:
    """単項式の最大公約因子 x^a を括り出す (renormalization)。"""
    monoms = p.monoms()
    n = len(p.gens)
    mins = [min(m[i] for m in monoms) for i in range(n)]
    if not any(mins):
        return [0] * n, p
    d = {
        tuple(e - a for e, a in zip(mon, mins)): c
        for mon, c in zip(monoms, p.coeffs())
    }
    return mins, sp.Poly.from_dict(d, *p.gens)


def _is_unit_at_origin(p: sp.Poly) -> bool:
    """原点で 0 にならない (= 単元) か。"""
    return p.coeff_monomial(sp.S.One) != 0


def _support_indices(p: sp.Poly) -> List[int]:
    """実際に現れる変数の添字。"""
    n = len(p.gens)
    used = [False] * n
    for mon in p.monoms():
        for i, e in enumerate(mon):
            if e:
                used[i] = True
    return [i for i in range(n) if used[i]]


def _min_center(p: sp.Poly, max_size: int = 8, backend: str = "auto") -> List[int]:
    """ブローアップの中心 {x_j = 0 : j in J} を選ぶ。

    中心が f_rest の零点集合に含まれる (= f_rest の全単項式が J の変数を
    少なくとも 1 つ含む) ような最小の J を分枝限定で求める。正規化済みなら
    |J| >= 2 が保証される (1 変数で全単項式を割れるなら括り出せているため)。
    最小の中心を取ることで、特異点集合が正の次元をもつ場合の無駄な
    (進展のない) ブローアップを避けられる。
    """
    n = len(p.gens)
    supports = [frozenset(i for i, e in enumerate(m) if e) for m in p.monoms()]
    supports = sorted({s for s in supports if s}, key=lambda t: (len(t), sorted(t)))
    if not supports:
        return []
    # 極小な台だけ残す (S1 <= S2 なら S2 の制約は冗長)
    minimal = []
    for S in supports:
        if not any(T <= S for T in minimal):
            minimal.append(S)
    supports = minimal
    # 規模が大きいときは 0-1 整数計画 (pulp -> CBC) に任せる
    if backend != "internal" and (len(supports) > 12 or n > 12):
        sol = _ilp_min_hitting_set(supports, n, backend=backend)
        if sol:
            return sol
    best: List[List[int]] = [None]

    def rec(rest, chosen):
        if best[0] is not None and len(chosen) >= len(best[0]):
            return
        if not rest:
            best[0] = sorted(chosen)
            return
        if len(chosen) >= max_size:
            return
        target = min(rest, key=len)          # 分枝限定: 最小の集合で分岐
        for v in sorted(target):
            rec([s for s in rest if v not in s], chosen + [v])

    rec(supports, [])
    if best[0] is None:  # 上限に達した場合は現れる変数すべてを中心にする
        return _support_indices(p)
    return best[0]


def _newton_weight(p: sp.Poly, backend: str = "auto") -> Optional[List[int]]:
    """f_rest のニュートン多面体から重みベクトル w > 0 を選ぶ。

    対角線が到達するファセットの法線 (= Newton 距離を決めるファセット) を
    双対変数から取り出す。擬斉次な多項式 x^a + y^b + z^c ならちょうど
    (1/a, 1/b, 1/c) に比例する重みが得られ、1 回の重み付きブローアップで
    単項式化できる。どんな正整数ベクトルでも解消の正しさは保たれるので
    (トーリック射なので固有かつ全射)、失敗したら全部 1 (通常のブローアップ)
    に落とす。
    """
    n = len(p.gens)
    monoms = [tuple(m) for m in p.monoms()]
    if not monoms or any(all(e == 0 for e in m) for m in monoms):
        return None
    if not _HAS_SCIPY:
        return None
    N = len(monoms)
    # max sum(nu) s.t. sum_a nu_a * a_j <= 1  -> 双対変数が重み
    c = [-1.0] * N
    A_ub = [[float(monoms[a][j]) for a in range(N)] for j in range(n)]
    b_ub = [1.0] * n
    try:
        res = _linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * N)
        duals = [abs(float(v)) for v in res.ineqlin.marginals]
    except Exception:
        return None
    if not res.success or max(duals) <= 0:
        return None
    w = []
    for d in duals:
        r = sp.Rational(d).limit_denominator(200)
        w.append(r if r > 0 else sp.Rational(1, 1000))
    lcm = sp.ilcm(*[r.q for r in w]) if n > 1 else w[0].q
    wi = [int(r * lcm) for r in w]
    g = 0
    for v in wi:
        g = sp.igcd(g, v)
    if g > 1:
        wi = [v // g for v in wi]
    wi = [max(1, v) for v in wi]
    if max(wi) > 500:
        return None
    return wi


def _weighted_blowup_poly(p: sp.Poly, i: int, J: Sequence[int],
                          w: Sequence[int], sign: int) -> sp.Poly:
    """重み付きブローアップ chart i:  x_i = sign * y_i^{w_i},
    x_j = y_i^{w_j} * y_j (j in J, j != i)。

    単項式の指数は  e_i' = sum_{j in J} w_j e_j  に移り、他は不変。
    係数には sign^{e_i} が掛かる (sign は w_i が偶数のときだけ -1 を取る)。
    """
    acc: Dict[Tuple[int, ...], sp.Expr] = {}
    for mon, c in zip(p.monoms(), p.coeffs()):
        e = list(mon)
        e[i] = sum(w[j] * mon[j] for j in J)
        cc = c * (sign ** mon[i]) if sign < 0 else c
        key = tuple(e)
        acc[key] = acc.get(key, sp.S.Zero) + cc
    # 係数は有理数なので和は既に正規形。simplify は不要 (呼ぶと支配的コスト)
    acc = {kk: vv for kk, vv in acc.items() if vv != 0}
    if not acc:
        raise ResolutionFailure("重み付きブローアップ後に f が消えました (異常)。")
    return sp.Poly.from_dict(acc, *p.gens)


def _weighted_pushforward(e: Sequence[int], i: int, J: Sequence[int],
                          w: Sequence[int]) -> List[int]:
    ne = list(e)
    ne[i] = sum(w[j] * e[j] for j in J)
    return ne


def _blowup_poly(p: sp.Poly, i: int, J: Sequence[int]) -> sp.Poly:
    """chart i のブローアップ x_j -> x_i x_j (j in J, j != i)。

    単項式の置換は指数の線形変換なので、多項式展開なしに実行できる。
    """
    shift = [j for j in J if j != i]
    acc: Dict[Tuple[int, ...], sp.Expr] = {}
    for mon, c in zip(p.monoms(), p.coeffs()):
        e = list(mon)
        e[i] = mon[i] + sum(mon[j] for j in shift)
        key = tuple(e)
        acc[key] = acc.get(key, sp.S.Zero) + c
    acc = {kk: vv for kk, vv in acc.items() if vv != 0}
    if not acc:  # 単項式変換は torus 上単射なので通常起こらない
        raise ResolutionFailure("ブローアップ後に f が消えました (異常)。")
    return sp.Poly.from_dict(acc, *p.gens)


def _pushforward_exponents(e: Sequence[int], i: int, J: Sequence[int]) -> List[int]:
    """指数ベクトル x^e を chart i のブローアップで押し出す。"""
    ne = list(e)
    ne[i] = e[i] + sum(e[j] for j in J if j != i)
    return ne


# ----------------------------------------------------------------------
# 分枝限定のための下界 (LB) と上界 (UB)
# ----------------------------------------------------------------------
def _poly_order(p: sp.Poly) -> int:
    """原点における重複度 (最低次数)。"""
    return min(sum(m) for m in p.monoms())


def _subtree_lower_bound(k: Sequence[int], h: Sequence[int], budget: int,
                         recenter_possible: bool) -> sp.Rational:
    """この chart の子孫すべてが満たす lambda の下界。

    ブローアップ chart i では
        k_i' = sum_{j in J} k_j + a,   h_i' + 1 = sum_{j in J} (h_j + 1)
    となるので、メディアント不等式より

        (h_i'+1)/k_i' = sum(h_j+1) / (sum k_j + a) >= min_j (h_j+1)/(k_j + a)

    が成り立つ。つまりブローアップ単体では比は下がらず、下がるのは正規化で
    括り出される order a の分だけ。よって残りの反復で加算されうる order の
    総量を budget M で抑えれば

        lambda(部分木) >= min_j (h_j + 1) / (k_j + M)

    が下界になる (j は k_j + M > 0 のもの)。中心の付け替え (recenter) は
    k_j, h_j を 0 に落とすので、その可能性がある場合は床 1/M も加える。

    注: budget は「各ステップで括り出される order <= 現在の重複度」かつ
    「重複度がブローアップで増えない」(標数 0 の permissible な中心では標準的)
    という前提で見積もっている。厳密な網羅が必要なら prune=False とする。
    """
    cands = []
    for kj, hj in zip(k, h):
        d = kj + budget
        if d > 0:
            cands.append(sp.Rational(hj + 1, d))
    if recenter_possible and budget > 0:
        cands.append(sp.Rational(1, budget))
    return min(cands) if cands else sp.oo


def _chart_upper_bound(k: Sequence[int], p: sp.Poly, h: Sequence[int],
                       backend: str, cache: dict) -> float:
    """この chart の局所データ (x^k * f_rest, 振幅 x^h) のニュートン上界。

    f = x^k * f_rest の Newton 多面体は k + Newton(f_rest) なので、単項式を
    k だけ平行移動して LP を解く。値は真の RLCT の上界であり、大域最小値の
    上界でもあるため、分枝限定の incumbent として使える。
    """
    key = (tuple(k), tuple(h), tuple(p.monoms()))
    if key in cache:
        return cache[key]
    monoms = [tuple(ki + ei for ki, ei in zip(k, m)) for m in p.monoms()]
    val = _lp_newton_value(monoms, [hj + 1 for hj in h], backend=backend, hot=True)
    # 外部ソルバー (CBC) は有効数字 8 桁程度で値を返すことがあり、真値を
    # わずかに下回ると最適枝を刈ってしまう。安全側に緩めておく。
    if val != float("inf"):
        val = val * (1 + 1e-6) + 1e-9
    cache[key] = val
    return val


# ----------------------------------------------------------------------
# chart ごとのニュートン高速パス (Varchenko の定理)
# ----------------------------------------------------------------------
def _verify_chart_identity(f, ch: "Chart", *, max_terms: int = 20000):
    r"""chart を「解消済み」と宣言する直前に、引き戻しの恒等式を代入で検証する。

    解消の定義から、どの chart でも次が厳密に成り立たなければならない。

        f(phi(y))  ==  y^k * unit * f_rest(y)

    `Chart.identity()` が右辺を組み立てるので、左辺を `phi` の代入で作って
    差が 0 かを記号で確かめるだけでよい。**これは chart の帳簿 (`k`, `h`,
    `phi`, `unit`) が本当に対応しているかの検査**であり、値が正しいかの検査
    ではない (値は探索が十分かに依る)。

    なぜ入れたか (2026-12-02)
    ------------------------
    同じ core を線形座標変換しただけで λ が 3 と 2 に割れる現象について、
    原因が「帳簿のバグ」なのか「探索の不足」なのかを切り分ける必要があった。
    両方の chart がこの検証を通ったので、**帳簿は正しく、過大評価は
    枝刈り / `recenter=False` / `max_depth` 側にある**と確定した。
    検証を常時入れておけば、将来この種の取り違えを繰り返さない。

    返り値
    ------
    True   恒等式が成立した
    False  **成立しなかった — この chart の値は信用できない**
    None   f が大きすぎるので検証しなかった (max_terms 超)
    """
    try:
        fe = sp.expand(f)
        nt = len(fe.args) if fe.is_Add else 1
        if nt > max_terms:
            return None
        lhs = sp.expand(fe.subs(dict(ch.phi), simultaneous=True))
        rhs = sp.expand(ch.identity())
        d = sp.expand(lhs - rhs)
        if d == 0:
            return True
        return bool(sp.simplify(d) == 0)
    except Exception:                                          # noqa: BLE001
        return None


def _chart_newton_close(k: Sequence[int], p: sp.Poly, h: Sequence[int],
                        gens: Sequence[sp.Symbol], *, backend: str,
                        timeout_ms: int, cache: dict):
    """chart の局所データが原点でニュートン非退化なら (lambda, m) を確定する。

    chart の局所ゼータは

        Z(z) = ∫ |y^k f_rest(y)|^z |y^h| dy       (原点近傍)

    なので、P = y^k * f_rest が原点でニュートン多面体に関して (実数体上で)
    非退化なら、Varchenko の定理から lambda は P の「振幅付きニュートン
    距離」で厳密に決まる。つまり **そこで打ち切ってよい**。
    これはブローアップを続けて単元に到達するのを待つより桁違いに速い
    (LP + 有限個の Z3 判定だけで済む)。

    注意: これは chart の**原点**における値である。例外因子上の原点以外に
    非正規交差点が残りうる点は単元で閉じる場合とまったく同じで、そちらは
    中心の付け替え (recenter) が担当する。したがって呼び出し側は
    「付け替え候補が無い」ときにだけこの経路を使う。

    Returns (lambda, m) または None (非退化を示せなかった)。
    """
    key = (tuple(k), tuple(h), tuple(p.monoms()), tuple(map(str, p.coeffs())))
    if key in cache:
        return cache[key]

    monoms = [tuple(ki + ei for ki, ei in zip(k, m)) for m in p.monoms()]
    # 原点で消えていない (定数項がある) なら単元扱いの話で、ここでは扱わない。
    if any(all(e == 0 for e in m) for m in monoms):
        cache[key] = None
        return None

    result = None
    try:
        from rlct.core.newton import (
            newton_nondegenerate,
            newton_multiplicity,
            principal_face_compact,
        )
        P = sum(c * sp.prod([v ** e for v, e in zip(gens, m)])
                for c, m in zip(p.coeffs(), monoms))
        st, _face = newton_nondegenerate(P, gens, timeout_ms=timeout_ms)
        if st == "proved":
            val = _lp_newton_value(monoms, [hj + 1 for hj in h],
                                   backend=backend, hot=True)
            if val != float("inf") and val > 0:
                lam = sp.Rational(val).limit_denominator(10 ** 6)
                # LP は浮動小数で返る (CBC は有効数字 8 桁程度)。有理数に
                # 戻せていなければ厳密値として採用しない。
                # 非退化だけでは足りない: 主面がコンパクトであること
                if (abs(float(lam) - val) <= 1e-7 * max(1.0, val)
                        and principal_face_compact(
                            monoms, [hj + 1 for hj in h], lam) is True):
                    m_ = newton_multiplicity(P, gens, h=list(h))
                    result = (lam, int(m_) if m_ else 1)
    except Exception:
        result = None
    cache[key] = result
    return result


# ----------------------------------------------------------------------
# 例外因子上の非正規交差点の探索 (中心の付け替え)
# ----------------------------------------------------------------------
def _offorigin_centers(chart: Chart, max_solutions: int = 4):
    """例外因子 {x_e = 0} 上で f_rest が非正規交差になる点を探す。

    条件: f_rest = 0 かつ (x_e 以外の) 勾配 = 0。さらに、その点がもとの原点に
    写る (phi(p) = 0) ことを確認する。例外因子でない座標超平面上の点は原点に
    写らないので、局所 RLCT には無関係だからである。
    見つかった点の座標 dict のリストを返す (原点は除く)。
    """
    gens = chart.gens
    f = chart.f_rest()
    exc = [
        v
        for v, kv, hv in zip(gens, chart.k, chart.h)
        if kv > 0 or hv > 0
    ]
    found = []
    for e in exc:
        others = [v for v in gens if v != e]
        g = sp.expand(f.subs({e: 0}))
        if g == 0 or not g.free_symbols:
            continue
        eqs = [g] + [sp.diff(g, v) for v in others]
        try:
            sols = sp.solve(eqs, others, dict=True)
        except Exception:
            continue
        for s in sols[:max_solutions]:
            pt = {e: sp.S.Zero}
            ok = True
            for v in others:
                val = sp.nsimplify(s.get(v, sp.S.Zero))
                if val.free_symbols or val.is_real is False:
                    ok = False
                    break
                pt[v] = val
            if ok and any(pt[v] != 0 for v in others):
                # もとの原点に写る点だけが局所 RLCT に関係する。phi(p) = 0 を確認する。
                # (深さ 0 では phi は恒等写像なので、原点以外は自動的に除外される)
                if not all(sp.simplify(e.subs(pt)) == 0 for e in chart.phi.values()):
                    continue
                if pt not in found:
                    found.append(pt)
    return found


_FACTOR_CACHE: Dict[str, object] = {}

# 因数分解のバックエンド。"auto" は flint があれば flint、なければ sympy。
# "sympy" / "flint" を指定すると固定できる (guard の突き合わせ用)。
FACTOR_BACKEND = "auto"

try:
    import flint as _flint
    _HAS_FLINT = True
except Exception:                                    # pragma: no cover
    _flint = None
    _HAS_FLINT = False

# flint 側で使える上限は sympy よりずっと大きく取れる (実測 60-137 倍)。
_MAX_TERMS_FLINT = 4000


def _flint_factor_list(expr):
    """sympy の factor_list と同じ形 (coeff, [(因子, 重複度), ...]) を
    python-flint の fmpq_mpoly.factor() で返す。

    **健全性の向き**: これは因数分解そのもの (等式変形) で、近似も
    片側だけの判定も入っていない。入力を扱えない場合は None を返し、
    呼び出し側は sympy に落ちる。扱えるのは

      * 生成元が全て互いに異なる名前の Symbol
      * 係数が全て有理数

    の場合だけ。flint の規約 (原始的な整数係数因子・符号は定数側・
    重複度はまとめる) は sympy と一致することを確認済みで、
    並び順だけが違う。guard で全コーパスを sympy と突き合わせている。
    """
    if not _HAS_FLINT:
        return None
    expr = sp.sympify(expr)
    if expr.is_number:
        # 定数は因子を持たない。sympy の factor_list(7) = (7, []) に合わせる。
        c = sp.nsimplify(expr)
        return (c, []) if isinstance(c, sp.Rational) else None
    try:
        p = sp.Poly(expr)
    except Exception:
        return None
    gens = p.gens
    names = []
    for g in gens:
        if not isinstance(g, sp.Symbol):
            return None
        names.append(g.name)
    if len(set(names)) != len(names):
        return None
    if len(p.monoms()) > _MAX_TERMS_FLINT:
        return None
    try:
        d = {}
        for mon, c in zip(p.monoms(), p.coeffs()):
            cr = sp.nsimplify(c) if not isinstance(c, sp.Rational) else c
            if not isinstance(cr, sp.Rational):
                return None
            d[tuple(int(e) for e in mon)] = _flint.fmpq(int(cr.p), int(cr.q))
        if not d:
            return None
        ctx = _flint.fmpq_mpoly_ctx.get(names, _flint.Ordering.lex)
        coeff, facs = ctx.from_dict(d).factor()
    except Exception:
        return None
    try:
        out = []
        for g, mult in facs:
            terms = {}
            for mon, c in zip(g.monoms(), g.coeffs()):
                terms[tuple(int(e) for e in mon)] = sp.Rational(int(c.p),
                                                                int(c.q))
            out.append((sp.Poly.from_dict(terms, *gens).as_expr(), int(mult)))
        c0 = sp.Rational(int(coeff.p), int(coeff.q))
    except Exception:
        return None
    return (c0, out)


def _cached_factor_list(expr, max_terms: int = 80):
    """factor_list はコストが高く、同じ多項式に対して複数回呼ばれるので
    キャッシュする。項数が多いものは因数分解の効果より costs が上回るので
    諦める (単元因子の除去も滑らかな因子の座標化も「できなければ
    ブローアップに回る」だけで正しさには影響しない)。

    python-flint が入っていれば因数分解自体はそちらに回す。これは等式
    変形なので片側だけ健全という話はなく、扱えない入力では None を返して
    sympy に落ちる。sympy 側は参照実装として残し、guard で全コーパスを
    突き合わせている。
    """
    backend = FACTOR_BACKEND
    use_flint = _HAS_FLINT and backend in ("auto", "flint")
    # flint は項数の上限をずっと緩く取れる。sympy に落ちる場合に備えて
    # 従来の上限も見るので、ここでは「どちらでも無理」な場合だけ弾く。
    limit = _MAX_TERMS_FLINT if use_flint else max_terms
    try:
        pe = sp.Poly(expr)
        if len(pe.monoms()) > limit:
            return None
    except Exception:
        pass
    key = sp.srepr(expr)
    if key in _FACTOR_CACHE:
        return _FACTOR_CACHE[key]
    r = None
    if use_flint:
        r = _flint_factor_list(expr)
    if r is None and backend != "flint":
        try:
            n_terms = len(sp.Poly(expr).monoms())
        except Exception:
            n_terms = 0            # Poly に落ちない式は従来どおり素通し
        if n_terms <= max_terms:
            try:
                r = sp.factor_list(expr)
            except Exception:
                r = None
    if len(_FACTOR_CACHE) > 4000:
        _FACTOR_CACHE.clear()
    _FACTOR_CACHE[key] = r
    return r


def _drop_unit_factors(p: sp.Poly) -> Tuple[sp.Poly, sp.Expr]:
    """原点で消えない因子 (単元) を f_rest から取り除く。

    |f|^z の原点における特異性には単元因子は寄与しないので落としてよい。
    これによりブローアップの中心を特異点集合に近づけられ、
    (a1^2+a2^2)(b1^2+b2^2) のような例での無限反復を防げる。
    戻り値は (単元を除いた多項式, 除いた単元)。
    """
    gens = p.gens
    zero = {v: 0 for v in gens}
    r = _cached_factor_list(p.as_expr())
    if r is None:
        return p, sp.S.One
    c, facs = r
    keep, unit = [], sp.Integer(1) * c
    for g, d in facs:
        if g.subs(zero) != 0:
            unit *= g ** d
        else:
            keep.append((g, d))
    if unit == 1 or not keep:
        return p, sp.S.One
    new = sp.expand(sp.prod([g ** d for g, d in keep]))
    return sp.Poly(new, *gens), unit


def _smooth_factor_change(chart: Chart, name: str) -> Optional["Chart"]:
    """f_rest の因子 g が原点で滑らかなら、g 自身を新しい座標に取る。

    g が変数 x_v について 1 次で、その係数 A が原点で非零 (単元)、かつ
    x_v が例外因子に使われていない (k_v = h_v = 0) とき、

        x_v = (x_v' - B) / A        (g = A x_v + B)

    は原点近傍の座標変換で、ヤコビアンは単元 1/A。この変換で g -> x_v'
    となるので、続く正規化で単項式として括り出せる。
    (x - y)^2 や (a1 b1 + a2 b2)^2 のように特異点が正の次元をもつ場合に
    ブローアップの無限反復を回避できる。
    """
    gens = chart.gens
    free = {v for v, kv, hv in zip(gens, chart.k, chart.h) if kv == 0 and hv == 0}
    if not free:
        return None
    _r = _cached_factor_list(chart.f_rest())
    if _r is None:
        return None
    _, facs = _r
    zero = {v: 0 for v in gens}
    for g, d in facs:
        if g.subs(zero) != 0:          # 単元因子は無視
            continue
        for v in gens:
            if v not in free or v not in g.free_symbols:
                continue
            pg = sp.Poly(g, v)
            if pg.degree() != 1:
                continue
            A = pg.coeff_monomial(v)
            B = pg.coeff_monomial(1)
            if sp.simplify(A.subs(zero)) == 0:
                continue               # A が原点で 0 なら単元でない
            sub = {v: (v - B) / A}
            new_expr = sp.cancel(sp.together(chart.f_rest().subs(sub, simultaneous=True)))
            num, den = sp.fraction(new_expr)
            if sp.simplify(den.subs(zero)) == 0:
                continue
            new_poly = sp.Poly(sp.expand(num), *gens)   # den は単元なので落とす
            new_phi = {
                w: sp.cancel(sp.together(e.subs(sub, simultaneous=True)))
                for w, e in chart.phi.items()
            }
            new_unit = sp.cancel(chart.unit.subs(sub, simultaneous=True) / den)
            detail = (f"滑らかな因子の座標化: {v} -> ({v} - ({B}))/({A})"
                      f"  [因子 ({g})^{d} を {v}^{d} に]")
            step = Step("coordchg", detail, new_poly,
                        tuple(chart.k), tuple(chart.h),
                        subs=tuple(sub.items()))
            return Chart(
                name=name,
                poly=new_poly,
                k=list(chart.k),
                h=list(chart.h),
                phi=new_phi,
                unit=new_unit,
                steps=chart.steps + [step],
                depth=chart.depth + 1,
                parent=chart.name,
                entry=len(chart.steps),
            )
    return None


def _recenter(chart: Chart, point: Dict[sp.Symbol, sp.Expr], name: str) -> Chart:
    """point を新しい原点とする平行移動を行った chart を作る。"""
    gens = chart.gens
    shift = {v: v + point[v] for v in gens if point.get(v, 0) != 0}
    new_f = sp.expand(chart.f_rest().subs(shift, simultaneous=True))
    new_poly = sp.Poly(new_f, *gens)
    # (x_j + c_j)^{k_j} は c_j != 0 のとき新しい原点で単元 -> k_j, h_j を落とす
    new_k = [0 if point.get(v, 0) != 0 else kj for v, kj in zip(gens, chart.k)]
    new_h = [0 if point.get(v, 0) != 0 else hj for v, hj in zip(gens, chart.h)]
    new_phi = {v: sp.expand(expr.subs(shift, simultaneous=True)) for v, expr in chart.phi.items()}
    absorbed = sp.prod([(v + point[v]) ** kj
                        for v, kj in zip(gens, chart.k)
                        if point.get(v, 0) != 0])
    new_unit = sp.cancel(chart.unit.subs(shift, simultaneous=True) * absorbed)
    detail = "中心の付け替え: " + ", ".join(f"{v} -> {v} + {c}" for v, c in point.items() if c != 0)
    step = Step("recenter", detail, new_poly, tuple(new_k), tuple(new_h),
                subs=tuple(shift.items()))
    return Chart(
        name=name,
        poly=new_poly,
        k=new_k,
        h=new_h,
        phi=new_phi,
        unit=new_unit,
        steps=chart.steps + [step],
        depth=chart.depth + 1,
        parent=chart.name,
        entry=len(chart.steps),
    )



# ----------------------------------------------------------------------
# 原点以外の中心が「正次元の座標部分空間」を成すときのブローアップ
# ----------------------------------------------------------------------
def hull_center_indices(chart: Chart, points, *, require_vanish: bool = True):
    r"""中心の集合のアフィン包が座標部分空間なら、その中心の添字集合を返す。

    点の付け替えは**原理的に終わらない**。平行移動では不変量が減らず、解消済み
    チャートは `f_rest(0) != 0` で重複度 0 なのに中心では消滅位数が 2 なので、
    付け替えは不変量を **0 -> 2 に上げる**。実測では同じ中心を付け替え続けて
    打ち切りになった。

    実コアで中心の集合を測ると、**4 個の「点」が 1 本の直線に乗っていた**
    (アフィン包の次元 1、固定座標 11 個、固定値はすべて 0、`f_rest` は包の上で
    恒等的に 0)。1 点ずつ付け替えても終わらなかったのはこのためで、正しい中心は
    **包そのもの**(= 部分多様体)である。

    包が「固定値がすべて 0 の座標部分空間」なら、包に沿ったブローアップは
    **中心 `J = 固定添字集合` の通常のブローアップと同一**なので、既存の
    `_weighted_blowup_poly` 系がそのまま使える(Groebner も線形変換も不要)。

    Returns
    -------
    J : 固定された座標の添字 (昇順) か None
        None は「包が座標部分空間でない / 固定値が 0 でない /
        `f_rest` が包の上で消えない」のいずれか。
    """
    if not points:
        return None
    gens = list(chart.gens)
    n = len(gens)
    rows = [[sp.Rational(pt.get(v, 0)) for v in gens] for pt in points]
    fixed, free = [], []
    for j in range(n):
        vals = {r[j] for r in rows}
        if len(vals) == 1:
            if next(iter(vals)) != 0:
                return None            # 固定値が 0 でない (平行移動が必要)
            fixed.append(j)
        else:
            free.append(j)
    if not free or len(fixed) <= 1:
        return None                    # 包が点 (従来の付け替え) / 中心が取れない
    # アフィン包の次元が動く座標の数と一致するか (= 包が座標部分空間)
    if len(rows) > 1:
        D = sp.Matrix([[rows[i][j] - rows[0][j] for j in range(n)]
                       for i in range(1, len(rows))])
        if D.rank() != len(free):
            return None                # 包が座標に沿っていない
    if require_vanish:
        # f_rest が包の上で恒等的に 0 か (中心として正当であるための必要条件)
        sub = {gens[j]: sp.Integer(0) for j in fixed}
        if sp.expand(chart.f_rest().subs(sub, simultaneous=True)) != 0:
            return None
    return sorted(fixed)


# ----------------------------------------------------------------------
# 本体
# ----------------------------------------------------------------------
def resolve_singularities(
    f,
    gens: Optional[Sequence[sp.Symbol]] = None,
    *,
    max_depth: int = 20,
    max_charts: int = 5000,
    recenter: Optional[bool] = None,
    recenter_max_vars: int = 4,
    smooth_coords: bool = True,
    drop_unit_factors: bool = True,
    center: str = "min",
    weighted: bool = False,
    h0: Optional[Sequence[int]] = None,
    prune=True,
    lp_backend: str = "auto",
    keep_tree: bool = True,
    max_tree_nodes: int = 3000,
    newton_fast: bool = True,
    newton_timeout_ms: int = 4000,
    newton_fast_max_terms: int = 60,
    newton_fast_max_vars: int = 24,
    product_split: bool = True,
    lower_bound=None,
    use_cache: bool = True,
    verify_charts: bool = True,
    verify_max_terms: int = 20000,
    verbose: bool = False,
) -> Resolution:
    """多項式 f の原点における特異点をブローアップの反復で解消する。

    Parameters
    ----------
    f : sympy expr
        対象の多項式 (実係数)。原点を含む近傍での局所的な RLCT を計算する。
    gens : list of Symbol, optional
        変数リスト。省略時は sorted(f.free_symbols)。
    max_depth : int
        1 つの chart あたりのブローアップ/付け替えの最大反復回数。
        これを超えても解消できない chart があれば ResolutionFailure。
    max_charts : int
        生成する chart 数の上限 (組合せ爆発への保険)。超えたら例外。
    h0 : list of int, optional
        振幅 x^{h0} を初期値として与える。ブローアップの chart の中の
        局所問題を直接扱いたいときに使う (親の chart から受け継いだ
        ヤコビアンの指数を渡す)。
    weighted : bool
        重み付きブローアップを使う。ニュートン多面体のファセット法線を
        重み w > 0 に取り、x_i = y_i^{w_i}, x_j = y_i^{w_j} y_j とする。
        擬斉次な特異点 (x^3+y^4+z^5 など) が 1 回で単項式化でき、通常の
        ブローアップでは停止しない例が解けるようになる。w_i が偶数の
        chart は実数体では負の側を覆えないので符号 2 通りに分ける。
    center : {'min', 'support'}
        ブローアップの中心の選び方。'min' は零点集合に含まれる最小の
        座標部分空間 (最小ヒッティング集合)、'support' は f_rest に現れる
        変数全体。'min' のほうが正の次元の特異点集合に強い。
    drop_unit_factors : bool
        原点で消えない因子 (単元) を f_rest から落とす。ブローアップの
        中心が特異点集合に近づき、反復回数と chart 数が減る。
    smooth_coords : bool
        f_rest が原点で滑らかな因子をもつとき、その因子自身を座標に取る
        変数変換を試みる (正の次元の特異点集合に対する無限反復を回避)。
    prune : bool or 'ties'
        分枝限定による枝刈りを行う。'ties' にすると、到達済みの最小値と
        同値の部分木も刈る (lambda は正しいまま、位数 m は下限になりうる)。各 chart で
          * 上界 UB: ニュートン多面体 LP (pulp/CBC または scipy) による
            局所 RLCT の上界。大域最小値の上界でもある。
          * 下界 LB: メディアント不等式による部分木の lambda の下界。
        を計算し、LB > (これまでの最良値と UB の最小) なら展開を打ち切る。
        lambda と位数 m は保存される (厳密に > のときだけ枝刈りするため)。
        LB は「各ステップで括り出される order <= 現在の重複度、重複度は増えない、
        かつ残り max_depth 回で解消しきる」という前提で予算を見積もっている。
        max_depth が小さすぎると刈りすぎるが、その場合は上界との矛盾を検出して
        ResolutionFailure(reason='prune-inconsistent') を送出する。
        完全な網羅が必要なら False。
    keep_tree : bool
        走査した chart をすべて記録し、Resolution.to_dot() /
        Resolution.render_tree() で Graphviz の木として描けるようにする。
    max_tree_nodes : int
        木に記録する chart 数の上限。
    lp_backend : {'auto', 'pulp', 'scipy'}
        LP/ILP のバックエンド。'pulp' は CBC などの外部ソルバーを呼ぶ。
        'auto' は探索ループ内では in-process の scipy(HiGHS)、単発の
        呼び出し (newton_rlct, 中心の整数計画) では pulp を優先する。
    newton_fast : bool
        chart ごとにニュートン非退化を判定し、非退化と分かった時点で
        Varchenko の定理で lambda を確定して打ち切る (既定で有効)。
        単元に到達するまでブローアップを続けるより速く、変数が多いほど
        効果が大きい。newton_fast=False で従来どおり単元まで解消する。
        判定は LP + 有限個の Z3 充足不能判定で、真値を変えない
        (非退化を「証明できたとき」だけ採用する)。
    newton_timeout_ms : int
        1 面あたりの Z3 の打ち切り時間。
    newton_fast_max_terms, newton_fast_max_vars : int
        高速パスを試す上限 (これを超える chart では凸包・Z3 のコストが
        見合わないので判定しない)。
    use_cache : bool
        以前に解いた局所データ (k, h, f_rest) の値を rlct_cache から探し、
        当たればその chart を閉じる (既定で有効)。正規化してあるので、
        変数の入れ替え・定数倍・現れない変数の違いは吸収される。
        誤った値の伝搬を防ぐため、当たりは毎回ニュートン LP の上界と
        突き合わせ、コードの指紋が変わったエントリは読み込み時に捨てる。
        rlct_cache.disable() か RLCT_CACHE=off で完全に切れる。
    product_split : bool
        chart の残差 f_rest が **変数の互いに素な因子**の積に分かれるとき、
        局所データ (y^k f_rest, y^h) の積分が完全に分離することを使って
        lambda = min(部分問題の lambda)、位数 = 最小を与える側の和として
        その chart を閉じる (既定で有効)。k, h が何であっても成り立つので
        木のどのノードでも使える (lemmas.py の解説を参照)。
    lower_bound : Rational or None
        lambda の**厳密な大域下界**が分かっているとき渡す
        (例: Aoyagi Lemma 1(1) から得た部分生成元の値、lemmas.py)。
        到達値がこの下界に達したら、どの枝もそれより小さくできないので
        探索を打ち切る。lambda は厳密なままだが、打ち切った時点で
        位数 m は**下限**になりうる (prune='ties' と同じ扱い)。
    recenter : bool or None
        例外因子上の原点以外の非正規交差点を探して中心を付け替えるか。
        None なら変数が recenter_max_vars 以下のときのみ有効。
    verbose : bool
        進行状況を表示する。

    Returns
    -------
    Resolution
    """
    if gens is None:
        gens = sorted(f.free_symbols, key=lambda s: s.name)
    gens = tuple(gens)
    if not gens:
        raise ValueError("変数が指定されていません。")
    n = len(gens)

    if recenter is None:
        recenter = n <= recenter_max_vars

    p0 = _to_poly(f, gens)
    root = Chart(
        name="C0",
        poly=p0,
        k=[0] * n,
        h=([int(v) for v in h0] if h0 is not None else [0] * n),
        phi={v: v for v in gens},
        steps=[Step("init", f"f = {sp.expand(f)}", p0.as_expr(), (0,) * n, (0,) * n)],
        depth=0,
    )

    stack: List[Chart] = [root]
    done: List[Chart] = []
    warnings: List[str] = []
    n_blowups = 0
    n_created = 1
    n_pruned = 0
    n_lp = 0
    nodes: Dict[str, Chart] = {}
    if keep_tree:
        nodes[root.name] = root
    ub_cache: dict = {}
    nd_cache: dict = {}
    ps_cache: dict = {}
    # --- 部分木の値の帳簿 (キャッシュに入れる候補を作る) ---------------
    # 節点 X の局所データ (y^k f_rest, y^h) の原点での RLCT は、X を根と
    # する部分木の chart の最小値に等しい。これを覚えておけば、別の問題で
    # 同じ局所データが現れたときにそのまま使える。
    # ただし (a) 枝刈りが入った部分木は最小値が下限にしかならない、
    # (b) 中心の付け替えが入ると「原点での値」ではなく「箱全体の最小値」に
    # なってしまうので、どちらかが起きた部分木は候補にしない。
    _parent: Dict[str, Optional[str]] = {root.name: None}
    _kids_left: Dict[str, int] = {}
    _best: Dict[str, Optional[Tuple[sp.Rational, int]]] = {}
    _clean: Dict[str, bool] = {}
    _snap: Dict[str, Tuple[tuple, tuple, sp.Poly]] = {}
    cache_candidates: List[tuple] = []

    def _merge(cur, lam, m):
        if lam is sp.oo or lam is None:
            return cur
        if cur is None or lam < cur[0]:
            return (lam, m)
        if lam == cur[0]:
            # chart をまたぐ合流は **max**。zeta = sum_a zeta_a なので、
            # 同じ lambda に同じ位数の極が複数あっても位数は足し算に
            # ならない (互いに素な変数の積に分かれるときだけ足す)。
            return (cur[0], max(cur[1], m))
        return cur

    def _finish(name, lam, m, cl):
        """節点 name が値 (lam, m) で確定したことを親に伝播させる。"""
        while True:
            p = _parent.get(name)
            if p is None:
                return
            _best[p] = _merge(_best.get(p), lam, m)
            _clean[p] = _clean.get(p, True) and cl
            _kids_left[p] = _kids_left.get(p, 1) - 1
            if _kids_left[p] > 0:
                return
            v = _best.get(p)
            if v is None:
                return
            if _clean.get(p, False) and p in _snap:
                kk, hh, pp = _snap[p]
                cache_candidates.append((list(kk), list(hh), pp, v[0], v[1]))
            name, lam, m, cl = p, v[0], v[1], _clean.get(p, False)

    n_cache = 0               # キャッシュで閉じた chart 数
    n_newton = 0              # ニュートン高速パスで閉じた chart 数
    n_newton_tests = 0
    n_product = 0             # 積の分解で閉じた chart 数
    lb_global = (sp.nsimplify(lower_bound) if lower_bound is not None else None)
    lb_stopped = False
    bound = float("inf")      # 大域 lambda の上界 (LP 上界 or 到達値)
    achieved = float("inf")   # 実際に解消済み chart が到達した最小値
    ties_pruned = False
    prune_ties = (prune == "ties")
    prune = bool(prune)
    if prune and _pick_backend(lp_backend, hot=True) == "none":
        prune = False
        warnings.append("LP ソルバー (pulp / scipy) が無いため枝刈りを無効化しました。")

    while stack:
        # 大域下界に到達したら、どの枝もそれより小さくできないので打ち切る。
        # (Aoyagi Lemma 1(1): 部分生成元の lambda <= 全体の lambda)
        if lb_global is not None and achieved <= float(lb_global) * (1 + 1e-12):
            lb_stopped = True
            for rest in stack:
                rest.status = "pruned"
                rest.note = f"大域下界 {lb_global} に到達したので打ち切り"
                if keep_tree and len(nodes) < max_tree_nodes:
                    nodes[rest.name] = rest
            n_pruned += len(stack)
            if verbose:
                print(f"  [lb-stop] 到達値 {achieved} = 大域下界 {lb_global}: "
                      f"残り {len(stack)} chart を打ち切り")
            break

        ch = stack.pop()
        if keep_tree and len(nodes) < max_tree_nodes:
            nodes[ch.name] = ch

        # ---- 1. 正規化 (単項式因子の括り出し) ----------------------
        a, q = _monomial_content(ch.poly)
        if any(a):
            ch.poly = q
            ch.k = [kj + aj for kj, aj in zip(ch.k, a)]
            mono = sp.prod([v ** e for v, e in zip(gens, a)])
            ch.steps.append(
                Step("normalize", f"単項式 {mono} を括り出し", q,
                     tuple(ch.k), tuple(ch.h))
            )

        unit = _is_unit_at_origin(ch.poly)

        # ---- 1.2 単元因子の除去 -----------------------------------
        if not unit and drop_unit_factors:
            q2, u = _drop_unit_factors(ch.poly)
            if u != 1:
                ch.unit = sp.cancel(ch.unit * u)
                ch.poly = q2
                ch.steps.append(
                    Step("normalize", f"単元因子 ({u}) を除去", q2,
                         tuple(ch.k), tuple(ch.h))
                )
                unit = _is_unit_at_origin(ch.poly)

        # ---- 1.4 分枝限定: 上界の更新と枝刈り ---------------------
        if prune:
            ub = _chart_upper_bound(ch.k, ch.poly, ch.h, lp_backend, ub_cache)
            n_lp += 1
            if ub < bound:
                bound = ub
            budget = _poly_order(ch.poly) * max(max_depth - ch.depth, 0)
            lb = _subtree_lower_bound(ch.k, ch.h, budget, recenter)
            if lb is not sp.oo:
                lbf = float(lb)
                # (a) 厳密な枝刈り: 上界より真に大きい -> lambda も m も保存
                cut = lbf > bound * (1 + 1e-9) + 1e-12
                # (b) 同値の枝刈り: 到達済みの値以上 -> lambda は保存、m は下限に
                tie = (not cut) and prune_ties and lbf >= achieved * (1 - 1e-9) - 1e-12
                if cut or tie:
                    n_pruned += 1
                    ch.status = "pruned"
                    ch.note = (f"LB={lb} {'>' if cut else '>='} "
                               f"{bound if cut else achieved:.4g}")
                    ties_pruned = ties_pruned or tie
                    _finish(ch.name, sp.oo, 0, False)
                    if verbose:
                        print(f"  [pruned]   {ch.name}: LB={lb} "
                              f"{'>' if cut else '>='} {bound if cut else achieved:.6f}")
                    continue

        # ---- 1.5 滑らかな因子を座標に取る -------------------------
        if not unit and smooth_coords and ch.depth < max_depth:
            nc = _smooth_factor_change(ch, f"{ch.name}c")
            if nc is not None:
                n_created += 1
                _parent[nc.name] = ch.name
                _kids_left[ch.name] = 1
                _clean[ch.name] = True
                _snap[ch.name] = (tuple(ch.k), tuple(ch.h), ch.poly)
                stack.append(nc)
                if verbose:
                    print(f"  [coordchg] {ch.name}: {nc.steps[-1].detail}")
                continue

        # ---- 2. 中心の付け替え候補 --------------------------------
        # 中心の集合が**正次元の座標部分空間**を成すときは、点の付け替えでは
        # 終わらない (不変量が減らない) ので、包そのものを中心にブローアップする。
        # そのときは `forced_center` に添字集合を入れ、下の 3 でこれを使う。
        recentered = []
        forced_center = None
        if recenter and n <= recenter_max_vars:
            _pts = _offorigin_centers(ch)
            forced_center = hull_center_indices(ch, _pts) if _pts else None
            if forced_center is None:
                for idx, pt in enumerate(_pts):
                    recentered.append(_recenter(ch, pt, f"{ch.name}r{idx}"))
            elif verbose:
                print(f"  [subvar] {ch.name}: 中心 {len(_pts)} 個の包は "
                      f"余次元 {len(forced_center)} の座標部分空間 -> "
                      f"包に沿ってブローアップ")

        # ---- 2.4 キャッシュ ---------------------------------------
        # 以前に (証明付きで) 解いた局所データと同じなら、その値で閉じる。
        # 付け替え候補があるときは使わない (原点以外の寄与を取りこぼす)。
        if not unit and use_cache and not recentered:
            try:
                import rlct.core.rlct_cache as _rc
                hit = _rc.get(ch.k, ch.h, ch.poly, gens)
            except Exception:
                hit = None
            if hit is not None:
                lam_c, m_c = hit
                ch.closed = (lam_c, m_c if m_c else 1, "cache")
                ch.resolved = True
                ch.status = "resolved(cache)"
                if verify_charts:
                    _vok = _verify_chart_identity(
                        f, ch, max_terms=verify_max_terms)
                    if _vok is False:
                        ch.status = "resolved(cache)-unverified"
                        warnings.append(
                            f"{ch.name}: 引き戻しの恒等式 "
                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"
                            "この chart の値 (lambda) は信用できません。")

                ch.note = f"キャッシュ: lambda={lam_c}, m={m_c}"
                ch.steps.append(
                    Step("cache", f"既知の局所データ -> lambda = {lam_c}",
                         ch.poly, tuple(ch.k), tuple(ch.h))
                )
                done.append(ch)
                n_cache += 1
                _finish(ch.name, lam_c, m_c or 1, True)
                achieved = min(achieved, float(lam_c))
                bound = min(bound, float(lam_c))
                if verbose:
                    print(f"  [cache]    {ch.name}: lambda={lam_c}, m={m_c}")
                continue

        # ---- 2.5 ニュートン高速パス -------------------------------
        # f_rest が単元でなくても、局所データ y^k*f_rest が原点で
        # ニュートン非退化なら Varchenko の定理で lambda が厳密に決まる。
        # そこで打ち切れば、単元に到達するまでブローアップを繰り返す必要が
        # 無くなる (変数が増えるほど効く)。
        # 付け替え候補があるときは使わない: 原点以外の寄与を取りこぼすため。
        if (not unit and newton_fast and not recentered
                and len(ch.poly.monoms()) <= newton_fast_max_terms
                and n <= newton_fast_max_vars):
            with _timed("newton_chart"):
                nv = _chart_newton_close(ch.k, ch.poly, ch.h, gens,
                                         backend=lp_backend,
                                         timeout_ms=newton_timeout_ms,
                                         cache=nd_cache)
            n_newton_tests += 1
            if nv is not None:
                lam_c, m_c = nv
                ch.closed = (lam_c, m_c, "newton")
                ch.resolved = True
                ch.status = "resolved(newton)"
                if verify_charts:
                    _vok = _verify_chart_identity(
                        f, ch, max_terms=verify_max_terms)
                    if _vok is False:
                        ch.status = "resolved(newton)-unverified"
                        warnings.append(
                            f"{ch.name}: 引き戻しの恒等式 "
                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"
                            "この chart の値 (lambda) は信用できません。")

                ch.note = f"Newton 非退化: lambda={lam_c}, m={m_c}"
                ch.steps.append(
                    Step("newton", f"ニュートン非退化 -> lambda = {lam_c} (厳密)",
                         ch.poly, tuple(ch.k), tuple(ch.h))
                )
                done.append(ch)
                n_newton += 1
                _finish(ch.name, lam_c, m_c, True)
                achieved = min(achieved, float(lam_c))
                bound = min(bound, float(lam_c))
                if verbose:
                    print(f"  [newton]   {ch.name}: lambda={lam_c}, m={m_c} "
                          f"(非退化なので打ち切り)")
                continue

        # ---- 2.6 積の分解 -----------------------------------------
        # f_rest が変数の互いに素な因子に分かれるなら、局所データの積分が
        # 完全に分離するので、部分問題の値から (lambda, m) が決まる。
        # k, h が何であっても正しいので、木のどのノードでも使える。
        if not unit and product_split and not recentered and n <= 24:
            with _timed("product_split"):
                try:
                    from rlct.closers.lemmas import product_split_value
                    pv = product_split_value(ch.k, ch.poly, ch.h, gens,
                                             cache=ps_cache)
                except Exception:
                    pv = None
            if pv is not None:
                lam_c, m_c = pv
                ch.closed = (lam_c, m_c, "product")
                ch.resolved = True
                ch.status = "resolved(product)"
                if verify_charts:
                    _vok = _verify_chart_identity(
                        f, ch, max_terms=verify_max_terms)
                    if _vok is False:
                        ch.status = "resolved(product)-unverified"
                        warnings.append(
                            f"{ch.name}: 引き戻しの恒等式 "
                            "f(phi(y)) = y^k * unit * f_rest が成立しません。"
                            "この chart の値 (lambda) は信用できません。")

                ch.note = f"変数が互いに素な因子の積: lambda={lam_c}, m={m_c}"
                ch.steps.append(
                    Step("product", f"互いに素な因子に分解 -> lambda = {lam_c}",
                         ch.poly, tuple(ch.k), tuple(ch.h))
                )
                done.append(ch)
                n_product += 1
                _finish(ch.name, lam_c, m_c, True)
                achieved = min(achieved, float(lam_c))
                bound = min(bound, float(lam_c))
                if verbose:
                    print(f"  [product]  {ch.name}: lambda={lam_c}, m={m_c}")
                continue

        # ---- 3. 原点で単元 -> この chart は解消済み -----------------
        # 付け替え候補があっても、原点近傍の寄与は正当なので done に入れる
        # (入れないと lambda を過大評価する)。
        if unit and (recentered or forced_center is not None):
            done.append(ch)
            lam_c, m_c = ch.local_rlct()
            if lam_c is not sp.oo:
                achieved = min(achieved, float(lam_c))
                bound = min(bound, float(lam_c))
            ch.status = "resolved+recenter"
            _parent[f"{ch.name}#own"] = ch.name
            _kids_left[ch.name] = len(recentered) + 1
            _clean[ch.name] = False       # 付け替えは「原点での値」ではない
            _snap[ch.name] = (tuple(ch.k), tuple(ch.h), ch.poly)
            _finish(f"{ch.name}#own", lam_c, m_c, False)
            if verbose:
                print(f"  [resolved] {ch.name}: lambda={lam_c}, m={m_c}"
                      f" (+ 付け替え {len(recentered)} 件)")

        if unit and not recentered and forced_center is None:
            ch.resolved = True
            ch.status = "resolved"
            if verify_charts:
                _vok = _verify_chart_identity(
                    f, ch, max_terms=verify_max_terms)
                if _vok is False:
                    ch.status = "resolved-unverified"
                    warnings.append(
                        f"{ch.name}: 引き戻しの恒等式 "
                        "f(phi(y)) = y^k * unit * f_rest が成立しません。"
                        "この chart の値 (lambda) は信用できません。")
                elif _vok is None:
                    warnings.append(
                        f"{ch.name}: f が大きすぎるので引き戻しの恒等式を"
                        "検証しませんでした (verify_max_terms 超)。")
            done.append(ch)
            lam_c, m_c = ch.local_rlct()
            if lam_c is not sp.oo:
                achieved = min(achieved, float(lam_c))
                bound = min(bound, float(lam_c))   # 到達値で incumbent を更新
            _finish(ch.name, lam_c, m_c, True)
            if verbose:
                print(f"  [resolved] {ch.name}: lambda={lam_c}, m={m_c}")
            continue

        # ---- 4. 反復回数 / 無限反復のチェック ----------------------
        key = sp.srepr(ch.poly.as_expr())
        if key in ch.seen:
            raise ResolutionFailure(
                f"chart {ch.name} で同じ残差 f_rest = {ch.f_rest()} が再び現れました。"
                " 原点中心のブローアップでは解消できません "
                "(中心の取り方を変えるか、newton_rlct で検算してください)。",
                chart=ch,
                reason="no-progress",
            )
        ch.seen = ch.seen | {key}

        if ch.depth >= max_depth:
            lb_now = _subtree_lower_bound(ch.k, ch.h, 0, False)
            msg = (f"chart {ch.name} は {max_depth} 回の反復では解消できませんでした。"
                   f" 残差 f_rest = {ch.f_rest()}  (k={tuple(ch.k)}, h={tuple(ch.h)})")
            if bound != float("inf"):
                msg += (f" / 現時点で得られている評価: lambda <= {bound:.6g}"
                        f" (この chart の下界 {lb_now})")
            msg += " / max_depth を増やすか、center を変えるか、newton_rlct() で検算してください。"
            ch.status = "failed"
            raise ResolutionFailure(msg, chart=ch, reason="max_depth",
                                    bound=(None if bound == float("inf") else bound),
                                    lower=lb_now, nodes=dict(nodes))

        # 付け替え chart を積む
        if recentered and ch.name not in _kids_left:
            _kids_left[ch.name] = len(recentered)
            _clean[ch.name] = False
            _snap[ch.name] = (tuple(ch.k), tuple(ch.h), ch.poly)
        for rc in recentered:
            n_created += 1
            _parent[rc.name] = ch.name
            ch.status = "recenter" if ch.status == "internal" else ch.status
            stack.append(rc)
        if unit:
            # 原点自身は解消済みだが、他の点のために付け替え chart のみ続行
            continue

        # ---- 5. ブローアップ --------------------------------------
        J = (forced_center if forced_center is not None else
             (_min_center(ch.poly, backend=lp_backend) if center == "min"
              else _support_indices(ch.poly)))
        if len(J) <= 1:
            # 1 変数しか現れないのに単元でない -> 正規化で単項式化済みのはず
            raise ResolutionFailure(
                f"chart {ch.name} でブローアップの中心を取れません: f_rest = {ch.f_rest()}",
                chart=ch,
                reason="degenerate-center",
            )

        # 重み付きブローアップの重み (weighted=False なら全部 1 = 通常のもの)
        w = [1] * n
        if weighted:
            # 擬斉次性は連立一次方程式で厳密に判定できる (invariants.py)。
            # LP 由来の候補に頼らずに済むので、まずこちらを試す。
            try:
                from rlct.core.invariants import quasihomogeneous_weights
                qh = quasihomogeneous_weights(ch.poly.as_expr(), gens)
            except Exception:
                qh = None
            if qh and any(v != 1 for v in qh[0]) and max(qh[0]) <= 500:
                w = list(qh[0])
            cand = None if w != [1] * n else _newton_weight(ch.poly)
            if cand and any(c != 1 for c in cand):
                degs = {sum(c * e for c, e in zip(cand, m))
                        for m in ch.poly.monoms()}
                rule = weighted if isinstance(weighted, str) else "quasihom"
                if rule == "always":
                    w = cand
                elif rule == "initial":
                    # 重み最小の部分 (initial form) が単項式でなければ使う。
                    # 単項式なら重み付きにしても新しい情報が出ない。
                    d0 = min(degs)
                    n_init = sum(1 for m in ch.poly.monoms()
                                 if sum(c * e for c, e in zip(cand, m)) == d0)
                    if n_init >= 2:
                        w = cand
                elif len(degs) == 1:
                    # 既定: f_rest が w について擬斉次なときだけ使う
                    w = cand
        chart_ids = []
        for i in J:
            # w_i が偶数だと y_i -> y_i^{w_i} は負の側を覆えないので符号 2 通り
            for sgn in ((1,) if w[i] % 2 == 1 else (1, -1)):
                chart_ids.append((i, sgn))

        children: List[Tuple[sp.Rational, Chart]] = []
        for i, sgn in chart_ids:
            n_created += 1
            if n_created > max_charts:
                raise ResolutionFailure(
                    f"chart 数が上限 {max_charts} を超えました "
                    f"(変数 {n} 個の組合せ爆発)。max_charts を上げるか変数を減らしてください。",
                    chart=ch,
                    reason="max_charts",
                )
            new_poly = _weighted_blowup_poly(ch.poly, i, J, w, sgn)
            new_k = _weighted_pushforward(ch.k, i, J, w)
            new_h = _weighted_pushforward(ch.h, i, J, w)
            new_h[i] += sum(w[j] for j in J) - 1   # ヤコビアン y_i^{sum w - 1}
            sub = {gens[j]: gens[i] ** w[j] * gens[j] for j in J if j != i}
            if w[i] != 1 or sgn < 0:
                sub[gens[i]] = sgn * gens[i] ** w[i]
            new_phi = {v: sp.expand(e.subs(sub, simultaneous=True)) for v, e in ch.phi.items()}
            new_unit = sp.cancel(ch.unit.subs(sub, simultaneous=True)) \
                if ch.unit != 1 else sp.S.One
            if sgn < 0 and ch.k[i] % 2 == 1:
                new_unit = -new_unit
            wtxt = "" if all(w[j] == 1 for j in J) else f" 重み {[w[j] for j in J]}"
            stxt = "" if sgn > 0 else " (符号 -)"
            detail = (
                f"blow-up 中心 {{{', '.join(str(gens[j]) for j in J)} = 0}}{wtxt}{stxt}, "
                f"chart {gens[i]}: "
                + ", ".join(f"{gens[j]} -> {gens[i]}^{w[j]}*{gens[j]}"
                            for j in J if j != i)
                + (f", {gens[i]} -> {'-' if sgn < 0 else ''}{gens[i]}^{w[i]}"
                   if (w[i] != 1 or sgn < 0) else "")
            )
            child = Chart(
                name=f"{ch.name}-{gens[i]}{'m' if sgn < 0 else ''}",
                poly=new_poly,
                k=new_k,
                h=new_h,
                phi=new_phi,
                unit=new_unit,
                steps=ch.steps + [Step("blowup", detail, new_poly,
                                       tuple(new_k), tuple(new_h),
                                       subs=tuple(sub.items()),
                                       center=tuple(gens[j] for j in J),
                                       weights=tuple(w[j] for j in J))],
                depth=ch.depth + 1,
                seen=ch.seen,      # ブローアップの系列でのみ無限反復を検出
                parent=ch.name,
                entry=len(ch.steps),
            )
            # 見込み値 (小さいほど大域最小を早く更新できる) で並べ替える
            est = _subtree_lower_bound(new_k, new_h, 0, False)
            children.append((est if est is not sp.oo else sp.Integer(10) ** 9, child))
        # DFS スタックなので、有望なものが最後に push されるよう降順で積む
        _kids_left[ch.name] = _kids_left.get(ch.name, 0) + len(children)
        _clean.setdefault(ch.name, True)
        _snap.setdefault(ch.name, (tuple(ch.k), tuple(ch.h), ch.poly))
        for _, child in sorted(children, key=lambda t: -t[0]):
            _parent[child.name] = ch.name
            stack.append(child)
        ch.status = "blowup"
        n_blowups += 1
        if verbose:
            print(f"  [blowup {n_blowups}] {ch.name} depth={ch.depth} "
                  f"center={[str(gens[j]) for j in J]} f_rest={ch.f_rest()}")

    # ---- RLCT の集約 ---------------------------------------------
    lam = sp.oo
    mult = 0
    for c in done:
        l, m = c.local_rlct()
        if l < lam:
            lam, mult = l, m
        elif l == lam:
            mult = max(mult, m)
    # --- 枝刈りの整合性チェック ------------------------------------
    # LB の予算 M は「残り max_depth 回で解消しきる」ことを前提にしている。
    # max_depth が小さすぎると、本来なら解消できない (= 例外になるべき) 枝まで
    # 刈ってしまい、誤った lambda を返しうる。上界 bound と矛盾したら失敗扱いにする。
    if n_pruned and (lam is sp.oo
                     or (bound != float("inf")
                         and float(lam) > bound * (1 + 1e-6) + 1e-9)):
        raise ResolutionFailure(
            f"枝刈りの結果が上界と矛盾しています (lambda={lam}, 上界={bound})。"
            " 下界の予算が max_depth に依存しているため、max_depth が小さすぎると"
            " 解消できない枝まで刈ってしまいます。max_depth を増やすか"
            " prune=False にしてください。",
            reason="prune-inconsistent", bound=(None if bound == float("inf") else bound),
            nodes=dict(nodes))

    # 部分木の帳簿の自己検査: 根の部分木の値は集計した (lambda, m) に
    # 一致しなければならない。ずれていたら帳簿のバグなので候補を全部捨てる。
    _root_v = _best.get(root.name)
    if cache_candidates:
        if _kids_left.get(root.name, 0) != 0 or _root_v is None:
            cache_candidates = []
        elif (_root_v[0] != lam or _root_v[1] != mult):
            warnings.append(
                f"部分木の帳簿が集計と一致しません "
                f"({_root_v} != ({lam}, {mult}))。キャッシュ候補を破棄しました。")
            cache_candidates = []

    if lam is sp.oo:
        warnings.append("f は原点で消えていません (lambda = oo)。")

    if lb_stopped:
        warnings.append(
            f"大域下界 {lb_global} に到達した時点で探索を打ち切りました。"
            "lambda は厳密ですが、位数 m は下限 (真の値以下) の可能性があります。"
        )
    if ties_pruned:
        warnings.append(
            "prune='ties': 同値の部分木を枝刈りしました。lambda は正しいですが、"
            "位数 m は下限 (真の値以下) の可能性があります。"
        )
    # recenter は `recenter and n <= recenter_max_vars` で門前払いされるので、
    # フラグだけ見た警告では「True にしたのに探索が一度も走っていない」場合を
    # 取りこぼす。2026-12-02 にこれで誤読したため、実際に適用可能だったかを見る。
    _rc_gated = bool(recenter) and n > recenter_max_vars
    if (not recenter) or _rc_gated:
        if _rc_gated:
            warnings.append(
                f"recenter=True ですが変数 {n} 本が recenter_max_vars="
                f"{recenter_max_vars} を超えるため、**原点以外の中心の付け替えは"
                "一度も実行されていません**。例外因子上の原点以外に非正規交差点"
                "が残る場合、lambda を過大評価している可能性があります。"
                " recenter_max_vars を上げてください。"
            )
        else:
            warnings.append(
                "recenter=False: 例外因子上の原点以外に非正規交差点が残る場合、"
                "lambda を過大評価している可能性があります。"
            )


    return Resolution(
        f=sp.expand(f),
        gens=gens,
        charts=done,
        rlct=lam,
        multiplicity=mult,
        n_blowups=n_blowups,
        n_pruned=n_pruned,
        n_lp=n_lp,
        n_newton=n_newton,
        n_newton_tests=n_newton_tests,
        n_product=n_product,
        n_cache=n_cache,
        cache_candidates=cache_candidates,
        warnings=warnings,
        nodes=nodes,
    )


# ----------------------------------------------------------------------
# Graphviz による chart 木の可視化
# ----------------------------------------------------------------------
_STATUS_STYLE = {
    "resolved": ("#d8f0d8", "解消済み"),
    "resolved+recenter": ("#d8f0d8", "解消済み + 付け替え"),
    "resolved(newton)": ("#cde8f7", "Newton 非退化で打ち切り"),
    "resolved(product)": ("#cdf7e8", "互いに素な因子の積に分解"),
    "resolved(cache)": ("#f7f0cd", "キャッシュ"),
    "pruned":   ("#e6e6e6", "枝刈り"),
    "failed":   ("#f7cccc", "未解消"),
    "blowup":   ("#ffffff", "ブローアップ"),
    "coordchg": ("#e8e8ff", "座標変換"),
    "recenter": ("#fff0d8", "中心の付け替え"),
    "internal": ("#ffffff", ""),
}


def _esc(t: str) -> str:
    """DOT のラベル用にエスケープする (行末は \\l で左寄せ)。"""
    return (str(t).replace("\\", "\\\\").replace('"', '\\"')
            .replace("{", "\\{").replace("}", "\\}")
            .replace("<", "\\<").replace(">", "\\>")
            .replace("|", "\\|"))


def _short(expr, limit: int) -> str:
    if isinstance(expr, sp.Poly):
        expr = expr.as_expr()
    t = sp.sstr(expr)
    if limit and len(t) > limit:
        t = t[:limit - 3] + "..."
    return t


def _node_label(ch: "Chart", limit: int, show_exprs: bool) -> str:
    """1 つの chart のラベル。ブローアップ前後・中心・正規化前後を書き込む。"""
    L = [f"{ch.name}  (depth={ch.depth})"]
    steps = ch.own_steps()
    entry = next((s for s in steps
                  if s.kind in ("blowup", "coordchg", "recenter", "init")), None)
    norms = [s for s in steps if s.kind == "normalize"]

    if entry is not None:
        L.append(_esc(_short(entry.detail, limit)))
        if show_exprs and entry.kind != "init":
            tag = {"blowup": "blow-up 後", "coordchg": "座標変換後",
                   "recenter": "平行移動後"}[entry.kind]
            L.append(f"{tag}: {_esc(_short(entry.f_rest, limit))}")
    for s in norms:
        L.append(_esc(_short(s.detail, limit)))
        if show_exprs:
            L.append(f"正規化後: {_esc(_short(s.f_rest, limit))}")
    if show_exprs and not steps:
        L.append(f"f_rest: {_esc(_short(ch.f_rest(), limit))}")

    L.append(f"k={tuple(ch.k)}  h={tuple(ch.h)}")
    if ch.status == "resolved":
        lam, m = ch.local_rlct()
        L.append(f"単元 -> lambda={lam}, m={m}")
    else:
        note = _STATUS_STYLE.get(ch.status, ("", ""))[1]
        if note:
            L.append(f"[{note}]" + (f" {_esc(ch.note)}" if ch.note else ""))
    return "\\l".join(L) + "\\l"


def charts_to_dot(nodes: Dict[str, "Chart"], *, title: str = "",
                  max_expr_len: int = 90, show_exprs: bool = True,
                  rankdir: str = "TB", highlight=None) -> str:
    """chart の場合分けを Graphviz の DOT 形式で書き出す。

    各ノードには
      * ブローアップの中心と chart (どの変数で割ったか)
      * ブローアップ (あるいは座標変換・平行移動) 直後の式
      * 正規化で括り出した単項式と、正規化後の式
      * その時点の指数ベクトル k, h
      * 解消済みなら lambda と位数、枝刈り/未解消ならその印
    を書き込む。max_expr_len で式の表示長を切る (0 で無制限)。
    """
    lines = ["digraph resolution {",
             f'  rankdir={rankdir};',
             '  node [shape=box, style="rounded,filled", fontname="monospace",'
             ' fontsize=9];',
             '  edge [fontname="monospace", fontsize=9];']
    if title:
        lines.append(f'  label="{_esc(title)}"; labelloc=t; fontsize=12;')
    if highlight is None:
        hl = set()
    elif isinstance(highlight, str):
        hl = {highlight}
    else:
        hl = set(highlight)
    ids = {name: f"n{i}" for i, name in enumerate(sorted(nodes))}
    for name, ch in sorted(nodes.items()):
        color = _STATUS_STYLE.get(ch.status, ("#ffffff", ""))[0]
        pen = ', penwidth=3, color="#cc3333"' if name in hl else ""
        lines.append(f'  {ids[name]} [label="{_node_label(ch, max_expr_len, show_exprs)}"'
                     f', fillcolor="{color}"{pen}];')
    for name, ch in sorted(nodes.items()):
        if ch.parent and ch.parent in ids:
            kind = next((s.kind for s in ch.own_steps()
                         if s.kind in ("blowup", "coordchg", "recenter")), "")
            elabel = {"blowup": name.rsplit("-", 1)[-1], "coordchg": "座標変換",
                      "recenter": "中心付け替え"}.get(kind, "")
            lines.append(f'  {ids[ch.parent]} -> {ids[name]}'
                         + (f' [label="{_esc(elabel)}"];' if elabel else ";"))
    lines.append("}")
    return "\n".join(lines)


def render_charts(nodes: Dict[str, "Chart"], *, path: str = "resolution_tree",
                  fmt: str = "png", view: bool = False, **kw):
    """DOT を書き出し、可能なら画像に変換する。

    graphviz パッケージがあればそれを使い、無ければ dot コマンドを呼ぶ。
    どちらも無ければ .dot ファイルだけ書いてそのパスを返す。
    """
    import shutil
    import subprocess

    dot = charts_to_dot(nodes, **kw)
    dot_path = path if path.endswith(".dot") else path + ".dot"
    with open(dot_path, "w", encoding="utf-8") as fh:
        fh.write(dot)
    try:
        import graphviz  # type: ignore
        src = graphviz.Source(dot, filename=path, format=fmt)
        return src.render(cleanup=True, view=view)
    except Exception:
        pass
    if shutil.which("dot"):
        out = (path if path.endswith("." + fmt) else path + "." + fmt)
        subprocess.run(["dot", f"-T{fmt}", dot_path, "-o", out], check=True)
        return out
    return dot_path


# ----------------------------------------------------------------------
# ニュートン多面体によるクロスチェック (非退化な f に対して厳密)
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# デモ
# ----------------------------------------------------------------------
def _demo():
    import time

    x, y, z = sp.symbols("x y z", real=True)
    a1, a2, b1, b2 = sp.symbols("a1 a2 b1 b2", real=True)
    w = sp.symbols("w0:4", real=True)
    R = sp.Rational

    examples = [
        ("x^2 + y^2", x**2 + y**2, (x, y), R(1)),
        ("x^2 y^2", x**2 * y**2, (x, y), R(1, 2)),
        ("(x - y)^2", (x - y) ** 2, (x, y), R(1, 2)),
        ("x^2 + y^3", x**2 + y**3, (x, y), R(5, 6)),
        ("(x^2 - y^3)^2", (x**2 - y**3) ** 2, (x, y), R(5, 12)),
        ("x^2 + y^3 + z^4", x**2 + y**3 + z**4, (x, y, z), R(1,2)+R(1,3)+R(1,4)),
        ("x^2y^2 + y^2z^2 + z^2x^2", x**2*y**2 + y**2*z**2 + z**2*x**2, (x, y, z), R(3, 4)),
        ("(xy + z^2)^2", (x * y + z**2) ** 2, (x, y, z), R(1, 2)),
        ("(a1b1 + a2b2)^2", (a1*b1 + a2*b2) ** 2, (a1, a2, b1, b2), R(1, 2)),
        ("||a b^T||^2 (2x2)",
         sum((ai * bj) ** 2 for ai in (a1, a2) for bj in (b1, b2)),
         (a1, a2, b1, b2), R(1)),
    ]
    print("=== 例題 (lambda / 位数 m / chart 数 / 枝刈り数) " + "=" * 24)
    for label, f, g, expect in examples:
        res = resolve_singularities(f, g)
        mark = "OK" if res.rlct == expect else f"期待値 {expect} と不一致!"
        print(f"  {label:<26} lambda={str(res.rlct):<7} m={res.multiplicity}"
              f"  charts={len(res.charts):<3} pruned={res.n_pruned:<4} {mark}")

    print("\n=== 分枝限定の効果 " + "=" * 41)
    bench = [
        ("x^2+y^3+z^7", x**2 + y**3 + z**7, (x, y, z), 30),
        ("x^3+y^4+z^5", x**3 + y**4 + z**5, (x, y, z), 30),
        ("w0^2+w1^3+w2^4+w3^5", sum(v ** (i + 2) for i, v in enumerate(w)), w, 30),
    ]
    for label, f, g, md in bench:
        print(f"  {label}")
        for mode in (False, True, "ties"):
            st = time.time()
            try:
                r = resolve_singularities(f, g, max_depth=md, prune=mode)
                print(f"    prune={str(mode):<5}: lambda={str(r.rlct):<7} m={r.multiplicity}"
                      f" charts={len(r.charts):<4} pruned={r.n_pruned:<5}"
                      f" LP={r.n_lp:<5} {time.time()-st:5.1f}s")
            except ResolutionFailure as e:
                print(f"    prune={str(mode):<5}: ResolutionFailure({e.reason})"
                      f"  暫定上界 lambda <= {e.bound}  この chart の下界 {e.lower}"
                      f"  {time.time()-st:5.1f}s")

    print("\n=== LP バックエンドの比較 (newton_rlct) " + "=" * 21)
    for label, f, g in [("x^2+y^3", x**2 + y**3, (x, y)),
                        ("x^3+y^4+z^5", x**3 + y**4 + z**5, (x, y, z)),
                        ("(xy+z^2)^2", (x*y + z**2) ** 2, (x, y, z))]:
        vals = {}
        for be in ("pulp", "scipy"):
            try:
                vals[be] = newton_rlct(f, g, backend=be)
            except Exception as e:
                vals[be] = f"(不可: {e})"
        blow = resolve_singularities(f, g, prune="ties").rlct
        note = "" if blow == vals.get("pulp") else "   <- 実数体上で退化 (blow-up 側が正しい)"
        print(f"  {label:<14} pulp/CBC: {str(vals['pulp']):<7} scipy: {str(vals['scipy']):<7}"
              f" blow-up: {blow}{note}")
    xs = sp.symbols("x0:40", real=True)
    st = time.time()
    v = newton_rlct(sum(vv ** 2 for vv in xs), xs)
    print(f"  40 変数 sum x_i^2: newton_rlct = {v} ({time.time()-st:.2f}s, LP なので高速)")

    print("\n=== 中心の選択 (最小ヒッティング集合 = 0-1 整数計画) " + "=" * 12)
    ys = sp.symbols("y0:20", real=True)
    st = time.time()
    r = resolve_singularities(sum(vv ** 2 for vv in ys), ys, prune=True)
    print(f"  20 変数 sum y_i^2: lambda={r.rlct} charts={len(r.charts)} "
          f"pruned={r.n_pruned} {time.time()-st:.2f}s")

    print("\n=== 履歴の例: f = (x*y + z^2)^2 " + "=" * 29)
    resolve_singularities((x * y + z**2) ** 2, (x, y, z)).print_report(only_minimal=True)

    print("\n=== 重み付きブローアップ " + "=" * 38)
    for label, f, g in [("x^3+y^4+z^5", x**3 + y**4 + z**5, (x, y, z)),
                        ("x^2+y^3+z^7", x**2 + y**3 + z**7, (x, y, z))]:
        for wt in (False, True):
            st = time.time()
            try:
                r = resolve_singularities(f, g, weighted=wt, prune=False,
                                          max_depth=20)
                print(f"  {label:<12} weighted={str(wt):<5}: lambda={r.rlct}"
                      f" charts={len(r.charts):<4} {time.time()-st:5.2f}s")
            except ResolutionFailure as e:
                print(f"  {label:<12} weighted={str(wt):<5}: "
                      f"ResolutionFailure({e.reason}) {time.time()-st:5.2f}s")

    print("\n=== Graphviz で chart の場合分けを木に描く " + "=" * 20)
    for label, f, g, kw in [("x2_y3", x**2 + y**3, (x, y), dict(prune=False)),
                            ("x2_y3_z4", x**2 + y**3 + z**4, (x, y, z), {})]:
        res = resolve_singularities(f, g, **kw)
        try:
            out = res.render_tree(f"tree_{label}", "png")
            print(f"  {label}: {out}  (ノード {len(res.nodes)}, "
                  f"枝刈り {res.n_pruned})")
        except Exception as e:            # graphviz が無い環境
            with open(f"tree_{label}.dot", "w") as fh:
                fh.write(res.to_dot())
            print(f"  {label}: tree_{label}.dot を書き出しました ({e})")

    print("\n=== 解消できない場合は例外 " + "=" * 34)
    try:
        resolve_singularities(x**2 + y**7, (x, y), max_depth=2, prune=False)
    except ResolutionFailure as e:
        print(f"  x^2+y^7 (max_depth=2) -> ResolutionFailure(reason={e.reason!r})")
        print(f"    {str(e)[:180]}...")
        try:
            print(f"    途中までの木: "
                  f"{e.render_tree('tree_failed', 'png', highlight=e.chart.name)}")
        except Exception:
            pass


if __name__ == "__main__":
    _demo()
