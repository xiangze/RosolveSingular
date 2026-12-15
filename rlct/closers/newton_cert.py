r"""newton_cert.py — τ の上界を**等号**に変える証明書(規模に耐える Newton 非退化)

問題
----
`core_cap.tau_cap()` の τ は λ の健全な**上界**だが、等号かどうかは
Newton 非退化性に依る。既存の `newton.newton_nondegenerate` は

- **全ての compact face を列挙**する必要があり、12 次元の凸包は原理的に無理
  (実機で 257,566 facets の末に QH6347、27k 点)
- 各 face で `∇f_γ = 0` のトーラス解の非存在を示す必要がある

ため、実スケールでは常に `unknown` を返していた(12 変数コアで 2108 項 /
1643 項、242 秒 / 157 秒、両座標系とも `unknown`)。**τ が厳密な点でさえ
それを証明できなかった。**

本モジュールの方針
------------------
面を列挙しない。**τ の LP が選ぶ重み一つ**で済ませる。

`w > 0` を LP 最適重み、`d = min_j d_j(w)`、`k_i = 2d/w_i` と置き

    Q = Σ_{i : w_i > 0} z_i^{k_i}

とすると `λ(Q) = Σ_i 1/k_i = Σw/(2d) = τ`(`sos_cert.lambda_of_monomial_sum`)。
ここで

    in_w(K) − c·Q が平方和   (c > 0 の有理数)

を `sos_cert` で**厳密に**示せれば、以下が従う。

  1. `in_w(K) ≥ c·Q` が全点で成立。
  2. `K = in_w(K) + (w-次数が 2d より高い項)` なので、`Q = 1` の
     コンパクトな切片の上で剰余は一様に `o(t^{2d})`。よって原点の近傍で
     `K ≥ (c/2)·Q`。
  3. `{K ≤ ε} ⊆ {Q ≤ 2ε/c}` で `Vol{Q ≤ δ} = C δ^{Σ 1/k_i}` なので
     `λ(K) ≥ Σ 1/k_i = τ`。
  4. τ は上界でもあるから **λ = τ**(厳密)。

計算量は「LP 1 回 + 初期形式 1 個の SOS」で、凸包も Gröbner も要らない。

いつ失敗するか(これは実装の不備ではない)
------------------------------------------
`in_w(K)` が `Q > 0` の点で 0 になると `c > 0` は原理的に不可能で、
`sos_cert` が**その点を反例として返す**。これは真に退化している場合で、
扇の細分(本来の Varchenko の機構)が必要になる。我々の (3,3,3) コアは
まさにこれに当たる: LP 最適重みは横断方向 4 変数に 1、残り 12 変数
(退化部分空間 `L` を含む)に 0 で、`in_w(K)` は `L` 方向を 0 にすると
恒等的に消える。つまり

> **「この経路で unknown」は「τ が厳密でない」ではなく
> 「一つの重みでは証明できない」である。** 区別して報告する。

API
---
`newton_exact(gens, variables, ...) -> NewtonCert`
    τ を計算し、上の証明書を試す。`exact=True` なら λ = τ が確定。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .sos_cert import SOSResult, lambda_of_monomial_sum, sos_minorant

__all__ = ["NewtonCert", "tau_weights", "initial_form", "newton_exact",
           "self_check"]


# ----------------------------------------------------------------------

@dataclass
class NewtonCert:
    tau: sp.Rational
    exact: bool = False
    lam: Optional[sp.Rational] = None       # exact なら λ = tau
    weights: Dict[sp.Symbol, sp.Rational] = field(default_factory=dict)
    d: sp.Rational = sp.Integer(1)
    ks: Dict[sp.Symbol, int] = field(default_factory=dict)
    sos: Optional[SOSResult] = None
    status: str = ""                        # 'exact' | 'degenerate' | 'unknown'
    reason: str = ""
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        L = ["######## Newton / τ 証明書 ########"]
        L.append(f"  τ = {self.tau}  (健全な上界)")
        w = {str(k): str(v) for k, v in self.weights.items() if v != 0}
        L.append(f"  LP 最適重み (非零のみ): {w}")
        L.append(f"  d = min_j d_j(w) = {self.d}")
        if self.ks:
            L.append(f"  minorant の指数 k_i = 2d/w_i: "
                     f"{ {str(k): v for k, v in self.ks.items()} }")
        if self.status == "exact":
            L.append(f"  **λ = τ = {self.lam} が確定** "
                     f"(c = {self.sos.c} の SOS 証明書、有理数で検算済み)")
        elif self.status == "degenerate":
            L.append("  **真に退化**: in_w(K) が Q > 0 の点で 0 になる。")
            L.append("    この重みでは下界は作れない (扇の細分が必要)。")
            if self.sos is not None and self.sos.witness:
                ww = {str(k): str(v) for k, v in self.sos.witness.items()
                      if v != 0}
                L.append(f"    反例: {ww}")
        else:
            L.append(f"  **unknown**: {self.reason}")
            L.append("    τ が厳密でないことの証明ではない。")
        for n in self.notes:
            L.append(f"  - {n}")
        return "\n".join(L)


# ----------------------------------------------------------------------
# τ の LP (core_cap と同じ定式化。ここでは重み w も返す)
# ----------------------------------------------------------------------

def tau_weights(gens, variables, *, verbose: bool = False):
    r"""τ の LP を解いて `(tau, w, d)` を返す。

        minimize Σ w_i   s.t.  <w, α> ≥ 1  ∀α ∈ mon(g_j) ∀j,  w ≥ 0
        τ = (Σ w) / 2     (正規化 min_j d_j(w) = 1 の下で)

    体積の下界から出るので τ は**無条件に健全な上界**。
    """
    variables = list(variables)
    n = len(variables)
    rows = []
    for g in gens:
        P = sp.Poly(sp.expand(g), *variables)
        for m in P.monoms():
            if any(m):
                rows.append([int(e) for e in m])
    if not rows:
        return sp.oo, {v: sp.Integer(0) for v in variables}, sp.Integer(1)
    # scipy の linprog で解き、有理数に丸めてから制約を厳密に検算する
    import numpy as np
    from scipy.optimize import linprog
    A = -np.array(rows, dtype=float)
    b = -np.ones(len(rows))
    res = linprog(np.ones(n), A_ub=A, b_ub=b, bounds=[(0, None)] * n,
                  method="highs")
    if not res.success:
        return sp.oo, {v: sp.Integer(0) for v in variables}, sp.Integer(1)
    w = [sp.Rational(Fraction(float(x)).limit_denominator(10 ** 6))
         for x in res.x]
    # 厳密に制約を満たすまで少しだけ持ち上げる (健全性のため上向きに丸める)
    for _ in range(40):
        worst = min((sum(wi * e for wi, e in zip(w, row)) for row in rows),
                    default=sp.Integer(1))
        if worst >= 1:
            break
        w = [wi / worst for wi in w]
    d = min((sum(wi * e for wi, e in zip(w, row)) for row in rows),
            default=sp.Integer(1))
    tau = sp.Rational(sum(w), 1) / (2 * d)
    if verbose:
        print(f"  LP: Σw = {sum(w)}, d = {d}, τ = {tau}")
    return sp.Rational(tau), {v: wi for v, wi in zip(variables, w)}, \
        sp.Rational(d)


# ----------------------------------------------------------------------

def initial_form(K, variables, weights: Dict[sp.Symbol, sp.Rational],
                 deg: sp.Rational) -> sp.Expr:
    """K の w-次数がちょうど `deg` の部分(w-初期形式)。"""
    P = sp.Poly(sp.expand(K), *variables)
    out = sp.Integer(0)
    for m, c in zip(P.monoms(), P.coeffs()):
        wd = sum(weights[v] * e for v, e in zip(variables, m))
        if wd == deg:
            term = sp.Integer(c)
            for v, e in zip(variables, m):
                if e:
                    term *= v ** e
            out += term
    return sp.expand(out)


def _rescale_to_even(w: Dict[sp.Symbol, sp.Rational], d: sp.Rational):
    """`k_i = 2d/w_i` が全て正の偶数になるように w, d を同倍する。

    τ = Σw/(2d) は w → t·w, d → t·d で不変なので、これは τ を変えない。
    """
    nz = [v for v, x in w.items() if x != 0]
    if not nz:
        return w, d, {}
    # k_i = 2d/w_i。分母を払って偶数にする倍率を探す
    ratios = [sp.Rational(2 * d, 1) / w[v] for v in nz]
    dens = [sp.Rational(r).q for r in ratios]
    nums = [sp.Rational(r).p for r in ratios]
    mult = sp.Integer(1)
    for q in dens:
        mult = sp.ilcm(mult, q)
    # 整数化した k が奇数なら 2 倍する
    ks = {v: int(sp.Rational(r) * mult) for v, r in zip(nz, ratios)}
    if any(k % 2 for k in ks.values()):
        mult *= 2
        ks = {v: int(sp.Rational(r) * mult) for v, r in zip(nz, ratios)}
    # w, d は変えず、k だけ mult 倍した = Q の次数を mult 倍したことになるので
    # λ(Q) = Σ 1/k_i も変わる。τ を保つには w, d を 1/mult しては**いけない**。
    # 正しくは mult = 1 のとき (= k が既に偶数) のみ Q = Σ z^k が使える。
    return w, d, ks


# ----------------------------------------------------------------------

def optimal_weights(gens, variables, *, tries: int = 1, seed: int = 0,
                    verbose: bool = False):
    r"""τ を達成する重みを複数集める(LP 最適面の別の頂点)。

    **非最適な重みを試す意味は無い。** 証明書が成功すれば
    `λ ≥ Σw/(2d_w)` だが、τ = min_w Σw/(2d_w) は上界なので、
    `Σw/(2d_w) > τ` の重みで成功すると `λ > τ ≥ λ` で矛盾する。つまり
    **証明書は最適重みでしか成功しえない**。一方、最適面が複数の頂点を
    持つときは、ある頂点では退化し別の頂点では証明できることがありうる。
    そこで目的関数を摂動して最適面の別の頂点を拾う。
    """
    import numpy as np
    from scipy.optimize import linprog
    variables = list(variables)
    n = len(variables)
    rows = []
    for g in gens:
        P = sp.Poly(sp.expand(g), *variables)
        for m in P.monoms():
            if any(m):
                rows.append([int(e) for e in m])
    tau0, w0, d0 = tau_weights(gens, variables, verbose=verbose)
    out = [(tau0, w0, d0)]
    if tries <= 1 or not rows or tau0 is sp.oo:
        return out
    A = -np.array(rows, dtype=float)
    b = -np.ones(len(rows))
    opt = float(sum(w0.values()))        # w0 は {変数: 重み} なので values()
    rng = np.random.default_rng(seed)
    seen = {tuple(str(w0[v]) for v in variables)}
    for _ in range(tries * 4):
        if len(out) >= tries:
            break
        # Σw = opt に固定したまま、目的関数をランダムに振って別の頂点を拾う
        cvec = rng.normal(size=n)
        res = linprog(cvec, A_ub=A, b_ub=b,
                      A_eq=np.ones((1, n)), b_eq=[opt],
                      bounds=[(0, None)] * n, method="highs")
        if not res.success:
            continue
        w = [sp.Rational(Fraction(float(x)).limit_denominator(10 ** 6))
             for x in res.x]
        for _ in range(40):
            worst = min(sum(wi * e for wi, e in zip(w, row)) for row in rows)
            if worst >= 1:
                break
            w = [wi / worst for wi in w]
        d = min(sum(wi * e for wi, e in zip(w, row)) for row in rows)
        tau = sp.Rational(sum(w), 1) / (2 * d)
        if tau != tau0:
            continue
        wd = {v: wi for v, wi in zip(variables, w)}
        key = tuple(str(wd[v]) for v in variables)
        if key in seen:
            continue
        seen.add(key)
        out.append((tau, wd, sp.Rational(d)))
    if verbose:
        print(f"  τ = {tau0} を達成する重みを {len(out)} 個集めました")
    return out


def newton_exact(gens, variables, *, verbose: bool = False,
                 max_basis: int = 120, max_terms: int = 20000,
                 tries: int = 1, seed: int = 0, sos_timeout: Optional[float] = None) -> NewtonCert:
    r"""τ を計算し、`λ = τ` の SOS 証明書を試す。

    gens  : fiber ideal の生成元 (K = Σ g_j²)
    tries : τ を達成する重みをいくつ試すか (LP 最適面の別の頂点)
    """
    variables = list(variables)
    cands = optimal_weights(gens, variables, tries=tries, seed=seed,
                            verbose=verbose)
    best: Optional[NewtonCert] = None
    for tau_i, w_i, d_i in cands:
        c = _newton_exact_one(gens, variables, tau_i, w_i, d_i,
                              verbose=verbose, max_basis=max_basis,
                              max_terms=max_terms, sos_timeout=sos_timeout)
        if c.status == "exact":
            if len(cands) > 1:
                c.notes.append(f"τ を達成する重み {len(cands)} 個のうち"
                               f" 1 個で証明できました")
            return c
        if best is None or (best.status != "degenerate"
                            and c.status == "degenerate"):
            best = c
    if best is not None and len(cands) > 1:
        best.notes.append(f"τ を達成する重み {len(cands)} 個すべてで"
                          f" 証明できませんでした")
    return best if best is not None else NewtonCert(
        tau=sp.oo, status="unknown", reason="重みが得られませんでした")


def _newton_exact_one(gens, variables, tau, w, d, *, verbose: bool,
                      max_basis: int, max_terms: int, sos_timeout: Optional[float] = None) -> NewtonCert:
    cert = NewtonCert(tau=tau, weights=w, d=d)
    if tau is sp.oo:
        cert.status, cert.reason = "unknown", "生成元が空です"
        return cert

    variables = list(variables)
    K = sp.expand(sum(sp.expand(g) ** 2 for g in gens))
    nt = len(sp.Add.make_args(K))
    if nt > max_terms:
        cert.status = "unknown"
        cert.reason = (f"K が {nt} 項 (上限 {max_terms})。初期形式の抽出は"
                       f" できるが SOS の基底が大きくなりすぎます")
        return cert

    # k_i = 2d/w_i が正の偶数でなければ Q = Σ z^k が使えない
    nz = [v for v in variables if w[v] != 0]
    if not nz:
        cert.status, cert.reason = "unknown", "LP の最適重みが全て 0 です"
        return cert
    ks: Dict[sp.Symbol, int] = {}
    for v in nz:
        r = sp.Rational(2 * d, 1) / w[v]
        if r.q != 1 or int(r) % 2 or int(r) <= 0:
            cert.status = "unknown"
            cert.reason = (f"k = 2d/w({v}) = {r} が正の偶数でないので"
                           f" Q = Σ z^k を作れません (重みの正規化が必要)")
            cert.notes.append("w を整数倍しても τ は不変なので、将来は"
                              " 偶数化した重みで再試行するとよい")
            return cert
        ks[v] = int(r)
    cert.ks = ks

    F = initial_form(K, variables, w, sp.Rational(2) * d)
    if F == 0:
        cert.status, cert.reason = "unknown", "w-初期形式が 0 です"
        return cert
    Q = sp.Add(*[v ** ks[v] for v in nz])
    lam_Q = lambda_of_monomial_sum([ks[v] for v in nz])
    cert.notes.append(f"λ(Q) = Σ 1/k_i = {lam_Q}  (τ = {tau} と一致する"
                      f"べき: {'一致' if lam_Q == tau else '**不一致**'})")
    if lam_Q != tau:
        cert.status = "unknown"
        cert.reason = (f"λ(Q) = {lam_Q} が τ = {tau} と一致しません"
                       " (重みの正規化を疑うこと)")
        return cert
    if verbose:
        print(f"  初期形式 {len(sp.Add.make_args(F))} 項、"
              f"Q = Σ z^k ({len(nz)} 変数)")

    res = sos_minorant(F, variables, Q, verbose=verbose,
                       max_basis=max_basis, timeout=sos_timeout)
    cert.sos = res
    if res.ok:
        cert.exact, cert.lam, cert.status = True, tau, "exact"
        cert.reason = f"SOS 証明書 (c = {res.c})"
    elif res.witness is not None:
        cert.status = "degenerate"
        cert.reason = "in_w(K) が Q > 0 の点で 0 (真に退化、扇の細分が必要)"
    else:
        cert.status = "unknown"
        cert.reason = res.reason
    return cert


# ----------------------------------------------------------------------

def self_check(verbose: bool = True) -> int:
    """真値既知の例。**退化を退化と言えるか**の検査が本体。"""
    a, b, c_, e = sp.symbols("a b c d", real=True)
    cases = [
        # (名前, gens, 変数, 期待 τ, 期待 status, 期待 λ)
        ("<a, b> (正則 2 本)", [a, b], [a, b], sp.Integer(1), "exact",
         sp.Integer(1)),
        ("<a, b, c> (正則 3 本)", [a, b, c_], [a, b, c_],
         sp.Rational(3, 2), "exact", sp.Rational(3, 2)),
        ("<a²+b²> (正定値 2 次)", [a**2 + b**2], [a, b],
         sp.Rational(1, 2), "exact", sp.Rational(1, 2)),
        ("<a²+b²+c²>", [a**2 + b**2 + c_**2], [a, b, c_],
         sp.Rational(3, 4), "exact", sp.Rational(3, 4)),
        ("<a²+b²+c²+d²> (4 変数)", [a**2 + b**2 + c_**2 + e**2],
         [a, b, c_, e], sp.Integer(1), "exact", sp.Integer(1)),
        # 単項式生成元。in_w(K) = Σa⁴ が正定値なので証明書が通るべき
        ("<a²,b²,c²,d²>", [a**2, b**2, c_**2, e**2], [a, b, c_, e],
         sp.Integer(1), "exact", sp.Integer(1)),
        # 混合重み。**K = Σg² なので指数が倍になる**(規約の罠)
        # gens=[a,b²]  -> K = a²+b⁴   -> λ = 1/2 + 1/4 = 3/4
        ("<a,b²>", [a, b**2], [a, b], sp.Rational(3, 4), "exact",
         sp.Rational(3, 4)),
        # gens=[a²,b⁴] -> K = a⁴+b⁸   -> λ = 1/4 + 1/8 = 3/8
        ("<a²,b⁴>", [a**2, b**4], [a, b], sp.Rational(3, 8), "exact",
         sp.Rational(3, 8)),
        # 退化: 実零点が原点だけでない
        ("<ab> (交差)", [a * b], [a, b], None, "degenerate", None),
        ("<a²−b²> (2 直線)", [a**2 - b**2], [a, b], None, "degenerate", None),
        ("<a²−b³> (cusp)", [a**2 - b**3], [a, b], None, "degenerate", None),
    ]
    bad = 0
    for name, gens, vs, tau_exp, st_exp, lam_exp in cases:
        r = newton_exact(gens, vs)
        ok = (r.status == st_exp)
        if tau_exp is not None and r.tau != tau_exp:
            ok = False
        if lam_exp is not None and r.lam != lam_exp:
            ok = False
        if not ok:
            bad += 1
        mark = "o" if ok else "**NG**"
        extra = ""
        if r.status == "exact":
            extra = f"λ = {r.lam} 確定 (c = {r.sos.c})"
        elif r.status == "degenerate":
            extra = "退化と判定 (反例あり)"
        else:
            extra = r.reason[:44]
        print(f"  {name:24s} τ = {str(r.tau):>5s}  {r.status:11s} {mark:6s}"
              f" {extra}")
    print(f"\n自己検査: {len(cases)-bad}/{len(cases)} "
          + ("通過" if bad == 0 else f"**{bad} 件 失敗**"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(self_check())
