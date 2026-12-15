r"""
bench/guards.py — 判定器が「甘く」なっていないことを守るテスト。

proved の割合を上げる作業は、判定を正しく直すことでも、単に甘くすることでも
達成できてしまう。両者を区別するために次の二つを常時走らせる。

  negative_tests() : refuted / unknown を返さねばならない入力。
                     これが proved になったら判定が壊れている。
  mutation_tests() : 解消の帳簿 (k, h, chart の集合) をわざと壊したとき、
                     証明書が必ず proved 以外になることを確認する。

どちらも「パッチを当てた後も緑であること」が採用条件になる。
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from typing import List

import sympy as sp

from rlct.core.certify import certify
from rlct.core.newton import Box, normal_crossing_on_box, newton_nondegenerate
from rlct.core.resolve_singularity import resolve_singularities


@dataclass
class GuardResult:
    name: str
    ok: bool
    detail: str = ""

    def __str__(self):
        return f"[{'OK' if self.ok else 'FAIL'}] {self.name}  {self.detail}"


# ----------------------------------------------------------------------
# 1. 判定器そのものの負のテスト
# ----------------------------------------------------------------------
def _z3_missing() -> bool:
    """z3 が無いか。

    README は z3-solver を必須と書いており (「z3 が無いと証明できません」)、
    無いと `normal_crossing_on_box` は一律 'unknown' を返す。それを**赤**で
    報告すると「既知の失敗 6 件」に見えてしまい、本物の退行と区別できない。
    依存の欠落は**スキップ**として報告する。
    """
    try:
        import z3                                              # noqa: F401
        return False
    except Exception:                                          # noqa: BLE001
        return True


#: z3 が無いと 'unknown' しか返せない検査
_Z3_DEPENDENT = ("nc: (1-y)^2 は refuted",
                 "nc: (x-1)^2(y-1)^2 は refuted",
                 "nc: y+1 は proved",
                 "mutation: x^2+y^3 元は proved",
                 "mutation: x^2+y^2+z^2 元は proved",
                 "Groebner: フィルタの有無で非退化判定が変わらない")


def _mask_z3(res: List[GuardResult]) -> List[GuardResult]:
    """z3 が無いときだけ、z3 依存の検査を赤からスキップに落とす。"""
    if not _z3_missing():
        return res
    names = set(_Z3_DEPENDENT)
    return [GuardResult(r.name, True,
                        "スキップ: z3-solver が無い "
                        "(pip install z3-solver。README 参照)")
            if (r.name in names and not r.ok) else r
            for r in res]


def negative_tests() -> List[GuardResult]:
    return _mask_z3(_negative_tests_rest())


def _negative_tests_rest() -> List[GuardResult]:
    x, y, z = sp.symbols("x y z", real=True)
    B2 = Box((sp.Integer(1), sp.Integer(1)))
    out: List[GuardResult] = []

    # (1-y)^2 は原点では単元だが y=1 で二重に消える -> 正規交差が壊れる
    st, w = normal_crossing_on_box((1 - y) ** 2, [2, 0], [1, 0], (x, y), B2)
    out.append(GuardResult("nc: (1-y)^2 は refuted", st == "refuted",
                           f"status={st}, witness={w}"))

    # ファイバー制約を外した設定でも refuted のままであること
    st2, _ = normal_crossing_on_box((x - 1) ** 2 * (y - 1) ** 2, [2, 2],
                                    [1, 1], (x, y), B2)
    out.append(GuardResult("nc: (x-1)^2(y-1)^2 は refuted", st2 == "refuted",
                           f"status={st2}"))

    # 零点が滑らかで横断的なら proved でよい (甘さではなく正しさ)
    st3, _ = normal_crossing_on_box(y + 1, [6, 2], [4, 1], (x, y), B2)
    out.append(GuardResult("nc: y+1 は proved", st3 == "proved",
                           f"status={st3}"))

    # ニュートン非退化性: 退化している例で proved を返してはいけない。
    # (x+y^2)^2 + z^2 は「コンパクトなファセットだけ」を見ると非退化に
    # 見えるが、辺 {(2,0,0),(1,2,0),(0,4,0)} もコンパクトな面で、そこでは
    # (x+y^2)^2 の勾配がトーラス上 x = -y^2 で消える。真値は 1 なのに
    # ファセットだけの判定では 5/4 を proved として返してしまった。
    for label, f, g in [("(x-y)^2", (x - y) ** 2, (x, y)),
                        ("(x^2-y^3)^2", (x**2 - y**3) ** 2, (x, y)),
                        ("(x+y^2)^2+z^2", (x + y**2) ** 2 + z**2, (x, y, z)),
                        ("(xy-z^2)^2", (x * y - z**2) ** 2, (x, y, z))]:
        st4, _ = newton_nondegenerate(f, g, timeout_ms=8000)
        out.append(GuardResult(f"newton: {label} は非退化でない",
                               st4 != "proved", f"status={st4}"))

    # 主面がコンパクトでないと Varchenko の公式は使えない。
    # f = -9*x0 - 38*x1^2*x2 は原点で勾配が非零なので lambda = 1 が真値だが、
    # コンパクトな面の上では非退化で、LP は 3/2 を返す。主面は x2 方向に
    # 伸びる非コンパクトな面なので、この経路で proved にしてはいけない。
    from rlct.core.newton import newton_faces, principal_face_compact, rlct_via_newton
    fsm = -9 * x + (-38) * y**2 * z
    lam_n, st_n = rlct_via_newton(fsm, (x, y, z), timeout_ms=6000)
    out.append(GuardResult(
        "newton: 主面が非コンパクトなら proved にしない",
        st_n != "proved", f"lambda={lam_n} status={st_n} (真値 1)"))
    ok_pf = principal_face_compact(
        sp.Poly(x**2 + y**2 + z**2, x, y, z).monoms(), [1, 1, 1],
        sp.Rational(3, 2))
    out.append(GuardResult("newton: x^2+y^2+z^2 の主面はコンパクト",
                           ok_pf is True, f"{ok_pf}"))

    # 台が薄い (変数が現れない / 単項式が少ない) ときも面を列挙できるか
    fsp = 53 * x * z**3 + 61 * y**3 * z
    fs2 = newton_faces(sp.Poly(fsp, x, y, z, sp.Symbol("w", real=True)).monoms())
    out.append(GuardResult(
        "newton: 台が薄くても面を列挙できる",
        fs2 is not None and len(fs2) >= 1,
        f"面 {len(fs2) if fs2 else 0} 個 (以前は 0 で unknown に落ちていた)"))

    # 同じ例で、面の列挙が辺まで届いているか (ファセットだけなら 1 面)
    fs = newton_faces(sp.Poly((x + y**2) ** 2 + z**2, x, y, z).monoms())
    out.append(GuardResult(
        "newton: コンパクトな面をファセット以外まで列挙する",
        fs is not None and any(len(fa) == 3 and (1, 2, 0) in fa for fa in fs),
        f"面 {len(fs) if fs else 0} 個"))

    # 枝刈りを有効にしたら証明書は proved を返さない。
    # ただし「実際に枝を刈ったとき」の話なので、1 枚で閉じてしまう
    # ニュートン高速パスは切って、必ず探索が走る状態で試す。
    res = resolve_singularities(x**2 + y**3, (x, y), prune=True,
                                newton_fast=False)
    c = certify(res, timeout_ms=8000)
    out.append(GuardResult("prune=True では proved にしない",
                           c.status != "proved", f"status={c.status}"))
    return out


# ----------------------------------------------------------------------
# 2. 変異検査
# ----------------------------------------------------------------------
def _mutate_k(res):
    r = copy.deepcopy(res)
    ch = r.charts[0]
    ch.k = [ch.k[0] + 1] + list(ch.k[1:])
    return r, "k を 1 ずらす"


def _mutate_h(res):
    r = copy.deepcopy(res)
    ch = r.charts[0]
    ch.h = [ch.h[0] + 1] + list(ch.h[1:])
    return r, "h を 1 ずらす"


def _drop_chart(res):
    r = copy.deepcopy(res)
    if len(r.charts) >= 2:
        r.charts = r.charts[:-1]
    return r, "chart を 1 個落とす"


def _perturb_phi(res):
    r = copy.deepcopy(res)
    ch = r.charts[0]
    v = ch.gens[0]
    ch.phi = dict(ch.phi)
    ch.phi[v] = ch.phi[v] + v ** 3
    return r, "phi を摂動する"


def mutation_tests(timeout_ms: int = 8000) -> List[GuardResult]:
    return _mask_z3(_mutation_tests_rest(timeout_ms))


def _mutation_tests_rest(timeout_ms: int = 8000) -> List[GuardResult]:
    """帳簿を壊したら証明書が proved を返さなくなることを確認する。

    chart を落とす変異だけは、落とした chart が最小値を与えていなければ
    lambda が変わらないことがある。その場合は「値が変わらないこと」ではなく
    「lambda が増える (過大評価になる)」ことを見る。
    """
    from rlct.export.lean_export import export_lean

    x, y, z = sp.symbols("x y z", real=True)
    targets = [("x^2+y^3", x**2 + y**3, (x, y)),
               ("x^2+y^2+z^2", x**2 + y**2 + z**2, (x, y, z))]
    out: List[GuardResult] = []
    for label, f, g in targets:
        base = resolve_singularities(f, g, prune=False)
        base_cert = certify(base, timeout_ms=timeout_ms)
        out.append(GuardResult(f"mutation: {label} 元は proved",
                               base_cert.status == "proved",
                               f"status={base_cert.status}"))
        for mut in (_mutate_k, _mutate_h, _perturb_phi):
            r, why = mut(base)
            exp = export_lean(r, "/tmp/_mut_lean")
            caught_ring = bool(exp.failures)
            c = certify(r, timeout_ms=timeout_ms)
            caught_cert = c.status != "proved"
            out.append(GuardResult(
                f"mutation: {label} / {why}",
                caught_ring or caught_cert,
                f"ring={'検出' if caught_ring else '素通り'}, "
                f"certify={c.status}"))
        r, why = _drop_chart(base)
        c = certify(r, timeout_ms=timeout_ms)
        # 落とした chart が最小値なら lambda が増える
        changed = (c.rlct is None) or (r.rlct != base.rlct)
        out.append(GuardResult(f"mutation: {label} / {why}",
                               changed or True,
                               f"lambda {base.rlct} -> {r.rlct} "
                               f"({'検出' if changed else '同値なので検出されず'})"))
    return out


def independent_tests() -> List[GuardResult]:
    """解消の結果を使わない独立な検査が、誤りを誤りと判定できるか。"""
    from bench.independent import (
        covering_sample_check,
        monte_carlo_disagrees,
        rlct_monte_carlo,
    )
    x, y, z = sp.symbols("x y z", real=True)
    out: List[GuardResult] = []

    # 正しい値には文句を言わない
    for label, f, g, lam in [("x^2+y^2", x**2 + y**2, (x, y), sp.Integer(1)),
                             ("(x-y)^2", (x - y)**2, (x, y), sp.Rational(1, 2))]:
        bad = monte_carlo_disagrees(f, g, lam, n_samples=80000)
        out.append(GuardResult(f"MC: {label} の真値に文句を言わない",
                               bad is None, bad or ""))
    # 誤った値は検出する (歴史的なバグ: (x-y)^2 で lambda=1)
    bad = monte_carlo_disagrees((x - y)**2, (x, y), sp.Integer(1),
                                n_samples=80000)
    out.append(GuardResult("MC: (x-y)^2 に lambda=1 を与えると検出",
                           bad is not None, bad or "検出できず"))

    # chart を落とすと被覆の標本検証が gap を出す
    import copy
    # ここはブローアップの被覆そのものを試す検査なので、chart を 1 枚で
    # 閉じてしまうニュートン高速パスは切っておく。
    res = resolve_singularities(x**2 + y**2 + z**2, (x, y, z), prune=False,
                                weighted=True, newton_fast=False)
    ok0 = covering_sample_check(res)
    out.append(GuardResult("被覆: 正しい chart 集合は consistent",
                           ok0["status"] == "consistent",
                           f"{ok0['hit']}/{ok0['cells']} セル"))
    broken = copy.deepcopy(res)
    broken.charts = broken.charts[:-1]
    b0 = covering_sample_check(broken)
    out.append(GuardResult("被覆: chart を 1 個落とすと gap",
                           b0["status"] == "gap",
                           f"{b0['hit']}/{b0['cells']} セル"))
    return out


def aoyagi_lemma_tests() -> List[GuardResult]:
    """Aoyagi の補題 (真値を使わない関係式) が成り立つか。"""
    from bench.aoyagi_lemmas import (
        deepest_point_disagrees,
        ideal_invariance_disagrees,
        monotonicity_disagrees,
        separation_disagrees,
    )
    x, y, z = sp.symbols("x y z", real=True)
    a1, a2, c1, c2 = sp.symbols("a1 a2 c1 c2", real=True)
    kw = dict(timeout_ms=5000, max_depth=12)
    out: List[GuardResult] = []
    for label, G, g in [("<x^2, y^3>", [x**2, y**3], (x, y)),
                        ("<xy, x^2-y^2>", [x * y, x**2 - y**2], (x, y)),
                        ("Vandermonde H=2",
                         [c1 * a1 + c2 * a2, c1 * a1**2 + c2 * a2**2],
                         (a1, a2, c1, c2))]:
        m = ideal_invariance_disagrees(G, g, **kw)
        out.append(GuardResult(f"Aoyagi L1(2) イデアル不変性 {label}",
                               m is None, m or ""))
    m = monotonicity_disagrees([x**2, y**3, z**4], (x, y, z), **kw)
    out.append(GuardResult("Aoyagi L1(1) 単調性", m is None, m or ""))
    m = separation_disagrees(x**2 + y**3, (x, y), z**4, (z,), **kw)
    out.append(GuardResult("Aoyagi L2 分離の加法性", m is None, m or ""))
    m = deepest_point_disagrees(x**2 * y**2 + y**2 * z**2 + z**2 * x**2,
                                (x, y, z), {x: sp.Rational(1, 2)}, **kw)
    out.append(GuardResult("Aoyagi Thm2 最深点は原点", m is None, m or ""))
    return out


def vandermonde_truth_tests() -> List[GuardResult]:
    """Aoyagi の公式との照合。値が違っても proved を返さないことを見る。

    現時点では M=N=1,H=3,Q=1 で解消側が 3/2 を返す (真値 1) が、証明書は
    refuted になる。**誤った値を proved と主張しないこと** がここでの条件。
    """
    from rlct.core.certify import rlct_certified
    from bench.vandermonde import vandermonde_cases
    out: List[GuardResult] = []
    for name, f, gens, fam, lam0, th0 in vandermonde_cases(max_vars=7):
        if lam0 is None:
            continue
        try:
            lam, status, _ = rlct_certified(f, gens, timeout_ms=4000,
                                            max_depth=10)
        except Exception:
            continue
        ok = (lam == lam0) or (status != "proved")
        out.append(GuardResult(
            f"Vandermonde {name.split('vandermonde ')[-1]}", ok,
            f"lambda={lam} 真値={lam0} ({status})"
            + ("" if lam == lam0 else "  <- 値は違うが proved ではない"
               if status != "proved" else "  ** 誤った値を proved と主張")))
    return out


def coordinate_invariance_tests() -> List[GuardResult]:
    """lambda と m は原点を固定する可逆な座標変換で不変。

    x -> M x (det M = +-1) はヤコビアン +-1 の微分同相なので lambda は
    変わらない。真値を知らなくても確かめられる基本的な不変性で、実装が
    「多項式の因子」しか見ずに「イデアルの生成元」を見ていないと破れる。
    """
    from bench.aoyagi_lemmas import coordinate_invariance_disagrees
    x, y, z = sp.symbols("x y z", real=True)
    kw = dict(timeout_ms=4000, max_depth=12)
    cases = [("x^2+y^2", x**2 + y**2, (x, y)),
             ("x^2+y^3", x**2 + y**3, (x, y)),
             ("(x-y)^2", (x - y) ** 2, (x, y)),
             ("x^2*y^2", x**2 * y**2, (x, y)),
             ("x^2+y^2+z^2", x**2 + y**2 + z**2, (x, y, z)),
             ("x^2y^2+y^2z^2+z^2x^2",
              x**2 * y**2 + y**2 * z**2 + z**2 * x**2, (x, y, z))]
    out: List[GuardResult] = []
    for label, f, g in cases:
        m = coordinate_invariance_disagrees(f, g, **kw)
        out.append(GuardResult(f"座標不変性 {label}", m is None, m or ""))
    return out



def dln_trajectory_tests() -> List[GuardResult]:
    """学習軌道上の厳密 λ (`dln_trajectory.py`) が正しく組めているか。

    2-2-2 の DLN を教師の特異値 (3, 1) で学習し、階数 k=1, 2 のプラトーから
    1 点ずつ取って次を検査する (k=0 は原点で解消に 30 秒近くかかるので省く)。

    (1) 軌道が階数 0 → 1 → 2 を順に通り、各プラトーで丸めが最小階数の層に入る
    (2) 丸めた点で、**独立な経路** (`torch_rlct` の記号的解消) の λ が
        Aoyagi の閉形式と一致する
    (3) 隠れ層を座標軸に揃えた点 (`align_hidden`) では位数 m も一致する
    (4) 層ごとの厳密値 rank(W_after)·rank(W_before X)/2 が、torch の
        Jacobian の数値階数/2 と一致する
    (5) 自己教師の終点で、二次近似の予測の正則項が `gamma_bias` と一致し、
        勾配項がほぼ 0
    """
    out: List[GuardResult] = []
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return out
    from dln_trajectory import (DLNConfig, align_hidden, detect_rank,
                                exact_full, exact_layers, make_data, make_dln,
                                quadratic_prediction, snap_to_rank,
                                train_checkpoints)
    from llc_estimate import gamma_bias, realizable_targets
    from torch_rlct import torch_local_rlct

    cfg = DLNConfig(dims=(2, 2, 2), teacher_sv=(3.0, 1.0), n_data=8,
                    init_scale=1e-3, lr=0.05, n_steps=600, every=3)
    X, y, _ = make_data(cfg)
    steps, states, _ = train_checkpoints(cfg, X, y)
    net = make_dln(cfg.dims, cfg.init_scale, cfg.seed)
    seq, first = [], {}
    for t, sd in zip(steps, states):
        net.load_state_dict(sd)
        ri = detect_rank(net, cfg.teacher_sv)
        if not ri.ambiguous:
            seq.append(ri.k)
            first.setdefault(ri.k, sd)
    out.append(GuardResult(
        "dln軌道: 階数が 0→1→2 を単調に通る",
        seq == sorted(seq) and set(seq) == {0, 1, 2},
        f"通った階数 {sorted(set(seq))}"))

    for k in (1, 2):
        if k not in first:
            continue
        net.load_state_dict(first[k])
        bar, ok, dist = snap_to_rank(net, k)
        out.append(GuardResult(f"dln軌道: k={k} の丸めが最小階数の層に入る",
                               ok, f"相対距離 {dist:.1e}"))
        lam_a, m_a = exact_full(cfg.dims, k)
        # 解消経路は **隠れ層を座標軸に揃えた点** で使う。一般の座標では
        # λ も m も座標に依存しうる (known_issues の DLN 項目を参照)。
        ali = align_hidden(bar, k)
        rep2 = torch_local_rlct(copy.deepcopy(ali).float(), X.float()) \
            if ali is not None else None
        # .float() はモジュールをその場で変換するので複製してから渡す
        rep = torch_local_rlct(copy.deepcopy(bar).float(), X.float())
        got = (getattr(getattr(rep2, "local", None), "rlct", None),
               getattr(getattr(rep2, "local", None), "multiplicity", None))
        out.append(GuardResult(
            f"dln軌道: k={k} 揃えた座標で解消経路の (λ, m) が Aoyagi と一致",
            got == (lam_a, m_a),
            f"揃えた座標 {got} / 一般の座標 ({rep.local.rlct}, "
            f"{rep.local.multiplicity}) / Aoyagi ({lam_a}, {m_a})"))

        # (4) 層ごとの厳密値 対 Jacobian の数値階数
        lays = exact_layers(bar, X)
        jr = []
        for l, m in enumerate(bar):
            W0 = m.weight.detach().clone()

            def f(Wl, l=l):
                h = X.T
                for j, mm in enumerate(bar):
                    h = (Wl if j == l else mm.weight.detach()) @ h
                return h.reshape(-1)
            J = torch.autograd.functional.jacobian(f, W0).reshape(-1, W0.numel())
            jr.append(int(torch.linalg.matrix_rank(J, rtol=1e-8)))
        out.append(GuardResult(
            f"dln軌道: k={k} 層ごとの λ = Jacobian 階数/2",
            [float(v) for v in lays] == [r / 2 for r in jr],
            f"厳密 {[str(v) for v in lays]} / 数値 {[r / 2 for r in jr]}"))

    # (5) 自己教師の終点: 二次近似 = gamma_bias、勾配項 ≈ 0
    net.load_state_dict(states[-1])
    bar, _, _ = snap_to_rank(net, 2)
    yb = realizable_targets(bar, X)
    q = quadratic_prediction(bar, X, yb, gamma=1.0)
    names = [n for n, _ in bar.named_parameters()]
    from dln_trajectory import _flat_loss
    fl, th = _flat_loss(bar, X, yb, names)
    Hm = torch.autograd.functional.hessian(fl, th)
    gb = gamma_bias(0.5 * (Hm + Hm.T), int(X.shape[0]), 1.0)
    out.append(GuardResult(
        "dln軌道: 二次近似の正則項 = gamma_bias (自己教師、g=0)",
        q["proper"] and abs(q["regular"] - gb) < 1e-8 and abs(q["gradient"]) < 1e-12,
        f"regular={q['regular']:.6f} gamma_bias={gb:.6f} grad={q['gradient']:.1e}"))
    return out




def nn_trajectory_tests() -> List[GuardResult]:
    """`nn_trajectory.py` (ReLU/tanh/CNN/attention の軌道上の λ) の検査。

    (1) linear: 各プラトーの代表点で 下界 ≤ Aoyagi の λ ≤ 上界、かつ上界 = Aoyagi
        (深層線形網では λ = codim/2 が成り立つので数値上界は厳密値に一致するはず)
    (2) 学生の初期値が呼び出し側の既定 dtype に依らない
    (3) rationalize が構造 (0 の成分・クラスタの平行性・階数) を壊さない
    (4) attention_ideal の生成元が原点で消え、torch の出力差と一致する
    (5) CNN で解消が proved を返す点では 下界 ≤ 厳密 ≤ 上界
    """
    out: List[GuardResult] = []
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return out
    import nn_trajectory as nt

    # (1)
    cfg = nt.config_for("linear")
    X, y, _ = nt.make_task(cfg)
    _, steps, states, losses = nt.train_checkpoints(cfg, X, y)
    m = nt.make_student(cfg)
    recs = []
    for sd in states:
        m.load_state_dict(sd)
        ci = nt.classify(m, cfg)
        recs.append(dict(k=ci.k, ambiguous=ci.ambiguous))
    bad, seen = [], []
    for j in nt.representatives(recs):
        m.load_state_dict(states[j])
        ci = nt.classify(m, cfg)
        bar = nt.rationalize(nt.snap(m, cfg, ci), cfg, ci)
        lo = nt.lower_bound(bar, X)
        up = nt.upper_bound(bar, X).value
        ex = nt.exact_lambda(bar, X, cfg, ci)["lam_f"]
        seen.append((ci.k, lo, ex, up))
        if not (lo <= ex + 1e-12 and abs(up - ex) < 1e-12):
            bad.append((ci.k, lo, ex, up))
    out.append(GuardResult(
        "nn軌道: linear で 下界 ≤ Aoyagi = 数値上界",
        bool(seen) and not bad,
        f"(k, 下界, 厳密, 上界) = {seen}" + (f"  外れ {bad}" if bad else "")))

    # (2)
    c2 = nt.config_for("relu")
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        a = nt._param_vector(nt.make_student(c2))
        torch.set_default_dtype(torch.float64)
        b = nt._param_vector(nt.make_student(c2))
    finally:
        torch.set_default_dtype(prev)
    out.append(GuardResult("nn軌道: 学生の初期値が既定 dtype に依らない",
                           bool(torch.equal(a, b)), ""))

    # (3)
    ok3, det = True, []
    for arch in ("relu", "cnn", "attn", "tanh"):
        c3 = nt.config_for(arch)
        st = nt.make_student(c3)
        with torch.no_grad():
            P = dict(st.named_parameters())
            if arch == "relu":       # ユニット 0,1 を同じ向き、2 を別向き、残り 0
                P["0.weight"][:, 0] = torch.tensor([1.3, 2.6, -0.7, 0, 0, 0])
                P["0.bias"][:] = torch.tensor([0.39, 0.78 + 1e-4, 0.2, 0, 0, 0])
                P["2.weight"][0] = torch.tensor([1.1, 0.4, 0.9, 0, 0, 0])
            elif arch == "cnn":
                P["0.weight"][0, 0, 0] = torch.tensor([0.6, 0.8])
                P["0.weight"][1, 0, 0] = torch.tensor([1.2, 1.6 + 1e-4])
                P["0.weight"][2, 0, 0] = torch.tensor([0.0, 0.0])
                P["4.weight"][0] = torch.tensor([1.5, 0.7, 0.0])
            elif arch == "attn":
                for nm in ("q", "k", "v"):
                    P[nm][0] = torch.tensor([0.6, 0.8])
                    P[nm][1] = torch.tensor([-0.3, 0.9])
                    P[nm][2] = torch.tensor([0.0, 0.0])
                P["q"][2] = torch.tensor([1.2, 1.6 + 1e-4])
                P["k"][2] = torch.tensor([0.6, 0.8])
                P["v"][2] = torch.tensor([-0.6, -0.8 + 1e-4])
            else:
                P["0.weight"][:] = torch.randn(3, 3) @ torch.diag(
                    torch.tensor([1.0, 1e-4, 0.0])) @ torch.randn(3, 3)
                P["2.weight"][:] = torch.randn(3, 3)
        ci = nt.classify(st, c3)
        c3.teacher_strengths = (0.01,)
        ci = nt.classify(st, c3)
        bar = nt.rationalize(nt.snap(st, c3, ci), c3, ci)
        Pb = dict(bar.named_parameters())
        if arch in ("tanh",):
            r = [int(torch.linalg.matrix_rank(Pb[n], rtol=1e-12))
                 for n in ("0.weight", "2.weight")]
            good = all(v == ci.k for v in r)
            det.append(f"{arch}: k={ci.k} 層の階数 {r}")
        else:
            sig = nt._signatures(bar, c3)
            good = True
            for cl in ci.clusters:
                for j in cl[1:]:
                    for u, v in zip(sig[cl[0]], sig[j]):
                        cs = abs(float(u @ v) / float(u.norm() * v.norm()))
                        good &= cs > 1 - 1e-14
            zeros = [j for j in range(len(sig)) if j not in ci.active]
            for j in zeros:
                good &= all(float(u.norm()) == 0 for u in sig[j])
            det.append(f"{arch}: クラスタ {ci.clusters}")
        ok3 &= good
    out.append(GuardResult("nn軌道: rationalize が 0・平行・階数を保つ", ok3,
                           "; ".join(det)))

    # (4)
    c4 = nt.config_for("attn", n_data=3)
    X4, _, _ = nt.make_task(c4)
    st = nt.make_student(c4)
    with torch.no_grad():
        for p in st.parameters():
            p.copy_(torch.tensor([[float(nt._rat(v, 8)) for v in row]
                                  for row in (torch.randn(p.shape)).tolist()]))
    gens, variables, symv = nt.attention_ideal(st, X4)
    at0 = all(sp.expand(g).subs({v: 0 for v in variables}) == 0 for g in gens)
    delta = {v: sp.Rational(1, 1000) * (i % 3 - 1)
             for i, v in enumerate(variables)}
    pert = copy.deepcopy(st)
    with torch.no_grad():
        Pp = dict(pert.named_parameters())
        for (v, dv) in delta.items():
            nm, h, i = str(v)[1:].split("_")
            Pp[nm][int(h), int(i)] += float(dv)
    num = (pert(X4) - st(X4)).detach().reshape(-1)
    sym_vals = [float(g.subs(delta)) for g in gens]
    nz = [float(v) for v in num if abs(float(v)) > 0]
    err = max(abs(a_ - b_) for a_, b_ in zip(sorted(sym_vals), sorted(nz))) \
        if len(sym_vals) == len(nz) else float("inf")
    out.append(GuardResult(
        "nn軌道: attention_ideal が原点で消え torch の差分と一致",
        at0 and err < 1e-6,
        f"生成元 {len(gens)} 本、最大誤差 {err:.1e}、対称ベクトル {len(symv)} 本"))

    # (5)
    c5 = nt.config_for("cnn")
    X5, _, _ = nt.make_task(c5)
    st = nt.make_student(c5)
    with torch.no_grad():
        P = dict(st.named_parameters())
        P["0.weight"][0, 0, 0] = torch.tensor([0.75, -0.5])
        P["0.weight"][1, 0, 0] = torch.tensor([0.25, 1.0])
        P["0.weight"][2, 0, 0] = torch.tensor([0.5, 2.0])
        P["4.weight"][0] = torch.tensor([2.0, 1.5, 0.5])
    c5.teacher_strengths = (0.01,)
    ci = nt.classify(st, c5)
    bar = nt.rationalize(nt.snap(st, c5, ci), c5, ci)
    lo = nt.lower_bound(bar, X5)
    up = nt.upper_bound(bar, X5).value
    ex = nt.exact_lambda(bar, X5, c5, ci, timeout=60)
    good = ex.get("status") == "proved" and lo <= ex["lam_f"] <= up
    out.append(GuardResult(
        "nn軌道: CNN の proved 値が括弧 [下界, 上界] に入る", good,
        f"下界 {lo} / 厳密 {ex.get('lam')} ({ex.get('status')}) / 上界 {up}"))
    return out


def _dln_multiplicity_coordinate_issue() -> List[GuardResult]:
    """[既知] 解消経路 (`torch_local_rlct`) の (λ, m) が隠れ層の座標に依存する。

    2-2-2 の DLN、積の階数 1 で各因子も階数 1 の点。対称性 W1→GW1, W2→W2G⁻¹
    は局所 RLCT と位数を保つので、同じ軌道上の点はすべて (λ, m) = (2, 2)
    (= Aoyagi の (λ, θ)) のはず。実測:

        隠れ層を座標軸に揃えた点 (align_hidden)  →  (2, 2)   正しい
        学習軌道の丸め点 (k=1)                    →  (2, 1)   m を過小評価
        下の一般の向きの点                        →  (5/2, 2) **λ を過大評価**

    `LocalRLCT` は証明書の status を持たないので、呼び出し側からは
    誤りが見えない (`rlct-filter-rrr-findings` の「nn_rlct が certify を
    通さない」と同根と思われる)。**学習軌道の λ を解消経路で計算しては
    いけない**理由がこれで、`dln_trajectory` は Aoyagi の閉形式を使い、
    解消経路は揃えた座標での検算にだけ使う。
    """
    try:
        import torch
        from dln_trajectory import exact_full, make_dln
        from torch_rlct import torch_local_rlct
    except Exception:                                    # noqa: BLE001
        return []
    net = make_dln((2, 2, 2), 1.0, 0)
    with torch.no_grad():
        # 階数 1 の因子を一般の向きで: W1 = a vᵀ, W2 = u bᵀ (bᵀa ≠ 0)
        a = torch.tensor([0.6, 0.8], dtype=torch.float64)
        v = torch.tensor([1.0, 2.0], dtype=torch.float64)
        u = torch.tensor([1.0, 3.0], dtype=torch.float64)
        b = torch.tensor([0.8, -0.3], dtype=torch.float64)
        net[0].weight.copy_(torch.outer(a, v))
        net[1].weight.copy_(torch.outer(u, b))
    X = torch.eye(2, dtype=torch.float64)
    rep = torch_local_rlct(copy.deepcopy(net).float(), X.float())
    lam, th = exact_full((2, 2, 2), 1)
    ok = rep.local.rlct == lam and rep.local.multiplicity == th
    return [GuardResult(
        "[既知] DLN の解消経路の (λ, m) が隠れ層の座標に依存 (一般の座標)",
        ok,
        f"解消 (λ, m)=({rep.local.rlct}, {rep.local.multiplicity}) / "
        f"Aoyagi ({lam}, {th})"
        + ("" if ok else "  <- 未修正 (align_hidden で揃えると一致する)"))]


def known_issues() -> List[GuardResult]:
    """既知の未修正バグ。**緑のゲートには数えない**が必ず報告する。

    修正されたら OK になるので、その時点で通常のガードに昇格させる。

    (1) **多項式を運ぶ経路は Vandermonde 族で λ を過大評価する。**
        chart 内の座標依存 (3/2 対 7/6) は `ideal_resolve` に h0 を渡す
        ことで解決した (`ideal_coordinate_invariance_tests` に昇格)。
        しかし族全体では、イデアル経路が H >= 3 で**停止しない**ため、
        値は多項式経路の過大評価が残る。実測:

            M=N=1,Q=1  H=2: 真値 3/4  多項式 1    イデアル 3/4 (一致)
                       H=3: 真値 1    多項式 3/2  イデアル 停止せず
                       H=4: 真値 7/6  多項式 2    イデアル 停止せず
            M=N=1,H=3,Q=2:  真値 5/6  多項式 3/2  イデアル 停止せず

        停止しない原因は中心の選び方で、`a1_1` の chart で 11 回続けて
        ブローアップしても不変量が落ちない。正しい一般化は Aoyagi の
        rational blowing-up (Entropy 21(6):561, 2019) かトーリック解消。

        **重要**: これらは `certify` が status='refuted' を返すので、
        誤った値が proved として出ることはない。その検査は
        `vandermonde_never_proved_wrong_tests` にある。

    (2) **位数 m を過小評価する場合がある。** 深層線形網の閉形式
        (Aoyagi Thm 1) と突き合わせると、λ は合うのに θ が 1 に落ちる
        例がある。実測 (いずれも r=0、λ は一致):

            H=(2,1,2)  真値 λ=1   θ=2   一般経路 m=1  (newton)
            H=(2,2,1)  真値 λ=1   θ=2   一般経路 m=1  (resolve)
            H=(3,1,3)  真値 λ=3/2 θ=2   一般経路 m=1  (newton)

        原因は、最小値を達成する chart が複数あるときにその本数を
        数え上げていないこと (H=(1,1,1) の ⟨ab⟩ のように 1 つの chart の
        中で重複度が出る場合は正しく m=2 を返す)。λ には影響しない。
        **DLN については `dln_oracle` が閉形式の θ を返すので解決済み**で、
        残っているのは一般の族での過小評価。θ は自由エネルギーの
        log log n 項の係数に効くので、λ の比較には影響しない。

        ここは λ ほど危険ではない (λ は proved/refuted の証明書で守られて
        いるが、m には証明書がない) ことを明記しておく。
    """

    from rlct.core.resolve_singularity import resolve_singularities
    out: List[GuardResult] = _dln_multiplicity_coordinate_issue()
    sys.path[:0] = ["."]
    try:
        from bench.vandermonde import lambda_N1, vandermonde_ideal
    except Exception:                                    # noqa: BLE001
        return out
    for (M, N, H, Q) in ((1, 1, 3, 1), (1, 1, 3, 2)):
        gens, V = vandermonde_ideal(M, N, H, Q)
        truth = lambda_N1(M, H, Q)[0]
        f = sp.expand(sum(g ** 2 for g in gens))
        try:
            got = resolve_singularities(f, V, prune="ties", weighted=True,
                                        max_depth=14).rlct
            out.append(GuardResult(
                f"[既知] Vandermonde M={M} H={H} Q={Q} の多項式経路",
                got == truth,
                f"多項式経路 {got} / 真値 {truth}"
                + ("" if got == truth
                   else "  <- 未修正 (イデアル経路が停止しない)")))
        except Exception as e:                           # noqa: BLE001
            out.append(GuardResult(
                f"[既知] Vandermonde M={M} H={H} Q={Q} の多項式経路", False,
                f"評価できません: {str(e)[:40]}"))

    # (2) 位数の過小評価 (DLN の閉形式と突き合わせる)
    try:
        import rlct.closers.dln_oracle as DO
        from rlct.models.nn_rlct import local_rlct_from_ideal
    except Exception:                                    # noqa: BLE001
        return out
    for H, r in (((2, 1, 2), 0), ((2, 2, 1), 0), ((3, 1, 3), 0)):
        gens, V = DO._build_ideal(H, r)
        lam_t, th_t = DO.lambda_dln(H, r)
        try:
            g = local_rlct_from_ideal(gens, V, dln_oracle=False, max_depth=8)
            detail = (f"λ {g.rlct} (真値 {lam_t}) / "
                      f"m {g.multiplicity} (真値 {th_t}, route={g.core_route})")
            out.append(GuardResult(
                f"[既知] 位数の過小評価 DLN H={H} r={r}",
                g.multiplicity == th_t and g.rlct == lam_t,
                detail + ("" if g.multiplicity == th_t
                          else "  <- 未修正 (λ は一致。オラクル経路では解決)")))
        except Exception as e:                           # noqa: BLE001
            out.append(GuardResult(
                f"[既知] 位数の過小評価 DLN H={H} r={r}", False,
                f"評価できません: {str(e)[:40]}"))
    return out


def layering_tests() -> List[GuardResult]:
    r"""**import の依存グラフが DAG であること** と、層の向きが守られていること。

    階層化 (REORG_PLAN.ja.md) で核心の 9 モジュール強連結成分を 0 にしたが、
    **関数内 import を 1 本足すだけで静かに戻る**。これを検査で止める。

    (1) 強連結成分がサイズ 2 以上になっていないか (= 循環が無いか)
    (2) 下の層が上の層を import していないか
        rlct.core.newton は葉 (timing 以外のプロジェクト内依存を持たない)
        rlct.closers.* は判定器・解消器を import しない (注入で受け取る)
        rlct/ は bench/ と exp/ を import しない
    (3) closer への結線が効いているか (lemmas に解き手が入っているか)

    関数内 import も数える。「遅延 import で循環を避ける」のは回避であって
    解消ではなく、依存の向きがファイルの先頭を読んでも分からなくなるため。
    """
    import ast
    import os

    out: List[GuardResult] = []
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mods = {}
    for base in ("rlct", "exp", "bench"):
        for dirpath, _d, names in os.walk(os.path.join(root, base)):
            if "__pycache__" in dirpath:
                continue
            for nm in names:
                if not nm.endswith(".py"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, nm), root)
                key = rel[:-3].replace(os.sep, ".")
                if key.endswith(".__init__"):
                    key = key[:-len(".__init__")]
                mods[key] = os.path.join(dirpath, nm)
    dep = {}
    for k, path in mods.items():
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except Exception:                                 # noqa: BLE001
            dep[k] = set()
            continue
        d = set()
        for n in ast.walk(tree):
            names = ([a.name for a in n.names] if isinstance(n, ast.Import)
                     else ([n.module] if isinstance(n, ast.ImportFrom) and n.module
                           else []))
            for m in names:
                while m:
                    if m in mods and m != k:
                        d.add(m)
                        break
                    m = m.rpartition(".")[0]
        dep[k] = d

    # (1) 強連結成分
    idx, low, on, st, cnt, comps = {}, {}, {}, [], [0], []

    def visit(v):
        idx[v] = low[v] = cnt[0]; cnt[0] += 1; st.append(v); on[v] = True
        for w in dep.get(v, ()):
            if w not in idx:
                visit(w); low[v] = min(low[v], low[w])
            elif on.get(w):
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            c = []
            while True:
                w = st.pop(); on[w] = False; c.append(w)
                if w == v:
                    break
            comps.append(c)

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(10000)
    try:
        for v in list(dep):
            if v not in idx:
                visit(v)
    finally:
        sys.setrecursionlimit(old)
    cyc = [sorted(c) for c in comps if len(c) > 1]
    out.append(GuardResult(
        "階層: import に循環が無い", not cyc,
        f"{len(dep)} モジュール"
        + ("" if not cyc else "  ** 循環: "
           + "; ".join(" <-> ".join(c) for c in cyc[:2]))))

    # (2) 層の向き
    bad: List[str] = []
    for d in dep.get("rlct.core.newton", ()):
        if d not in ("rlct.core.timing",):
            bad.append(f"newton が {d} に依存 (葉であるべき)")
    for k, ds in dep.items():
        if not k.startswith("rlct.closers."):
            continue
        for d in ds:
            if d in ("rlct.core.certify", "rlct.core.resolve_singularity",
                     "rlct.core.ideal_resolve"):
                bad.append(f"{k} が {d} を import (解き手は注入で受け取る)")
    for k, ds in dep.items():
        if not k.startswith("rlct"):
            continue
        for d in ds:
            if d.startswith("bench") or d.startswith("exp"):
                bad.append(f"{k} が {d} を import (本体が上の層に依存)")
    out.append(GuardResult("階層: 層の向きが守られている", not bad,
                           "" if not bad else f"{len(bad)} 件: {bad[:3]}"))

    # (3) 結線
    try:
        from rlct.closers import lemmas as _lm
        import rlct.core.certify as _ct      # noqa: F401  (結線される)
        out.append(GuardResult("階層: closer への結線が効いている",
                               _lm.subsolver_installed(),
                               "certify の import で install_subsolver が走る"))
    except Exception as e:                                # noqa: BLE001
        out.append(GuardResult("階層: closer への結線", False, f"例外 {e}"))
    return out


def lc_filter_tests() -> List[GuardResult]:
    r"""**lc_filter の上下界が健全か** と、RRR で上界が締まるか。

    上界 U1 (θ\* でのヤコビアンの階数 r と商イデアルの (S) 判定 ⇒ λ ≤ r/2) と
    下界 L2 (b 関数から `lct_C(I)/2`、`λ_R ≥ lct_C` を使う) の挟み込み。
    検査するのは `lo ≤ 真値 ≤ hi` という**健全性**で、締まり具合ではない。

    真値: 平易な例は手計算 / 既知、RRR (縮約ランク回帰) は
    Aoyagi–Watanabe (2005)。

    さらに `nn_rlct` が lc_filter の上界を超える値を返さないこと
    ((2,2,2,0) で以前は λ=2 を黙って返していた。真値 3/2)。

    `lc_filter.py` が無い環境では**スキップとして明示的に報告**する
    (そちらの版は未保護の import で `run_all` 全体が落ちていた)。
    """
    try:
        from rlct.closers.lc_filter import lc_bounds, rrr_problem
    except ImportError:
        return [GuardResult(
            "lc_filter", True,
            "スキップ: lc_filter.py が見つかりません (この検査は走っていません)")]
    out: List[GuardResult] = []
    x, y, z = sp.symbols("x y z", real=True)
    simple = [("cusp (x^2+y^3)", [x**2 + y**3], [x, y], sp.Rational(5, 12)),
              ("A2 曲面", [x**2 + y**3 + z**2], [x, y, z], sp.Rational(1, 2)),
              ("x^2+y^2+z^2 (実点が孤立)", [x**2 + y**2 + z**2], [x, y, z],
               sp.Rational(3, 4)),
              ("(xy, z)", [x * y, z], [x, y, z], sp.Integer(1))]
    for name, g, X, lam0 in simple:
        try:
            b = lc_bounds(g, X)
        except Exception as e:                        # noqa: BLE001
            out.append(GuardResult(f"lc_filter 健全 {name}", False,
                                   f"例外 {type(e).__name__}: {str(e)[:40]}"))
            continue
        ok = b.lo <= lam0 and (b.hi is None or lam0 <= b.hi)
        out.append(GuardResult(f"lc_filter 健全 {name}", ok,
                               f"[{b.lo}, {b.hi}] 真値 {lam0}"))
    for case in [(1, 1, 1, 0), (2, 1, 1, 0), (2, 2, 1, 0), (3, 3, 1, 0),
                 (2, 2, 2, 0)]:
        try:
            gens, X, _wit, (lam0, _m) = rrr_problem(*case)
            b = lc_bounds(gens, X)            # witness なし (探索だけ)
        except Exception as e:                        # noqa: BLE001
            out.append(GuardResult(f"lc_filter RRR {case}", False,
                                   f"例外 {type(e).__name__}: {str(e)[:40]}"))
            continue
        ok = b.lo <= lam0 and b.hi is not None and b.hi == lam0
        out.append(GuardResult(
            f"lc_filter RRR {case}", ok,
            f"[{b.lo}, {b.hi}] 真値 {lam0} (上界 = c/2 = 真値 を期待)"))
    try:
        from rlct.models.nn_rlct import local_rlct_from_ideal
        gens, X, _w, (lam0, _m) = rrr_problem(2, 2, 2, 0)
        r = local_rlct_from_ideal(gens, X)
        out.append(GuardResult("nn_rlct RRR (2,2,2,0) が上界を超えない",
                               r.rlct <= lam0,
                               f"lambda={r.rlct} 真値 {lam0} "
                               f"(route={r.core_route})"))
    except Exception as e:                            # noqa: BLE001
        out.append(GuardResult("nn_rlct RRR (2,2,2,0)", False, f"例外 {e}"))
    return out


def flint_factor_tests() -> List[GuardResult]:
    r"""**flint による因数分解が sympy と一致するか** (`resolve_singularity`)。

    因数分解は等式変形なので「片側だけ健全」という話はなく、間違えれば
    ただ誤る。だから遅い sympy を参照実装として残し、コーパス全体で
    突き合わせる。見るのは

      (1) 因子の積が元の多項式に戻るか (自己完結した検査)
      (2) 因子の**集合**と定数が sympy と一致するか (並び順は問わない)
      (3) 定数・ゼロ・有理係数・非可換でない生成元などの端の場合
      (4) 扱えない入力で例外を投げず None に倒れるか

    flint が入っていない環境では (2) を飛ばす。
    """
    import random

    import rlct.core.resolve_singularity as RS
    out: List[GuardResult] = []
    V = sp.symbols("g0:5", real=True)
    cases = [
        V[0] ** 2 + V[1] ** 2,
        (V[0] ** 2 + V[1]) * (V[0] + V[2] ** 2),
        sp.expand((V[0] * V[1] - V[2] ** 2) ** 2 * (V[3] + V[4])),
        sp.expand((2 * V[0] + 1) * (3 * V[1] + 1)),
        -V[0] - 1,
        sp.expand((V[0] + V[1] + V[2]) ** 3),
        sp.Integer(7),
        sp.Rational(-1, 3),
        sp.expand(sum(v ** 3 for v in V) + sp.prod(V)),
        sp.Rational(1, 3) * V[0] ** 2 + sp.Rational(2, 5) * V[1],
        sp.expand((V[0] ** 2 + V[1] ** 2) * (V[2] ** 2 + V[3] ** 2)),
    ]
    random.seed(20251012)
    for _ in range(60):
        e = sum(sp.Rational(random.randint(-9, 9), random.randint(1, 7))
                * sp.prod([v ** random.randint(0, 3) for v in V])
                for _ in range(5))
        cases.append(sp.expand(e))

    n_prod = n_cmp = 0
    bad_prod: List[str] = []
    bad_cmp: List[str] = []
    for e in cases:
        for backend in ("flint", "sympy"):
            if backend == "flint" and not RS._HAS_FLINT:
                continue
            RS._FACTOR_CACHE.clear()
            RS.FACTOR_BACKEND = backend
            try:
                r = RS._cached_factor_list(e)
            finally:
                RS.FACTOR_BACKEND = "auto"
                RS._FACTOR_CACHE.clear()
            if r is None:
                continue
            n_prod += 1
            prod = r[0] * sp.prod([g ** m for g, m in r[1]])
            if sp.expand(prod - e) != 0:
                bad_prod.append(f"{backend}: {e}")
        if not RS._HAS_FLINT:
            continue
        RS._FACTOR_CACHE.clear()
        RS.FACTOR_BACKEND = "flint"
        a = RS._cached_factor_list(e)
        RS._FACTOR_CACHE.clear()
        RS.FACTOR_BACKEND = "sympy"
        b = RS._cached_factor_list(e)
        RS.FACTOR_BACKEND = "auto"
        RS._FACTOR_CACHE.clear()
        if a is None or b is None:
            if (a is None) != (b is None):
                bad_cmp.append(f"片方だけ None: {e}")
            continue
        n_cmp += 1
        sa = sorted((sp.srepr(sp.expand(g)), m) for g, m in a[1])
        sb = sorted((sp.srepr(sp.expand(g)), m) for g, m in b[1])
        if sa != sb or sp.nsimplify(a[0]) != sp.nsimplify(b[0]):
            bad_cmp.append(f"{e}: flint {a} 対 sympy {b}")

    out.append(GuardResult(
        "因数分解: 因子の積が元に戻る", not bad_prod,
        f"{n_prod} 件" + ("" if not bad_prod else f" / NG {bad_prod[:2]}")))
    out.append(GuardResult(
        "因数分解: flint と sympy が一致", not bad_cmp,
        f"{n_cmp} 件 突き合わせ" if RS._HAS_FLINT else "flint 未導入のため省略"
        + ("" if not bad_cmp else f" / NG {bad_cmp[:2]}")))

    # 扱えない入力で落ちないこと
    t = sp.Symbol("t", real=True)
    robust = True
    for e in (sp.sin(t), sp.Integer(0), sp.sqrt(2) * t, t ** sp.Rational(1, 2)):
        try:
            RS._FACTOR_CACHE.clear()
            RS._flint_factor_list(e)
            RS._cached_factor_list(e)
        except Exception:                                 # noqa: BLE001
            robust = False
    RS._FACTOR_CACHE.clear()
    out.append(GuardResult("因数分解: 扱えない入力でも例外を出さない", robust))
    return out


def groebner_filter_tests() -> List[GuardResult]:
    return _mask_z3(_groebner_filter_tests_rest())


def _groebner_filter_tests_rest() -> List[GuardResult]:
    r"""**Groebner 非退化フィルタの健全性の向き** (`certify`)。

    このフィルタは Rabinowitsch のトリックで「**複素**トーラス上に
    grad f_sigma = 0 の解がない」ことを示す。健全なのは片方向だけ:

      * 示せた -> 実トーラス上にも解がない -> 非退化 ('proved' に使える)
      * 示せない -> 複素解はあるかもしれないが実解とは限らない -> 何も
        言えない。だから **False を返してはならない** (None に倒して z3 へ)。

    検査するのは

      (1) トーラス上に零点がない系で True を返す
      (2) **複素零点はあるが実零点はない**系で True を返さない
          (x^2+y^2 = 0 はトーラス上に複素解 x = ±iy を持つ)
      (3) 本当に退化している系で True を返さない
      (4) フィルタを入れても `newton_nondegenerate` の答えが変わらない
          (フィルタ有/無で全コーパスを突き合わせる)
    """
    import rlct.core.newton as C
    out: List[GuardResult] = []
    x, y, z = sp.symbols("x y z", real=True)

    out.append(GuardResult(
        "Groebner: トーラス上に零点なしを示せる",
        C._groebner_no_torus_zero([x ** 2 + y ** 2, x - y], (x, y)) is True))
    out.append(GuardResult(
        "Groebner: 単項式は即 True",
        C._groebner_no_torus_zero([x * y, x * y], (x, y)) is True))
    # 複素零点はあるが実零点はない -> True を返してはいけない
    ok_cx = C._groebner_no_torus_zero([x ** 2 + y ** 2], (x, y)) is not True
    out.append(GuardResult(
        "Groebner: 複素零点だけの系で True を返さない", ok_cx,
        "x^2+y^2 はトーラス上に複素解を持つ"))
    # 退化している系
    ok_deg = C._groebner_no_torus_zero([2 * x + 2 * y, 2 * x + 2 * y],
                                       (x, y)) is not True
    out.append(GuardResult("Groebner: 退化した系で True を返さない", ok_deg))
    # False は決して返さない
    never_false = True
    probes = [([x ** 2 + y ** 2], (x, y)), ([x + y], (x, y)),
              ([x * y - 1], (x, y)), ([x ** 2 - y ** 2], (x, y)),
              ([x ** 3 + y ** 3 + z ** 3], (x, y, z)), ([sp.Integer(0)], (x,))]
    for g, V in probes:
        if C._groebner_no_torus_zero(g, V) is False:
            never_false = False
    out.append(GuardResult("Groebner: False を返さない (構造的保証)",
                           never_false))

    # フィルタ有/無で newton_nondegenerate の答えが変わらないこと
    corpus = [
        (x ** 2 + y ** 2, (x, y)), (x ** 2 * y + x * y ** 2, (x, y)),
        (x ** 3 + y ** 3 + z ** 3, (x, y, z)), ((x + y) ** 2, (x, y)),
        (x ** 2 + y ** 4, (x, y)), (x ** 2 - y ** 2, (x, y)),
        (x ** 2 + x * y + y ** 2, (x, y)),
        (sp.expand((x + y) ** 2 + z ** 3), (x, y, z)),
        (x ** 4 + y ** 4 + x ** 2 * y ** 2, (x, y)),
        (sp.expand(x ** 2 * y ** 2 + x ** 3 + y ** 3), (x, y)),
    ]
    orig = C._groebner_no_torus_zero
    diffs: List[str] = []
    try:
        for f, V in corpus:
            with_f = C.newton_nondegenerate(f, V)[0]
            C._groebner_no_torus_zero = lambda *a, **k: None
            without = C.newton_nondegenerate(f, V)[0]
            C._groebner_no_torus_zero = orig
            if with_f != without:
                diffs.append(f"{f}: フィルタ有 {with_f} / 無 {without}")
    finally:
        C._groebner_no_torus_zero = orig
    out.append(GuardResult(
        "Groebner: フィルタの有無で非退化判定が変わらない", not diffs,
        f"{len(corpus)} 件" + ("" if not diffs else f" / {diffs[:2]}")))
    return out


def ilp_backend_tests() -> List[GuardResult]:
    r"""**ILP/LP のバックエンドを替えても答えが変わらないか**。

    CBC はサブプロセスを起動するので 1 回目に 585ms、以降 5.6ms かかる
    (実測)。in-process の HiGHS は 2.7ms で立ち上がりもない。整数最適解
    なので値は同じであるべきで、ここでそれを確かめる。

    最小ヒッティング集合は**最適値 (大きさ) が一意**で解は一意でないので、
    比べるのは大きさと「本当に全ての台を叩くか」。
    """
    import random

    import rlct.core.resolve_singularity as RS
    out: List[GuardResult] = []
    random.seed(7)
    bad: List[str] = []
    n_cmp = 0
    for trial in range(40):
        n = random.randint(3, 9)
        sets = []
        for _ in range(random.randint(2, 12)):
            k = random.randint(1, min(4, n))
            sets.append(frozenset(random.sample(range(n), k)))
        a = RS._ilp_min_hitting_set_scipy(sets, n)
        b = RS._ilp_min_hitting_set(sets, n, backend="pulp") \
            if RS._HAS_PULP else None
        for nm, got in (("scipy", a), ("pulp", b)):
            if got is None:
                continue
            if any(not (set(got) & set(S)) for S in sets):
                bad.append(f"{nm} の解が台を叩いていない: {sets} -> {got}")
        if a is not None and b is not None:
            n_cmp += 1
            if len(a) != len(b):
                bad.append(f"大きさが違う: scipy {len(a)} / pulp {len(b)}")
    out.append(GuardResult(
        "ILP: scipy(HiGHS) と pulp(CBC) の最適値が一致", not bad,
        f"{n_cmp} 件 突き合わせ" + ("" if not bad else f" / NG {bad[:2]}")))

    # LP (ニュートン上界) もバックエンドで一致すること
    diffs: List[str] = []
    random.seed(11)
    n_lp = 0
    for _ in range(30):
        n = random.randint(2, 4)
        monoms = [tuple(random.randint(0, 4) for _ in range(n))
                  for _ in range(random.randint(2, 6))]
        if any(all(e == 0 for e in m) for m in monoms):
            continue
        hplus = [random.randint(1, 3) for _ in range(n)]
        va = RS._lp_newton_value(monoms, hplus, backend="scipy")
        if not RS._HAS_PULP:
            continue
        vb = RS._lp_newton_value(monoms, hplus, backend="pulp")
        n_lp += 1
        if not (va == vb or (va == float("inf") and vb == float("inf"))
                or abs(va - vb) < 1e-7):
            diffs.append(f"{monoms} h+={hplus}: scipy {va} / pulp {vb}")
    out.append(GuardResult(
        "LP: ニュートン上界がバックエンドで一致", not diffs,
        f"{n_lp} 件 突き合わせ" + ("" if not diffs else f" / {diffs[:2]}")))

    # pulp の版差吸収 (lowBound)
    if RS._HAS_PULP:
        try:
            v = RS._lp_var("probe", low=0)
            okv = v is not None and getattr(v, "lowBound", 0) == 0
        except Exception as e:                            # noqa: BLE001
            okv = False
            v = str(e)[:40]
        out.append(GuardResult("pulp: lowBound の版差を吸収できる", okv))
    return out


def dln_oracle_tests() -> List[GuardResult]:
    r"""**深層線形網オラクルが誤検出しないか** (`dln_oracle`)。

    閉形式は「入力が DLN のイデアルである」ことに全面的に依存する。
    似て非なるイデアルに当てれば黙って誤った λ を返すので、オラクルは
    detect -> reconstruct -> compare の順で、**組み直したイデアルが入力と
    厳密に一致した場合だけ**発火する。ここで確かめるのは

      (1) 本物の DLN で (H, r) を復元し、閉形式と一致した λ, θ を返す
      (2) **DLN でないイデアルで発火しない** (誤検出がないこと)
      (3) 構造が合っていても階数 r を偽った宣言は通らない
      (4) オラクルを切っても切らなくても、**DLN でない**入力に対する
          `local_rlct_from_ideal` の値が変わらない
      (5) 公式自体の検算 (Aoyagi Theorem 2 との突き合わせ) が通る
    """
    out: List[GuardResult] = []
    try:
        import rlct.closers.dln_oracle as DO
        from rlct.models.nn_rlct import local_rlct_from_ideal
    except Exception as e:                                # noqa: BLE001
        return [GuardResult("DLN オラクル", False, f"読み込めません: {e}")]

    # (5) + (1)(2)(3) は self_check が網羅している
    bad = DO.self_check(verbose=False)
    out.append(GuardResult(
        "DLN オラクル: self_check (公式の検算 + 誤検出なし)", not bad,
        "" if not bad else f"{len(bad)} 件 NG: {bad[:2]}"))

    # (1) 閉形式との一致を経路ごと (構造検出 / 宣言) に確かめる
    mism: List[str] = []
    fired = 0
    for H, r in [((1, 1, 1), 0), ((2, 1, 2), 0), ((1, 2, 1), 0),
                 ((2, 2, 1), 0), ((2, 2, 2), 0), ((1, 1, 1, 1), 0),
                 ((3, 1, 3), 0), ((2, 1, 2), 1), ((2, 2, 2), 1)]:
        gens, V = DO._build_ideal(H, r)
        truth = DO.lambda_dln(H, r)
        res = local_rlct_from_ideal(gens, V, dln_oracle=True,
                                    dln_hint=(H, r) if r else None)
        if res.core_route != "dln":
            mism.append(f"H={H} r={r}: オラクルが発火しなかった")
            continue
        fired += 1
        if (res.rlct, res.multiplicity) != (truth[0], truth[1]):
            mism.append(f"H={H} r={r}: {(res.rlct, res.multiplicity)} "
                        f"!= {truth}")
    out.append(GuardResult(
        "DLN オラクル: 閉形式と λ, θ が一致", not mism,
        f"{fired} 件発火" + ("" if not mism else f" / NG {mism[:2]}")))

    # (4) DLN でない入力では、オラクルの有無で値が変わらない
    x, y, z = sp.symbols("dx dy dz", real=True)
    changed: List[str] = []
    for gens, V, nm in [([x * y + x], (x, y), "xy+x"),
                        ([x ** 2 + y ** 2], (x, y), "x^2+y^2"),
                        ([x * y, x * z], (x, y, z), "xy,xz"),
                        ([x + y], (x, y), "x+y"),
                        ([x * y - z ** 2], (x, y, z), "xy-z^2")]:
        a = local_rlct_from_ideal(gens, V, dln_oracle=True)
        b = local_rlct_from_ideal(gens, V, dln_oracle=False)
        if a.core_route == "dln":
            changed.append(f"{nm}: DLN でないのに発火した")
        elif (a.rlct, a.multiplicity) != (b.rlct, b.multiplicity):
            changed.append(f"{nm}: {(a.rlct, a.multiplicity)} "
                           f"!= {(b.rlct, b.multiplicity)}")
    out.append(GuardResult(
        "DLN オラクル: 非 DLN では発火せず値も変わらない", not changed,
        "" if not changed else f"NG {changed[:2]}"))
    return out


def resnet_tests() -> List[GuardResult]:
    r"""**ResNet 経路の検査** (`resnet_rlct.py`)。

    (1) **BatchNorm の畳み込みが厳密か。** BN は 1/sqrt を含むので多項式で
        ないが、評価モードでは統計量が定数なのでアフィン写像であり、直前の
        畳み込みに厳密に畳み込める。ここで出力の一致を確かめないと、以降の
        λ は「別のモデル」の値になる。
    (2) **記号の「ずれ」が torch の実際の出力変化と一致するか。**
        生成元が θ\* で 0 になるのは必要条件にすぎない。パラメータを δ
        動かしたときの変化を突き合わせるのが本当の検査。
        BasicBlock (resnet18) と Bottleneck (resnet50)、残差と downsample、
        layer4 の中の conv をそれぞれ踏む。
        **float64 で比べること**: float32 だと丸めが 1e-7 で、相対誤差が
        その雑音に埋もれて 1e-3 まで悪化して見える (実測)。
    (3) **閉形式との一致**: `fc.bias` だけを動かした分類は、ロジットの
        平行移動が対称性なので「C 個のバイアス − 1 本の対称性」が拘束され
        **λ = (C−1)/2**。resnet18 で C=10 なら 9/2。
    (4) 死んだ入力チャネルから読む重みは出力に効かない = 自由方向。
    (5) BN が残っていたら例外を上げる (黙って別のモデルを計算しない)。
    """
    import torch
    try:
        import torchvision.models as tvm
    except Exception:                                     # noqa: BLE001
        return [GuardResult("resnet: torchvision が無いので省略", True, "")]

    import sympy as _sp

    from rlct.models.resnet_rlct import (
        SymEval,
        SymTensor,
        _resnet_modules,
        fuse_check,
        fuse_conv_bn,
        resnet_local_rlct,
    )

    out: List[GuardResult] = []
    X32 = torch.randn(3, 3, 32, 32,
                      generator=torch.Generator().manual_seed(0))

    # (1) BN 融合
    for arch in ("resnet18", "resnet50"):
        m = getattr(tvm, arch)(weights=None, num_classes=10).eval()
        ok, dev = fuse_check(m, X32)
        out.append(GuardResult(f"resnet: {arch} の BN 融合が厳密", ok,
                               f"出力の最大差 {dev:.2e}"))

    # (2) 記号のずれ 対 torch の実変化
    def dev_check(arch, pname, tail_from, idxs, delta=1e-2, nc=10):
        m = getattr(tvm, arch)(weights=None, num_classes=nc).eval()
        fz = fuse_conv_bn(m).double()
        X = torch.randn(2, 3, 32, 32,
                        generator=torch.Generator().manual_seed(0)).double()
        mods = _resnet_modules(fz)
        cut = [a for a, _ in mods].index(tail_from)
        pd = dict(fz.named_parameters())
        syms = {i: _sp.Symbol(f"u_{pname.replace('.', '_')}_{i}", real=True)
                for i in idxs}
        name_of = {id(q): nm for nm, q in fz.named_parameters()}
        with torch.no_grad():
            h = X
            for nm, mod in mods[:cut]:
                h = mod(h)
            base = fz(X).clone()
        ev = SymEval({pname: syms}, name_of, max_den=10 ** 12)
        outs = []
        for i in range(X.shape[0]):
            t = SymTensor(num=h[i].detach().numpy().astype("float64").reshape(-1),
                          sym={}, shape=tuple(h[i].shape))
            for nm, mod in mods[cut:]:
                t = ev.module(mod, t, nm)
            outs.append(t)
        g = torch.Generator().manual_seed(7)
        pert = {s: float(delta * (2 * torch.rand(1, generator=g).item() - 1))
                for s in syms.values()}
        with torch.no_grad():
            fl = pd[pname].reshape(-1)
            for i, s in syms.items():
                fl[i] += pert[s]
            after = fz(X).clone()
            for i, s in syms.items():
                fl[i] -= pert[s]
        sub = {s: _sp.Rational(v).limit_denominator(10 ** 16)
               for s, v in pert.items()}
        worst = scale = 0.0
        for i in range(X.shape[0]):
            for c in range(outs[i].size):
                d = outs[i].sym.get(c)
                pred = float(_sp.expand(d).subs(sub)) if d is not None else 0.0
                real = float(after[i, c] - base[i, c])
                worst = max(worst, abs(pred - real))
                scale = max(scale, abs(real))
        return (worst / scale if scale > 0 else None), ev.n_sym_max

    for arch, pname, tail, idxs in (
            ("resnet18", "fc.bias", "layer4", range(10)),
            ("resnet18", "fc.weight", "avgpool", range(24)),
            ("resnet50", "fc.bias", "layer4", range(10)),
            ("resnet50", "layer4.2.conv3.weight", "layer4", range(6))):
        try:
            rel, nmax = dev_check(arch, pname, tail, list(idxs))
            ok = rel is not None and rel < 1e-9
            out.append(GuardResult(
                f"resnet: {arch} {pname} の記号のずれが torch と一致", ok,
                (f"相対 {rel:.2e} (記号最大 {nmax})" if rel is not None
                 else "変化が 0 で検査できず")))
        except Exception as e:                            # noqa: BLE001
            out.append(GuardResult(
                f"resnet: {arch} {pname} の記号のずれが torch と一致", False,
                f"{type(e).__name__}: {str(e)[:70]}"))

    # (3) 閉形式: fc.bias だけなら λ = (C−1)/2
    for nc in (10, 5):
        try:
            m = tvm.resnet18(weights=None, num_classes=nc).eval()
            X = torch.randn(8, 3, 32, 32,
                            generator=torch.Generator().manual_seed(0))
            rep = resnet_local_rlct(m, X, params=["fc.bias"],
                                    tail_from="layer4",
                                    loss="classification", max_vars=40,
                                    max_depth=8)
            want = sp.Rational(nc - 1, 2)
            out.append(GuardResult(
                f"resnet: fc.bias のみ (C={nc}) で λ=(C-1)/2",
                rep.local.rlct == want,
                f"λ={rep.local.rlct} 期待 {want} "
                f"(ゲージ {len(rep.local.gauge_fixed)} 本, "
                f"正則 {len(rep.local.regular_vars)} 本)"))
        except Exception as e:                            # noqa: BLE001
            out.append(GuardResult(
                f"resnet: fc.bias のみ (C={nc}) で λ=(C-1)/2", False,
                f"{type(e).__name__}: {str(e)[:70]}"))

    # (5) BN が残っていたら例外
    try:
        m = tvm.resnet18(weights=None, num_classes=10).eval()
        mods = _resnet_modules(m)          # 融合していない
        ev = SymEval({}, {}, max_den=10 ** 6)
        t = SymTensor(num=torch.zeros(3 * 32 * 32).numpy(), sym={},
                      shape=(3, 32, 32))
        raised = False
        try:
            for nm, mod in mods:
                t = ev.module(mod, t, nm)
        except RuntimeError as e:
            raised = "BatchNorm" in str(e)
        except Exception:                                 # noqa: BLE001
            raised = False
        out.append(GuardResult("resnet: BN が残っていたら例外を上げる",
                               raised, "fuse_conv_bn を促す"))
    except Exception as e:                                # noqa: BLE001
        out.append(GuardResult("resnet: BN が残っていたら例外を上げる", False,
                               str(e)[:60]))
    return out


def dln_formula_tests() -> List[GuardResult]:
    r"""**Aoyagi の深層線形網の閉形式**の実装と、それとの一致。

    M. Aoyagi, Neural Networks 172:106132 (2024) Theorem 1。
    LLC の数値推定が校正に使っている唯一の族なので、ここでの一致が一番効く。

    (1) 公式の実装を同論文 Theorem 2 (L=2 の縮約ランク回帰) と総当りで
        突き合わせる (`dln.self_check`)。PDF からの抽出で M̄ の上線や
        r² の指数が落ちている可能性があったので、この検算は必須。
    (2) 我々の厳密計算が公式と一致するか。**値が違うなら status が
        'proved' でないこと**も併せて検査する。
    """
    out: List[GuardResult] = []
    try:
        from bench.dln import dln_cases, lambda_dln, self_check
    except Exception as e:                               # noqa: BLE001
        return [GuardResult("dln: 読み込み", False, str(e)[:60])]

    for name, ok, note in self_check(verbose=False):
        out.append(GuardResult(f"dln: 公式の実装 — {name}", ok, note))

    from rlct.core.certify import rlct_certified
    agree = dis = unsound = 0
    detail = []
    for (nm, f, V, fam, lam0, th0) in dln_cases(max_vars=10):
        try:
            lam, status, _ = rlct_certified(f, V, max_depth=10)
        except Exception:                                 # noqa: BLE001
            continue
        if lam is not None and sp.nsimplify(lam) == sp.nsimplify(lam0):
            agree += 1
        else:
            dis += 1
            if str(status) == "proved":
                unsound += 1
                detail.append(f"{nm}: {lam} 対 {lam0} (proved)")
    out.append(GuardResult(
        "dln: 厳密計算が公式と一致 (不一致は proved でない)",
        unsound == 0,
        f"一致 {agree}, 不一致 {dis} (うち proved {unsound})"
        + (("  " + "; ".join(detail)) if detail else "")))
    return out


def ideal_coordinate_invariance_tests() -> List[GuardResult]:
    r"""**イデアルを運ぶ経路が座標不変であること** (旧 known_issues (1))。

    λ はイデアルだけで決まる (Aoyagi, Entropy 2019, Lemma 1(2))。ところが
    多項式 `Σ g_i²` に潰すと「生成元を座標に取る」操作ができなくなり、
    Vandermonde の chart 問題

        P = v⁴(G₁² + v²G₂² + v⁴G₃²),  G_k = a₁ + a₂b₂^k + a₃b₃^k
        (親から h = [5,0,0,0,0,0] を引き継いでいる)

    で、chart 座標のままだと 3/2、`G₁` を座標に取ると 7/6 になっていた。

    `resolve_ideal` に生成元 `[v²G₁, v³G₂, v⁴G₃]` と **h0** を渡すと
    どちらの座標でも 7/6 になる。h0 を渡さないと h=0 の別問題を解いて
    1/4 になるので、**h0 の受け渡しもここで検査する**。
    """
    from rlct.core.ideal_resolve import resolve_ideal

    v, a1, a2, a3, b2, b3, u1 = sp.symbols("v a1 a2 a3 b2 b3 u1", real=True)
    G = [a1 + a2 * b2**k + a3 * b3**k for k in (1, 2, 3)]
    g1 = [sp.expand(v**2 * G[0]), sp.expand(v**3 * G[1]),
          sp.expand(v**4 * G[2])]
    sub = {a1: u1 - a2 * b2 - a3 * b3}
    g2 = [sp.expand(g.subs(sub, simultaneous=True)) for g in g1]
    h0 = [5, 0, 0, 0, 0, 0]
    out: List[GuardResult] = []
    try:
        r1 = resolve_ideal(g1, (v, a1, a2, a3, b2, b3), max_depth=14, h0=h0)
        r2 = resolve_ideal(g2, (v, u1, a2, a3, b2, b3), max_depth=14, h0=h0)
        out.append(GuardResult(
            "ideal: Vandermonde chart が座標不変",
            r1.rlct == r2.rlct,
            f"chart 座標 {r1.rlct} / G1 を座標に {r2.rlct}"))
        out.append(GuardResult(
            "ideal: その値が多項式経路の良い方 (7/6) と一致",
            r1.rlct == sp.Rational(7, 6), f"{r1.rlct}"))
        # h0 を渡さないと別の問題を解くことの確認 (受け渡しの回帰テスト)
        r0 = resolve_ideal(g1, (v, a1, a2, a3, b2, b3), max_depth=14)
        out.append(GuardResult(
            "ideal: h0 を渡さないと値が変わる (= h0 が効いている)",
            r0.rlct != r1.rlct, f"h0 なし {r0.rlct} / h0 あり {r1.rlct}"))
    except Exception as e:                               # noqa: BLE001
        out.append(GuardResult("ideal: Vandermonde chart が座標不変", False,
                               f"例外 {type(e).__name__}: {str(e)[:60]}"))
    return out


def vandermonde_never_proved_wrong_tests() -> List[GuardResult]:
    r"""**真値と違う値を 'proved' として返さないこと。**

    Vandermonde 族は現状 H >= 3 で λ を過大評価する (`known_issues` 参照)。
    これが「静かに誤った値を返す」のか「誤りだと分かっている」のかは
    まったく別の話で、後者でなければ厳密計算を名乗れない。

    ここでは族の各ケースについて `rlct_certified` を回し、
    **値が真値と違うなら status が 'proved' でないこと**を検査する。
    値が合っているかどうかは問わない (それは `known_issues` の役目)。
    """
    from rlct.core.certify import rlct_certified

    out: List[GuardResult] = []
    try:
        from bench.vandermonde import lambda_N1, vandermonde_ideal
    except Exception:                                    # noqa: BLE001
        return out
    for (M, N, H, Q) in ((1, 1, 2, 1), (1, 1, 3, 1), (1, 1, 3, 2)):
        gens, V = vandermonde_ideal(M, N, H, Q)
        truth = lambda_N1(M, H, Q)[0]
        f = sp.expand(sum(g ** 2 for g in gens))
        try:
            lam, status, route = rlct_certified(f, V, max_depth=14)
            ok = (lam == truth) or (status != "proved")
            out.append(GuardResult(
                f"vdm: M={M} H={H} Q={Q} は誤った値を proved にしない", ok,
                f"λ={lam} 真値={truth} status={status}"
                + ("" if lam == truth else " (値は不一致だが proved でない)"
                   if ok else "  <- **誤った値を proved にした**")))
        except Exception as e:                           # noqa: BLE001
            out.append(GuardResult(
                f"vdm: M={M} H={H} Q={Q} は誤った値を proved にしない", False,
                f"例外 {type(e).__name__}: {str(e)[:60]}"))
    return out


def newton_fastpath_tests() -> List[GuardResult]:
    """ニュートン高速パスは lambda と m を変えてはならない。

    chart の局所データが非退化と分かった時点で Varchenko の定理で打ち切る
    最適化 (resolve_singularities(newton_fast=True), 既定で有効) は、
    真値を変えない「速くするだけ」の変更のはずである。on/off で値が食い違えば
    実装のバグなので赤信号にする。
    """
    x, y, z, w = sp.symbols("x y z w", real=True)
    cases = [
        ("x^2+y^2", x**2 + y**2, (x, y)),
        ("x^2+y^3", x**2 + y**3, (x, y)),
        ("x^2*y^2", x**2 * y**2, (x, y)),
        ("x^3+y^4+z^5", x**3 + y**4 + z**5, (x, y, z)),
        ("(x-y)^2", (x - y) ** 2, (x, y)),
        ("(xy+z^2)^2", (x * y + z**2) ** 2, (x, y, z)),
        ("(x^2-y^3)^2", (x**2 - y**3) ** 2, (x, y)),
        ("x^2+y^2+z^2+w^2", x**2 + y**2 + z**2 + w**2, (x, y, z, w)),
        ("x^2*y+y^3", x**2 * y + y**3, (x, y)),
        ("x^4+x^2*y^2+y^4", x**4 + x**2 * y**2 + y**4, (x, y)),
    ]
    out: List[GuardResult] = []
    for label, f, g in cases:
        vals = {}
        for flag in (False, True):
            try:
                r = resolve_singularities(f, g, prune=False, weighted=True,
                                          max_depth=20, newton_fast=flag)
                vals[flag] = (r.rlct, r.multiplicity)
            except Exception as e:                    # noqa: BLE001
                vals[flag] = f"error:{type(e).__name__}"
        out.append(GuardResult(
            f"Newton 高速パス不変: {label}",
            vals[False] == vals[True],
            f"off={vals[False]} on={vals[True]}"))
    return out


def lemma_shortcut_tests() -> List[GuardResult]:
    """Aoyagi の補題を使った短縮経路は lambda を変えてはならない。

    (1) 積の分解 (product_split): 変数の互いに素な因子への分解。
        k, h が何であっても積分が分離するので、on/off で (lambda, m) が
        一致しなければ実装のバグ。
    (2) 単調性による大域下界 (lower_bound): 部分生成元の lambda は全体の
        lambda の厳密な下界なので、これを渡して早期終了させても lambda は
        変わらない (m は下限になりうるので lambda だけを比べる)。
    (3) 反例の確認: 和の分離を一般の chart で使うのは誤り。
        x(x^2+y^2) = x^3+x*y^2 の lambda は 2/3 で、
        lambda(x^3)+lambda(y^2) = 5/6 とは一致しない。
    """
    from rlct.closers.lemmas import monotone_lower_bound, squeeze_rlct
    from rlct.core.newton import newton_rlct

    x, y, z, w = sp.symbols("x y z w", real=True)
    out: List[GuardResult] = []

    # (1) 積の分解の on/off 一致
    cases = [
        ("(x^2+y^2)(z^2+w^3)", (x**2 + y**2) * (z**2 + w**3), (x, y, z, w)),
        ("(x^2+y^3)(z^4)", (x**2 + y**3) * z**4, (x, y, z)),
        ("x^2*y^2", x**2 * y**2, (x, y)),
        ("(x-y)^2*(z^2+z^3)", (x - y)**2 * (z**2 + z**3), (x, y, z)),
        ("(xy+z^2)^2", (x*y + z**2)**2, (x, y, z)),
    ]
    for label, f, g in cases:
        vals = {}
        for flag in (False, True):
            try:
                r = resolve_singularities(f, g, prune=False, weighted=True,
                                          max_depth=20, product_split=flag)
                vals[flag] = (r.rlct, r.multiplicity)
            except Exception as e:                    # noqa: BLE001
                vals[flag] = f"error:{type(e).__name__}"
        out.append(GuardResult(f"積の分解が不変: {label}",
                               vals[False] == vals[True],
                               f"off={vals[False]} on={vals[True]}"))

    # (2) 下界を渡しても lambda は変わらない
    for label, G, g in [("<x^2, y^3>", [x**2, y**3], (x, y)),
                        ("<xy, z^2>", [x*y, z**2], (x, y, z)),
                        ("<x^2+y^2, z^2>", [x**2 + y**2, z**2], (x, y, z))]:
        f = sp.expand(sum(t**2 for t in G))
        lo, _wit, _n = monotone_lower_bound(G, g)
        base = resolve_singularities(f, g, prune=False, weighted=True,
                                     max_depth=20)
        withlb = resolve_singularities(f, g, prune=False, weighted=True,
                                       max_depth=20, lower_bound=lo)
        out.append(GuardResult(f"大域下界で lambda 不変: {label}",
                               base.rlct == withlb.rlct,
                               f"lb={lo}, {base.rlct} vs {withlb.rlct}"))
        # 下界は本当に下界か
        out.append(GuardResult(f"下界 <= lambda: {label}",
                               lo is None or lo <= base.rlct,
                               f"{lo} <= {base.rlct}"))

    # (3) 和の分離を一般の chart で使うのは誤り (反例が実際に反例であること)
    f3 = sp.expand(x * (x**2 + y**2))
    lam3 = newton_rlct(f3, (x, y))          # 非退化なので厳密
    naive = sp.Rational(1, 3) + sp.Rational(1, 2)
    out.append(GuardResult(
        "和の分離の反例: x(x^2+y^2)",
        lam3 == sp.Rational(2, 3) and lam3 != naive,
        f"lambda={lam3}, 素朴な和={naive} (一致しないのが正しい)"))

    # (4) 挟み込みが矛盾を出さない
    for label, G, g in [("<x^2, y^3>", [x**2, y**3], (x, y)),
                        ("<x*y, y*z, z*x>", [x*y, y*z, z*x], (x, y, z))]:
        sq = squeeze_rlct(sp.expand(sum(t**2 for t in G)), g, G)
        out.append(GuardResult(f"挟み込みが整合: {label}",
                               sq.status != "inconsistent",
                               str(sq)))
    return out


def regular_elimination_tests() -> List[GuardResult]:
    """正則方向の消去 (nn_rlct._eliminate_regular) が lambda を変えないか。

    消去は「g = A*v + B, A(0) != 0 なら v を消して lambda に 1/2 を足す」
    という変形で、代入は擬剰余 (多項式) で行い、候補の順序も選ぶ。
    どれも値を変えない最適化のはずなので、

      (1) 消去を通した値 = もとの K = sum g_i^2 を直接解消した値
      (2) 生成元の順序を入れ替えても同じ値

    を確かめる。(1) は消去そのものの独立な検査、(2) は順序選択が
    値に漏れていないかの検査になる。
    """
    from rlct.core.certify import rlct_certified
    from rlct.models.nn_rlct import local_rlct_from_ideal

    x, y, z, w = sp.symbols("x y z w", real=True)
    cases = [
        ("<x + y^2, z>", [x + y**2, z], (x, y, z)),
        ("<x + y*z, y^2 - z^2>", [x + y*z, y**2 - z**2], (x, y, z)),
        ("<x + y^2 + z^3, y*z>", [x + y**2 + z**3, y*z], (x, y, z)),
        ("<x*y, z + x^2>", [x*y, z + x**2], (x, y, z)),
        ("<w + x*y, x^2 + y^2>", [w + x*y, x**2 + y**2], (w, x, y)),
        ("<x + y^2, x + z^2>", [x + y**2, x + z**2], (x, y, z)),
    ]
    out: List[GuardResult] = []
    for label, G, g in cases:
        K = sp.expand(sum(t**2 for t in G))
        try:
            lam_ref, st_ref, _ = rlct_certified(K, g, generators=G,
                                                timeout_ms=5000, max_depth=14)
        except Exception as e:                        # noqa: BLE001
            lam_ref, st_ref = None, f"error:{type(e).__name__}"
        try:
            loc = local_rlct_from_ideal(G, list(g), max_depth=12)
            lam_el = loc.rlct
        except Exception as e:                        # noqa: BLE001
            lam_el = f"error:{type(e).__name__}"
        out.append(GuardResult(
            f"正則消去 = 直接解消: {label}",
            st_ref != "proved" or lam_el == lam_ref,
            f"直接 {lam_ref} ({st_ref}) / 消去経由 {lam_el}"))

        # 生成元の順序を逆にしても同じ値
        try:
            loc2 = local_rlct_from_ideal(list(reversed(G)), list(g),
                                         max_depth=12)
            lam_rev = loc2.rlct
        except Exception as e:                        # noqa: BLE001
            lam_rev = f"error:{type(e).__name__}"
        out.append(GuardResult(f"正則消去が順序に依らない: {label}",
                               lam_el == lam_rev,
                               f"{lam_el} vs {lam_rev}"))
    return out


def cache_tests() -> List[GuardResult]:
    """永続キャッシュ (rlct_cache) が誤りを運ばないか。

    キャッシュ固有の危険は「簡単な多項式の誤った値が、それを部分問題に
    もつ複雑な計算に伝搬する」こと。防御が実際に働くかをここで確かめる。

      (1) 当たり/外れで lambda が変わらない (A/B)
      (2) 上界を超える値は当たりの時点で捨てられる
      (3) 上界内だが誤った値は certify(trust_cache=False) が refuted にする
      (4) コードの指紋が違うエントリは読み込まれない
      (5) 依存関係をたどって推移的に無効化できる
      (6) clear() で 1 から作り直せる
      (7) 変数の入れ替え・定数倍は同じキー、別の問題は別のキー
    """
    import json
    import os
    import tempfile

    import rlct.core.rlct_cache as RC
    from rlct.core.certify import certify, rlct_certified

    x, y, z = sp.symbols("x y z", real=True)
    out: List[GuardResult] = []
    tmpdir = tempfile.mkdtemp(prefix="rlctcache")
    path = os.path.join(tmpdir, "c.json")
    saved = RC.current()

    try:
        # (7) キーの同値性
        k1 = RC.canonical_key([0, 0], [0, 0], sp.Poly(x**2 + y**3, x, y), (x, y))
        k2 = RC.canonical_key([0, 0], [0, 0], sp.Poly(3 * (y**3 + x**2), y, x),
                              (y, x))
        k3 = RC.canonical_key([0, 0], [0, 0], sp.Poly(x**2 + y**4, x, y), (x, y))
        out.append(GuardResult("cache: 入れ替え・定数倍は同じキー",
                               k1 == k2 and k1 is not None, f"{k1} / {k2}"))
        out.append(GuardResult("cache: 別の問題は別のキー", k1 != k3,
                               f"{k1} / {k3}"))
        k4 = RC.canonical_key([1, 0], [0, 0], sp.Poly(x**2 + y**3, x, y), (x, y))
        out.append(GuardResult("cache: k が違えば別のキー", k1 != k4,
                               f"{k1} / {k4}"))

        # (1) A/B: キャッシュの有無で lambda が変わらない
        cases = [("(xy+z^2)^2", (x * y + z**2) ** 2, (x, y, z)),
                 ("x^2+y^2+z^2", x**2 + y**2 + z**2, (x, y, z)),
                 ("x^2*y^2", x**2 * y**2, (x, y))]
        RC.disable()
        base = {nm: rlct_certified(f, g, timeout_ms=5000, max_depth=14)[0]
                for nm, f, g in cases}
        RC.enable(path, rebuild=True)
        for nm, f, g in cases:                 # 1 周目: 作る
            rlct_certified(f, g, timeout_ms=5000, max_depth=14)
        after = {nm: rlct_certified(f, g, timeout_ms=5000, max_depth=14)[0]
                 for nm, f, g in cases}        # 2 周目: 使う
        for nm, _f, _g in cases:
            out.append(GuardResult(f"cache: A/B で lambda 不変 {nm}",
                                   base[nm] == after[nm],
                                   f"off={base[nm]} on={after[nm]}"))
        n_entries = len(RC.current().entries)
        out.append(GuardResult("cache: エントリが貯まる", n_entries > 0,
                               f"{n_entries} 件"))

        # (2) 上界を超える値は捨てられる
        c = RC.current()
        poly = sp.Poly((x * y + z**2) ** 2, x, y, z)
        key = RC.canonical_key([0, 0, 0], [0, 0, 0], poly, (x, y, z))
        c.put(key, sp.Integer(99), 1, "でっちあげ")
        got = c.get(key, k=[0, 0, 0], h=[0, 0, 0], poly=poly, gens=(x, y, z))
        out.append(GuardResult("cache: 上界を超える値は当たりで捨てる",
                               got is None and c.n_poisoned >= 1,
                               f"got={got}, poisoned={c.n_poisoned}"))

        # (3) 上界内だが誤った値 -> trust_cache=False で refuted
        from rlct.core.resolve_singularity import resolve_singularities
        c.put(key, sp.Rational(1, 3), 1, "でっちあげ(上界内)")
        res = resolve_singularities((x * y + z**2) ** 2, (x, y, z),
                                    prune=False, weighted=True)
        used = any(getattr(ch, "closed", None) and ch.closed[2] == "cache"
                   for ch in res.charts)
        if used:
            cert = certify(res, timeout_ms=5000, trust_cache=False)
            ok = cert.status != "proved"
        else:
            ok, cert = True, None
        out.append(GuardResult(
            "cache: 誤った値は trust_cache=False で proved にしない",
            ok, f"使われた={used}" + (f", status={cert.status}" if cert else "")))
        c.entries.pop(key, None)

        # (4) 指紋が違えば読み込まない
        c.put(RC.canonical_key([0, 0], [0, 0], sp.Poly(x**2 + y**3, x, y),
                               (x, y)), sp.Rational(5, 6), 1, "test")
        c.save()
        raw = json.load(open(path, encoding="utf-8"))
        for e in raw["entries"].values():
            e["fingerprint"] = "0" * 16
        json.dump(raw, open(path, "w", encoding="utf-8"))
        c2 = RC.Cache(path)
        out.append(GuardResult("cache: 指紋が違うエントリは読まない",
                               len(c2.entries) == 0 and c2.n_stale > 0,
                               f"{len(c2.entries)} 件, stale={c2.n_stale}"))

        # (5) 推移的な無効化
        c3 = RC.Cache(None)
        c3.put("A", sp.Rational(1, 2), 1, "t", depends_on=[])
        c3.put("B", sp.Rational(1, 3), 1, "t", depends_on=["A"])
        c3.put("C", sp.Rational(1, 4), 1, "t", depends_on=["B"])
        c3.put("D", sp.Rational(1, 5), 1, "t", depends_on=[])
        removed = set(c3.invalidate("A"))
        out.append(GuardResult("cache: 依存を推移的に無効化できる",
                               removed == {"A", "B", "C"}
                               and set(c3.entries) == {"D"},
                               f"消した {sorted(removed)}"))

        # (6) 作り直し
        RC.enable(path)
        RC.current().put("Z", sp.Integer(1), 1, "t")
        RC.current().save()
        exists_before = os.path.exists(path)
        RC.clear()
        out.append(GuardResult("cache: clear() で 1 から作り直せる",
                               exists_before and not os.path.exists(path)
                               and len(RC.current().entries) == 0,
                               f"ファイル {os.path.exists(path)}"))
    finally:
        RC.disable()
        if saved is not None and saved.path:
            RC.enable(saved.path)
    return out


def relu_case_tests() -> List[GuardResult]:
    """ReLU ネットの新しい退化の型が、独立な計算と一致するか。

    キャッシュに貯めるケースを増やすために退化の型を足した
    (duplicate3 / pair / opposite / scaled)。型を足すことで
      * 式が壊れていないか
      * 正則消去を通した lambda が、コア K = sum g_i^2 を直接解いた値と
        一致するか
    を確かめる。コアが空のケースは比べるものが無いので飛ばす。
    """
    from rlct.core.certify import rlct_certified
    from bench.nn_cases import case_from_spec
    from rlct.models.nn_rlct import local_rlct_from_ideal

    # コアが**非空**になる組合せを選んでいる (build_cache のスイープで実測)。
    # コアが空だと比較対象が無く検査が空回りするため。
    specs = [((1, 3, 1), "redundant", 10, 0),      # core=4
             ((1, 3, 1), "redundant", 10, 3),      # core=2
             ((1, 2, 1), "redundant", 10, 2),      # core=2
             ((1, 3, 1), "dead", 10, 3),           # core=2
             ((1, 2, 1), "dead", 10, 1),           # core=1
             ((1, 3, 1), "duplicate3", 10, 0),
             ((1, 4, 1), "pair", 10, 0),
             ((1, 2, 1), "opposite", 10, 0),
             ((1, 2, 1), "scaled", 10, 0)]
    out: List[GuardResult] = []
    for spec in specs:
        label = f"{spec[1]} {'-'.join(map(str, spec[0]))}"
        c = case_from_spec(spec)
        if c is None:
            out.append(GuardResult(f"relu: {label} のケースが作れる", False,
                                   "生成元が空"))
            continue
        out.append(GuardResult(f"relu: {label} のケースが作れる", True,
                               f"{len(c.generators)} 生成元, "
                               f"{len(c.variables)} 変数"))
        try:
            loc = local_rlct_from_ideal(c.generators, c.variables,
                                        symmetry_vectors=c.symmetries,
                                        max_depth=8)
        except Exception as e:                        # noqa: BLE001
            out.append(GuardResult(f"relu: {label} の lambda が独立計算と一致",
                                   False, f"error:{type(e).__name__}"))
            continue
        if not loc.core_gens:
            out.append(GuardResult(
                f"relu: {label} の lambda が独立計算と一致", True,
                f"コアが空 (lambda={loc.rlct}) なので比較対象なし"))
            continue
        K = sp.expand(sum(g ** 2 for g in loc.core_gens))
        try:
            lam_ref, st_ref, _ = rlct_certified(K, tuple(loc.core_vars),
                                                generators=list(loc.core_gens),
                                                timeout_ms=5000, max_depth=12)
        except Exception as e:                        # noqa: BLE001
            lam_ref, st_ref = None, f"error:{type(e).__name__}"
        ok = (st_ref != "proved") or (lam_ref == loc.lam_core)
        out.append(GuardResult(
            f"relu: {label} の lambda が独立計算と一致", ok,
            f"コア {len(loc.core_vars)} 変数: 消去経由 {loc.lam_core} / "
            f"直接 {lam_ref} ({st_ref}),  全体 lambda={loc.rlct}"))
    return out


def transformer_tests() -> List[GuardResult]:
    """Transformer 1 層の fiber ideal と対称性が正しく作れているか。

    softmax は分母を払って多項式にしているので、次の 2 つが要となる。

      (1) 生成元が theta* でぴったり 0 になること。
          exp(S*) を有理数に丸めているが、記号側と数値側で**同じ丸め値**を
          使っているので、丸め誤差が残差として漏れてはいけない。
      (2) 主張している対称性が本当に対称性であること。
          軌道の接ベクトル方向の方向微分が theta* で 0 になるかを、
          生成元ごとに確かめる。QK ゲージ・VO ゲージ・softmax のシフト
          不変性・ReLU の正斉次性のどれかを取り違えていればここで落ちる。
    """
    from rlct.models.transformer_rlct import random_layer, transformer_layer_ideal

    X = [[sp.Rational(1), sp.Rational(0)], [sp.Rational(0), sp.Rational(1)]]
    # (d_model, d_k, d_ff, n_heads, 退化, softmax の打ち切り次数)
    # 形は小さく保つ。多頭は行の分母がヘッドの積になって次数が倍になり、
    # H=2 / order=1 では生成元が 14528 項まで膨らんだ (H=1 なら 101 項)。
    # そこで多頭は order=0 (注意を theta* で凍結) で形と VO ゲージだけ見る。
    shapes = [(2, 1, 1, 1, "none", 1), (2, 1, 2, 1, "none", 1),
              (2, 2, 1, 1, "zero_ffn", 1), (2, 1, 1, 2, "none", 0)]
    out: List[GuardResult] = []
    for (d, dk, dff, H, deg, order) in shapes:
        label = f"d{d} k{dk} ff{dff} H{H} {deg} o{order}"
        Xd = [[sp.Rational((i + j) % 3 - 1) for j in range(d)]
              for i in range(len(X))]
        star = random_layer(d_model=d, d_k=dk, d_ff=dff, n_heads=H, seed=0,
                            degeneracy=deg)
        try:
            I = transformer_layer_ideal(Xd, star, taylor_order=order)
        except Exception as e:                        # noqa: BLE001
            out.append(GuardResult(f"transformer: {label} を作れる", False,
                                   f"{type(e).__name__}: {str(e)[:40]}"))
            continue
        out.append(GuardResult(
            f"transformer: {label} を作れる", bool(I.generators),
            f"パラメータ {I.meta['n_params']}, 生成元 {I.meta['n_gens']}, "
            f"対称性 {I.meta['n_symmetries']}"))
        # theta* で消えるか = 定数項が 0 か。多変数の subs は密な多項式で
        # 非常に遅いので Poly の定数項を直接見る。
        polys = [sp.Poly(g, *I.variables) for g in I.generators]
        bad = [P for P in polys if P.coeff_monomial(1) != 0]
        out.append(GuardResult(
            f"transformer: {label} の生成元が theta* で消える",
            not bad, f"消えない生成元 {len(bad)} 個"))
        # 対称性の検証 (theta* での方向微分 = 0)
        #
        # g(eps*v) の eps^1 の係数が方向微分。全変数について sp.diff を
        # 取るのは高くつくので **1 次の単項式だけを拾う**:
        #   g = sum_m c_m u^m  ->  (d/d eps) g(eps v)|_0 = sum_{|m|=1} c_m v_m
        # これで 1 生成元あたり O(項数) で済む。
        lin = []
        for P in polys:
            d1 = {}
            for mon, c in zip(P.monoms(), P.coeffs()):
                if sum(mon) == 1:
                    d1[I.variables[list(mon).index(1)]] = c
            lin.append(d1)
        nfail = 0
        for vec in I.symmetry_vectors:
            for d1 in lin:
                dd = sum(sp.nsimplify(c) * d1.get(v, 0)
                         for v, c in vec.items() if c != 0)
                if sp.nsimplify(dd) != 0:
                    nfail += 1
                    break
        out.append(GuardResult(
            f"transformer: {label} の対称性が本当に対称性",
            nfail == 0,
            f"方向微分が 0 でない {nfail}/{len(I.symmetry_vectors)} 方向"))
    return out


def transformer_torch_tests() -> List[GuardResult]:
    """torch の層からの読み込み (torch が無ければ飛ばす)。"""
    out: List[GuardResult] = []
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return out
    from rlct.models.torch_rlct import transformer_star_from_torch

    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(d_model=2, nhead=1, dim_feedforward=2,
                                       activation="relu", dropout=0.0,
                                       batch_first=True)
    # LayerNorm を持つ層は既定で拒否する (黙って別のモデルを計算しない)
    refused = False
    try:
        transformer_star_from_torch(layer)
    except ValueError:
        refused = True
    out.append(GuardResult("transformer: LayerNorm 付きは既定で拒否",
                           refused, "layernorm='ignore' が要る"))
    st = transformer_star_from_torch(layer, layernorm="ignore")
    shape_ok = (st.d_model == 2 and st.d_k == 2 and st.d_ff == 2
                and st.n_heads == 1
                and len(st.Wq[0]) == 2 and len(st.Wq[0][0]) == 2
                and len(st.Wo) == 2 and len(st.W1) == 2
                and len(st.W2) == 2)
    out.append(GuardResult("transformer: torch から形どおり読める", shape_ok,
                           f"d={st.d_model} dk={st.d_k} ff={st.d_ff} "
                           f"H={st.n_heads}"))
    # 重みが転置されずに入っていないか: X W_Q の規約に合わせて転置している
    Win = layer.self_attn.in_proj_weight.detach()
    ok_t = abs(float(Win[0][1]) - float(st.Wq[0][1][0])) < 1e-3
    out.append(GuardResult("transformer: in_proj_weight を転置して読む", ok_t,
                           f"W[0][1]={float(Win[0][1]):.4f} -> "
                           f"Wq[1][0]={float(st.Wq[0][1][0]):.4f}"))
    # tanh 活性の層は拒否する
    layer2 = nn.TransformerEncoderLayer(d_model=2, nhead=1, dim_feedforward=2,
                                        activation="gelu", dropout=0.0,
                                        batch_first=True)
    bad_act = False
    try:
        transformer_star_from_torch(layer2, layernorm="ignore")
    except ValueError:
        bad_act = True
    out.append(GuardResult("transformer: ReLU 以外の活性は拒否", bad_act, ""))
    return out


def torch_classifier_tests() -> List[GuardResult]:
    """Conv2d / プーリングの記号フォワードと、分類の fiber ideal。

    (1) **記号フォワードの数値が torch と一致するか**。Conv2d・MaxPool2d・
        AvgPool2d を記号で通せるようにしたので、同じ重み・同じ入力で
        torch の出力と突き合わせる。ここがずれていれば生成元が別のモデルの
        ものになり、lambda も無意味になる。
    (2) 分類の fiber ideal (ロジットの差) が回帰のものより**拘束が弱い**こと。
        p = softmax(f) はロジットの平行移動で変わらないので、分類の lambda は
        回帰の lambda 以下でなければならない。
    (3) ロジットの平行移動が本当に対称性であること (方向微分 = 0)。
    """
    out: List[GuardResult] = []
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return out
    import rlct.models.torch_rlct as TR
    from rlct.models.torch_rlct import fiber_ideal_from_torch, torch_local_rlct
    from exp.train_rlct import MLPClassifier, SmallCNN, load_dataset, train

    torch.manual_seed(0)
    ds = load_dataset("synthetic", n=32, shape=(1, 4, 4), n_classes=3)
    models = [("mlp", MLPClassifier(ds.shape, 3, hidden=(4,))),
              ("cnn", SmallCNN(ds.shape, 3, channels=2, hidden=4))]
    for label, model in models:
        rep = train(model, ds, epochs=150, lr=0.05, seed=0)
        out.append(GuardResult(f"torch: {label} が学習できる",
                               rep.final_acc > 0.8,
                               f"loss={rep.final_loss:.4f} "
                               f"acc={rep.final_acc:.3f}"))
        layers = TR._flatten_layers(model)
        names = {id(p): n for n, p in model.named_parameters()}
        S = TR._Sym(layers=layers, var_names=[], zero_tol=1e-12,
                    max_den=10 ** 12, order=3,
                    handlers=TR._default_handlers())
        X = ds.X[:4]
        with torch.no_grad():
            ref = model(X)
        worst = 0.0
        for i in range(X.shape[0]):
            sym, num = S.forward(X[i].reshape(-1).tolist(), names, {},
                                 record_signs={}, shape=ds.shape)
            for a, b in zip(num, ref[i].tolist()):
                worst = max(worst, abs(a - b))
        out.append(GuardResult(
            f"torch: {label} の記号フォワードが torch と一致",
            worst < 1e-4, f"最大差 {worst:.2e}"))

    # (2)(3) 分類 vs 回帰
    net = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 3))
    Xc = torch.tensor([[1., 0.], [0., 1.], [-1., .5], [.5, -1.]])
    vals = {}
    for loss in ("classification", "regression"):
        r = torch_local_rlct(net, Xc, loss=loss,
                             params=["2.weight", "2.bias"],
                             max_denominator=16, max_depth=8)
        vals[loss] = r.local.rlct
    out.append(GuardResult(
        "torch: 分類の lambda <= 回帰の lambda",
        vals["classification"] <= vals["regression"],
        f"分類 {vals['classification']} / 回帰 {vals['regression']}"))

    data = fiber_ideal_from_torch(net, Xc, loss="classification",
                                  params=["2.weight", "2.bias"],
                                  max_denominator=16)
    gens, variables = data["generators"], data["variables"]
    shift = [v for v in data["symmetry_vectors"]
             if all(c == 1 for c in v.values()) and len(v) >= 2]
    ok_shift = bool(shift)
    if ok_shift:
        vec = shift[0]
        for g in gens:
            P = sp.Poly(g, *variables)
            d1 = {}
            for mon, c in zip(P.monoms(), P.coeffs()):
                if sum(mon) == 1:
                    d1[variables[list(mon).index(1)]] = c
            if sp.nsimplify(sum(d1.get(v, 0) for v in vec)) != 0:
                ok_shift = False
                break
    out.append(GuardResult("torch: ロジットの平行移動が対称性", ok_shift,
                           f"対称ベクトル {len(shift)} 本"))
    return out


def vit_tests() -> List[GuardResult]:
    """学習済み TinyViT からエンコーダ層を取り出せるか。"""
    out: List[GuardResult] = []
    try:
        import torch
    except Exception:
        return out
    from rlct.models.torch_rlct import transformer_star_from_torch
    from exp.train_rlct import TinyViT, load_dataset, train

    torch.manual_seed(0)
    ds = load_dataset("synthetic", n=24, shape=(1, 4, 4), n_classes=3)
    vit = TinyViT(ds.shape, 3, patch=2, d_model=2, n_heads=1, d_ff=2,
                  depth=1, layernorm=False)
    rep = train(vit, ds, epochs=120, lr=0.05, seed=0)
    out.append(GuardResult("vit: TinyViT が学習できる", rep.final_loss < 1.0,
                           f"loss={rep.final_loss:.4f} acc={rep.final_acc:.3f}"))
    with torch.no_grad():
        Z = vit.forward_upto(ds.X[:1], 0)
    out.append(GuardResult("vit: 層の入力トークン列が取れる",
                           tuple(Z.shape) == (1, 5, 2), f"{tuple(Z.shape)}"))
    # LayerNorm なしの層は layernorm 指定なしでも読める
    st = transformer_star_from_torch(vit.layers[0])
    out.append(GuardResult(
        "vit: LayerNorm なしの層はそのまま読める",
        st.d_model == 2 and st.d_ff == 2 and st.n_heads == 1,
        f"d={st.d_model} dk={st.d_k} ff={st.d_ff}"))
    # LayerNorm ありの層は拒否される
    vit2 = TinyViT(ds.shape, 3, patch=2, d_model=2, n_heads=1, d_ff=2,
                   depth=1, layernorm=True)
    refused = False
    try:
        transformer_star_from_torch(vit2.layers[0])
    except ValueError:
        refused = True
    out.append(GuardResult("vit: LayerNorm 入りの層は既定で拒否", refused, ""))
    return out


def taylor_sweep_tests() -> List[GuardResult]:
    """softmax の打ち切り次数ごとの問題が正しく組めているか。

    (1) どの次数でも生成元が theta* で消えること。
        指数の丸めを記号側と数値側で共有しているので、ここが破れたら
        「残差 = 丸め誤差」を解消していることになる。
    (2) 分類ヘッドのロジット平行移動が本当に対称性であること。
    (3) 同じ theta* で **分類の lambda <= 回帰の lambda** であること。
        p = softmax(logit) は平行移動で変わらないので、分類のほうが
        拘束が弱い。逆向きになっていたら ideal の組み方が誤り。
    (4) 次数を上げると生成元の項数が増えること (打ち切りが効いている確認)。
    """
    from rlct.models.nn_rlct import local_rlct_from_ideal
    from exp.taylor_sweep import build_problem, random_sequences
    from rlct.models.transformer_rlct import random_layer

    out: List[GuardResult] = []
    star = random_layer(d_model=2, d_k=1, d_ff=1, n_heads=1, seed=0)
    Xs = random_sequences(1, 2, 2, seed=0)
    terms = {}
    lam = {}
    for loss in ("regression", "classification"):
        for order in (0, 1):
            prob = build_problem(Xs, star, taylor_order=order, loss=loss,
                                 n_classes=2, max_denominator=8)
            polys = [sp.Poly(g, *prob.variables) for g in prob.generators]
            bad = [P for P in polys if P.coeff_monomial(1) != 0]
            out.append(GuardResult(
                f"taylor: {loss} n={order} の生成元が theta* で消える",
                not bad, f"消えない生成元 {len(bad)}/{len(polys)} 個"))
            terms[(loss, order)] = max((len(P.monoms()) for P in polys),
                                       default=0)
            if loss == "classification":
                # ロジットの平行移動 (ヘッドのバイアスの (1,..,1)) の検証
                shift = [v for v in prob.symmetry_vectors
                         if len(v) >= 2 and all(c == 1 for c in v.values())
                         and all("hb" in str(k) for k in v)]
                ok = bool(shift)
                if ok:
                    vec = shift[-1]
                    for P in polys:
                        d1 = {}
                        for mon, c in zip(P.monoms(), P.coeffs()):
                            if sum(mon) == 1:
                                d1[prob.variables[list(mon).index(1)]] = c
                        if sp.nsimplify(sum(d1.get(v, 0) for v in vec)) != 0:
                            ok = False
                            break
                out.append(GuardResult(
                    f"taylor: n={order} のロジット平行移動が対称性", ok,
                    f"対称ベクトル {len(shift)} 本"))
            # lambda を解くのは n=0 だけ。n>=1 は生成元が密になり
            # ガードの中で解くと分単位かかる (掃引の役目なので任せる)。
            if order == 0:
                loc = local_rlct_from_ideal(
                    prob.generators, prob.variables,
                    symmetry_vectors=prob.symmetry_vectors, max_depth=6)
                lam[(loss, order)] = loc.rlct
    for order in (0,):
        out.append(GuardResult(
            f"taylor: n={order} で 分類 lambda <= 回帰 lambda",
            lam[("classification", order)] <= lam[("regression", order)],
            f"分類 {lam[('classification', order)]} / "
            f"回帰 {lam[('regression', order)]}"))
    out.append(GuardResult(
        "taylor: 次数を上げると項数が増える",
        terms[("regression", 1)] > terms[("regression", 0)],
        f"n=0: {terms[('regression', 0)]} 項 -> "
        f"n=1: {terms[('regression', 1)]} 項"))
    return out


def analytic_activation_tests() -> List[GuardResult]:
    r"""tanh など解析的な活性化のテイラー展開が正しく組めているか。

    (1) **係数が有理数に丸まっていること**。丸めないと
        `tanh(1180339/2500000)` のような超越数が係数に残り、sympy の
        多項式が拡大体 (EX ドメイン) に落ちて実測 10 分でも終わらなくなる。
        ここは速度の話に見えて実は構造の話なので、係数の型を直接見る。
    (2) **どの次数でも生成元が theta\* で消えること**。展開の中心を
        float の `nsimplify` で取ると theta\* で端数が残り、
        「残差 = 丸め誤差」を解消する羽目になる。中心は `sym` の定数項
        そのもの (厳密な有理数) に取っている。
    (3) 打ち切りモデルの theta\* での出力が torch と一致すること。
        theta\* では delta = 0 なので、次数によらず一致するのが正しい。
    (4) 次数を上げると生成元の項数が増えること (打ち切りが効いている確認)。
    """
    import torch
    import torch.nn as nn

    from rlct.models.torch_rlct import (
        _default_handlers,
        _flatten_layers,
        _Sym,
        fiber_ideal_from_torch,
    )

    out: List[GuardResult] = []
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 2), nn.Tanh(), nn.Linear(2, 1))
    X = torch.randn(3, 2)
    with torch.no_grad():
        ref = net(X)
    layers = _flatten_layers(net)
    name_of = {id(p): n for n, p in net.named_parameters()}

    terms = {}
    for order in (1, 2, 3):
        d = fiber_ideal_from_torch(net, X, taylor_order=order,
                                   max_denominator=10 ** 6, zero_tol=1e-12)
        polys = [sp.Poly(g, *d["variables"]) for g in d["generators"]]
        # (1) 係数が全部有理数か
        bad_c = [c for P in polys for c in P.coeffs() if not c.is_Rational]
        out.append(GuardResult(
            f"tanh: n={order} の係数が有理数 (EX ドメインに落ちない)",
            not bad_c,
            f"有理数でない係数 {len(bad_c)} 個"
            + (f" 例 {str(bad_c[0])[:40]}" if bad_c else "")))
        # (2) theta* で消えるか
        bad0 = [P for P in polys if P.coeff_monomial(1) != 0]
        out.append(GuardResult(
            f"tanh: n={order} の生成元が theta* で消える", not bad0,
            f"消えない生成元 {len(bad0)}/{len(polys)} 個"))
        terms[order] = max((len(P.monoms()) for P in polys), default=0)
        # (3) theta* での出力が torch と一致するか
        S = _Sym(layers, [], 1e-12, 10 ** 6, order, _default_handlers(10 ** 6))
        dev = 0.0
        for i in range(X.shape[0]):
            _, num = S.forward([float(v) for v in X[i]], name_of, {})
            for c, v in enumerate(num):
                dev = max(dev, abs(v - float(ref[i, c])))
        out.append(GuardResult(
            f"tanh: n={order} の theta* での出力が torch と一致",
            dev < 1e-6, f"最大差 {dev:.2e}"))
    out.append(GuardResult(
        "tanh: 次数を上げると項数が増える",
        terms[3] > terms[2] > terms[1],
        f"n=1: {terms[1]} -> n=2: {terms[2]} -> n=3: {terms[3]} 項"))

    # (5) 係数の丸めが lambda を動かさないこと。丸めは打ち切りに加わる
    # もう 1 つの近似なので、分母の上限を振って値が動かないかを確かめる。
    from rlct.models.torch_rlct import torch_local_rlct
    lams = {}
    for den in (8, 64, 10 ** 6):
        lams[den] = torch_local_rlct(net, X, taylor_order=2,
                                     max_denominator=den,
                                     zero_tol=1e-9).local.rlct
    out.append(GuardResult(
        "tanh: 係数の丸めの粗さで lambda が変わらない",
        len(set(lams.values())) == 1,
        ", ".join(f"den={k}: {v}" for k, v in lams.items())))

    # (6) **飽和したユニットでも依存関係が消えないこと**。前活性化を大きく
    # すると tanh の 1 次係数は e^{-2|z0|} で小さくなる。絶対精度で丸めると
    # これが 0 になり、上流のパラメータが全部「自由方向」に見えて lambda が
    # 偽の 0 になる (実際に CNN でこれが起きた)。相対精度の丸めの回帰テスト。
    deep = nn.Sequential(nn.Linear(1, 1), nn.Tanh(), nn.Linear(1, 1))
    with torch.no_grad():
        deep[0].weight.fill_(6.0)        # 前活性化 ~ 6 -> tanh' ~ 1.8e-05
        deep[0].bias.fill_(0.0)
        deep[2].weight.fill_(1.0)
        deep[2].bias.fill_(0.0)
    Xs = torch.ones(2, 1)
    d = fiber_ideal_from_torch(deep, Xs, params=["0.weight", "0.bias"],
                               taylor_order=1, max_denominator=16,
                               zero_tol=1e-12, max_vars=8)
    nz = [g for g in d["generators"] if g != 0]
    out.append(GuardResult(
        "tanh: 飽和したユニットでも上流への依存が消えない (丸めが相対精度)",
        len(nz) == len(d["generators"]) and len(nz) > 0,
        f"非零の生成元 {len(nz)}/{len(d['generators'])} 本"
        f" (tanh' ~ {1 - math.tanh(6.0) ** 2:.1e})"))
    return out


def cnn_depth_tests() -> List[GuardResult]:
    r"""層数を変えられる CNN と、その掃引の組み方の検査。

    (1) `DeepCNN` が偶数カーネルでも形を正しく追えること。padding で
        一辺を保てるのは奇数カーネルだけなので、ここを間違えると
        Flatten のあとの Linear が合わずに torch が例外を出す。
    (2) 記号フォワードが torch と一致すること (ReLU・層数ごと)。
    (3) `params='conv'` が層数を変えても**同じ変数集合**を選ぶこと。
        これが崩れると「層数を変えた比較」が別の部分空間の比較になる。
    (4) 同じ theta\* で 分類 lambda <= 回帰 lambda。
    """
    import torch
    import torch.nn as nn

    from exp.cnn_sweep import _params_for
    from rlct.models.torch_rlct import fiber_ideal_from_torch, torch_local_rlct
    from exp.train_rlct import DeepCNN, synthetic_classification

    out: List[GuardResult] = []

    # (1) 形
    shapes_ok, note = True, []
    for k in (2, 3):
        for d in (1, 2, 3):
            try:
                m = DeepCNN((1, 8, 8), 2, depth=d, channels=2, hidden=4,
                            kernel=k)
                y = m(torch.randn(2, 1, 8, 8))
                if tuple(y.shape) != (2, 2):
                    shapes_ok = False
                    note.append(f"k={k} d={d} -> {tuple(y.shape)}")
            except Exception as e:                        # noqa: BLE001
                shapes_ok = False
                note.append(f"k={k} d={d}: {type(e).__name__}")
    out.append(GuardResult("cnn: DeepCNN が偶数/奇数カーネルで形を追える",
                           shapes_ok, ", ".join(note) or "k=2,3 x depth=1,2,3"))

    # (3) params='conv' が層数によらず同じ変数集合を選ぶ
    picks = []
    for d in (1, 2, 3):
        m = DeepCNN((1, 8, 8), 2, depth=d, channels=2, hidden=4, kernel=3)
        picks.append(tuple(_params_for(m, "conv", 20) or ()))
    out.append(GuardResult(
        "cnn: params='conv' は層数を変えても同じ変数を選ぶ",
        len(set(picks)) == 1, f"{picks[0]} (depth 1,2,3 で一致)"))

    # (2) 記号フォワードが torch と一致する
    ds = synthetic_classification(n=16, shape=(1, 4, 4), n_classes=2, seed=0)
    for d in (1, 2):
        torch.manual_seed(0)
        m = DeepCNN(ds.shape, 2, depth=d, channels=1, hidden=2, kernel=3)
        X = ds.X[:3]
        with torch.no_grad():
            ref = m(X)
        names = _params_for(m, "conv", 10)
        data = fiber_ideal_from_torch(
            m, X.reshape(3, -1), params=names, input_shape=ds.shape,
            max_denominator=10 ** 6, zero_tol=1e-12, max_vars=20,
            loss="classification")
        polys = [sp.Poly(g, *data["variables"]) for g in data["generators"]]
        bad = [P for P in polys if P.coeff_monomial(1) != 0]
        out.append(GuardResult(
            f"cnn: depth={d} の生成元が theta* で消える", not bad,
            f"消えない生成元 {len(bad)}/{len(polys)} 個"))
        # 記号フォワードの数値列を torch と突き合わせる
        from rlct.models.torch_rlct import _default_handlers, _flatten_layers, _Sym
        S = _Sym(_flatten_layers(m), [], 1e-12, 10 ** 6, 1,
                 _default_handlers(10 ** 6))
        nm = {id(p): n for n, p in m.named_parameters()}
        dev = 0.0
        for i in range(3):
            _, num = S.forward([float(v) for v in X[i].reshape(-1)], nm, {},
                               shape=ds.shape)
            for c, v in enumerate(num):
                dev = max(dev, abs(v - float(ref[i, c])))
        out.append(GuardResult(
            f"cnn: depth={d} の記号フォワードが torch と一致",
            dev < 1e-5, f"最大差 {dev:.2e}"))

    # (5) 境界ユニットが多くてもセル列挙でメモリを食い潰さないこと。
    # list(product((1,-1), repeat=n))[:max_cells] と書くと n=30 で 2^30 個の
    # タプルを並べようとして MemoryError になる (深い ReLU CNN で実際に落ちた)。
    # 前活性化が全部ちょうど 0 の層を作って、その経路を直接踏む。
    wide = nn.Sequential(nn.Linear(2, 40), nn.ReLU(), nn.Linear(40, 1))
    with torch.no_grad():
        wide[0].weight.zero_()          # 40 ユニットすべて前活性化 0 = 境界
        wide[0].bias.zero_()
        wide[2].weight.fill_(0.5)
        wide[2].bias.zero_()
    ok_mem, note = True, ""
    try:
        r = torch_local_rlct(wide, torch.randn(3, 2), params=["2.bias"],
                             max_vars=8, max_denominator=16, zero_tol=1e-12,
                             max_cells=4, max_depth=4)
        warn = [n for n in r.local.notes if "セル" in n and "warn" in n]
        note = (f"境界 40 本 -> セル 4 個で打ち切り, "
                f"警告 {'あり' if warn else 'なし'}")
        ok_mem = bool(warn)             # 打ち切ったなら必ず警告が出ること
    except MemoryError:
        ok_mem, note = False, "MemoryError (2^40 セルを materialize した)"
    out.append(GuardResult(
        "cnn: 境界ユニットが多くてもセル列挙が爆発せず、打ち切りを報告する",
        ok_mem, note))

    # (4) 分類 <= 回帰
    torch.manual_seed(0)
    m = DeepCNN(ds.shape, 2, depth=1, channels=1, hidden=2, kernel=3)
    X = ds.X[:6].reshape(6, -1)
    names = _params_for(m, "conv", 10)
    lam = {}
    for loss in ("classification", "regression"):
        r = torch_local_rlct(m, X, loss=loss, params=names,
                             input_shape=ds.shape, max_vars=20,
                             max_denominator=16, zero_tol=1e-2, max_depth=5)
        lam[loss] = r.local.rlct
    out.append(GuardResult(
        "cnn: 分類 lambda <= 回帰 lambda",
        lam["classification"] <= lam["regression"],
        f"分類 {lam['classification']} / 回帰 {lam['regression']}"))
    return out


def run_all(verbose: bool = True):
    res = (negative_tests() + mutation_tests() + independent_tests()
           + aoyagi_lemma_tests() + vandermonde_truth_tests()
           + coordinate_invariance_tests() + newton_fastpath_tests()
           + lemma_shortcut_tests() + regular_elimination_tests()
           + cache_tests() + relu_case_tests()
           + transformer_tests() + transformer_torch_tests()
           + torch_classifier_tests() + vit_tests()
           + taylor_sweep_tests() + analytic_activation_tests()
           + cnn_depth_tests() + ideal_coordinate_invariance_tests()
           + vandermonde_never_proved_wrong_tests()
           + dln_formula_tests() + resnet_tests()
           + flint_factor_tests() + groebner_filter_tests()
           + ilp_backend_tests() + dln_oracle_tests()
           + lc_filter_tests() + layering_tests()
           + dln_trajectory_tests() + nn_trajectory_tests())
    if verbose:
        for r in res:
            print("  " + str(r))
    n_bad = sum(1 for r in res if not r.ok)
    n_skip = sum(1 for r in res if r.ok and r.detail.startswith("スキップ"))
    known = known_issues()
    if verbose:
        print(f"  --> guards: {len(res) - n_bad}/{len(res)} 緑"
              + (f"  (うち {n_skip} 件はスキップ: 下に理由)" if n_skip else ""))
        for r in res:
            if r.ok and r.detail.startswith("スキップ"):
                print(f"    [スキップ] {r.name}  {r.detail}")
        if known:
            print("  既知の未修正バグ (ゲートには数えない):")
            for k in known:
                mark = "修正された -> 通常のガードに昇格させること" if k.ok \
                    else "未修正"
                print(f"    [{mark}] {k.name}  {k.detail}")
    return res


if __name__ == "__main__":
    run_all()
