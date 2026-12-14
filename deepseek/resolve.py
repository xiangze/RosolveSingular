"""
resolve.py — 2変数実多項式の特異点解消とRLCT候補計算
- Newton多面体による退化面検出
- 退化面に対する重み付きブローアップ
- 臨界点の証人方向への線形変換
- ヤコビイデアルのグレブナー基底による中心抽出（SymPy版 / Singular版はコメントアウト）

================================================================================
=== 既知の限界と拡張ポイント ===

1. グレブナー基底による中心抽出はヒューリスティック:
   - SymPyの`groebner`はグローバル順序(lex/grlex/grevlex)のみ対応。
     特異点論で必要な局所順序(ds, Ds)は使えない。
   - 抽出される「中心」は初期イデアル(lead(J))の形状から推測した
     重み付きブローアップの重み候補に過ぎず、Włodarczykのアルゴリズムが
     使うHilbert-Samuel関数的な不変量に基づく最適な中心選択ではない。
   - 正規化(normalization)ステップは実装していない。解決後に特異点が
     残る場合はSingularのnormal.libの併用が必要。

2. SymPyは浮動小数点係数で数値的に不安定:
   - 係数はsp.Rational / sp.sqrt などで厳密に与えること。
     浮動小数点を混ぜるとグレブナー基底計算やsolveが破綻する可能性がある。

3. 実数体と複素数体の区別:
   - 非退化性判定は(R*)^n上の臨界点で行うが、sp.solveは複素数解も返す。
     is_nonzero_realで実数性をフィルタしているが、代数的数の実数判定は
     is_real に依存するため、場合によっては不十分。
   - (x^2+y^2)^2 は (C*)^2 では退化だが (R*)^2 では非退化。
     実数体のRLCTを扱う場合は常に (R*)^n での臨界点のみを退化とみなすこと。

4. 非退化性チェックは十分条件に過ぎない:
   - principal partが非退化でも多項式全体が特異な場合がある。
     本コードでは global_sing（f=0 の臨界点）のチェックで部分的に対応。

5. RLCT公式は簡易版:
   - compute_rlct_candidates は各外側因子の (ord_f+1)/ord_jac を取るだけの近似。
     厳密には解決後の局所表示 f = ∏ y_i^{a_i}·unit, Jac = ∏ y_i^{b_i}·unit に対し
     min_{J≠∅} (1+|J|) / Σ_{j∈J} b_j/a_j を全特異点で評価する必要がある。
     また strict transform の零点（例: v^2 の v=0）が追加の制約を与えるため、
     outer の (ord_f, ord_jac) だけでは不十分な場合がある。

6. 2変数専用:
   - newton_polyhedron_2d, weighted_blowup_2d, blowup は2変数のみ対応。
     3次元以上への拡張には凸包計算の一般化(pycddlib / pynormaliz)と
     重みの正規化処理が必要。

7. sp.solveの限界:
   - 非線形な臨界点方程式は解けないことがある。その場合は
     sympy.polys.resultant で消去し、数値的に証人を近似するフォールバックが必要。

8. 大域特異点と原点特異点の混同:
   - 大域的な臨界点(global_sing)をそのまま線形変換の証人に使っているが、
     RLCTに効くのは原点近傍の特異点のみ。大域的な臨界点が原点から
     遠い場合、線形変換は不適切かもしれない。depth制限で暴走は防いでいる。

9. グレブナー経路のテスト:
   - 線形変換(優先度1)で解決できる例が多いため、優先度2のグレブナー経路は
     入力によっては発火しないことがある。テストには重み付きブローアップで
     解決する例（例: x^2*y^2）を併用すること。

10. 軸方向中心('axis_x','axis_y')はブローアップしない:
    - 2次元では座標軸はCartier因子なので、そのままブローアップしても
      特異点解消に寄与しない。blowup()ではidentityを返す。
================================================================================
"""
import sympy as sp
import numpy as np
from scipy.spatial import ConvexHull
from bm_invariant import (Budget, BudgetError, has_singular,extract_centers_bm_dispatch)
                          
import argparse

# ============ ユーティリティ ============
def is_nonzero_real(expr, tol=1e-9):
    try:
        if expr == 0 or expr.is_zero:
            return False
        if expr.is_real is True:
            return True
        if expr.is_real is False:
            return False
        val = complex(expr.evalf())
        return abs(val) > tol and abs(val.imag) < tol
    except Exception:
        return False


# ============ Newton多面体 ============
def newton_polyhedron_2d(f, x, y):
    poly = sp.Poly(f, x, y)
    support = [tuple(m) for m, c in poly.terms() if c != 0]
    if len(support) <= 1:
        return support, []
    if len(support) == 2:
        v1, v2 = support
        dx, dy = v2[0]-v1[0], v2[1]-v1[1]
        for w in [(-dy, dx), (dy, -dx)]:
            if w[0] >= 0 and w[1] >= 0 and (w[0] > 0 or w[1] > 0):
                return support, [(v1, v2)]
        return support, []

    pts = np.array(support, dtype=float)
    p0 = pts[0]
    direction = None
    for i in range(1, len(pts)):
        d = pts[i] - p0
        if np.linalg.norm(d) > 1e-9:
            direction = d / np.linalg.norm(d)
            break
    if direction is not None:
        all_collinear = True
        for p in pts:
            d = p - p0
            perp = d - np.dot(d, direction) * direction
            if np.linalg.norm(perp) > 1e-6:
                all_collinear = False
                break
        if all_collinear:
            proj = [np.dot(p, direction) for p in support]
            v1 = support[int(np.argmin(proj))]
            v2 = support[int(np.argmax(proj))]
            dx, dy = v2[0]-v1[0], v2[1]-v1[1]
            for w in [(-dy, dx), (dy, -dx)]:
                if w[0] >= 0 and w[1] >= 0 and (w[0] > 0 or w[1] > 0):
                    return support, [(v1, v2)]
            return support, []

    try:
        hull = ConvexHull(pts)
    except Exception:
        return support, []
    faces = []
    for i, simplex in enumerate(hull.simplices):
        normal = hull.equations[i][:-1]
        if all(n >= -1e-9 for n in normal) and any(n > 1e-9 for n in normal):
            v1 = tuple(int(round(c)) for c in pts[simplex[0]])
            v2 = tuple(int(round(c)) for c in pts[simplex[1]])
            faces.append((v1, v2))
    return support, faces


def on_segment(a, A, B):
    dx, dy = B[0]-A[0], B[1]-A[1]
    ax, ay = a[0]-A[0], a[1]-A[1]
    if dx*ay - dy*ax != 0:
        return False
    dot = ax*dx + ay*dy
    return 0 <= dot <= dx*dx + dy*dy


def principal_part(f, x, y, v1, v2):
    poly = sp.Poly(f, x, y)
    result = 0
    for m, c in poly.terms():
        if c != 0 and on_segment(m, v1, v2):
            result += c * x**m[0] * y**m[1]
    return sp.expand(result)


# ============ 非退化性判定 ============
def is_non_degenerate_on_face(f, x, y, v1, v2):
    fp = principal_part(f, x, y, v1, v2)
    if fp == 0:
        return True, None
    gx, gy = sp.diff(fp, x), sp.diff(fp, y)
    try:
        sols = sp.solve([gx, gy], [x, y], dict=True)
    except Exception:
        return True, None
    for sol in sols:
        xv = yv = None
        if x in sol and y in sol:
            xv, yv = sol[x], sol[y]
        elif x in sol and y not in sol:
            yv = sp.Integer(1)
            try:
                xv = sol[x].subs(y, 1)
            except Exception:
                continue
        elif y in sol and x not in sol:
            xv = sp.Integer(1)
            try:
                yv = sol[y].subs(x, 1)
            except Exception:
                continue
        if xv is not None and yv is not None:
            if is_nonzero_real(xv) and is_nonzero_real(yv):
                return False, (xv, yv)
    return True, None


def detect_degeneracy(f, x, y):
    _, faces = newton_polyhedron_2d(f, x, y)
    degen_faces = []
    face_witnesses = []
    for (v1, v2) in faces:
        ok, witness = is_non_degenerate_on_face(f, x, y, v1, v2)
        if not ok:
            degen_faces.append({'face': (v1, v2), 'witness': witness})
            if witness is not None:
                face_witnesses.append(witness)

    global_sing = []
    gx, gy = sp.diff(f, x), sp.diff(f, y)
    try:
        sols = sp.solve([gx, gy], [x, y], dict=True)
    except Exception:
        sols = []
    for sol in sols:
        if x in sol and y in sol:
            xv, yv = sol[x], sol[y]
            if is_nonzero_real(xv) and is_nonzero_real(yv):
                try:
                    fv = sp.simplify(f.subs({x: xv, y: yv}))
                    if is_nonzero_real(fv):
                        continue
                except Exception:
                    pass
                global_sing.append((xv, yv))
    for w in face_witnesses:
        if w not in global_sing:
            global_sing.append(w)
    return degen_faces, global_sing


# ============ 線形変換 ============
def generate_linear_transforms(witness):
    x0, y0 = witness
    mats = [sp.Matrix([[x0, -y0], [y0, x0]])]
    if x0 != 0:
        mats.append(sp.Matrix([[1, 0], [y0/x0, 1]]))
    if y0 != 0 and x0 != 0:
        mats.append(sp.Matrix([[1, y0/x0], [0, 1]]))
    return [M for M in mats if M.det() != 0]


def apply_linear_transform(f, x, y, M, u, v):
    x_expr = M[0, 0]*u + M[0, 1]*v
    y_expr = M[1, 0]*u + M[1, 1]*v
    f_new = sp.expand(f.subs({x: x_expr, y: y_expr}))
    return f_new, {x: x_expr, y: y_expr}


# ============ 重み付きブローアップ ============
def weighted_blowup_2d(f, x, y, w1, w2, u, v):
    charts = []
    subsA = {x: u**w1 * v, y: u**w2}
    fA = sp.expand(f.subs(subsA))
    JA = sp.Matrix([[sp.diff(u**w1 * v, u), sp.diff(u**w1 * v, v)],
                    [sp.diff(u**w2,     u), sp.diff(u**w2,     v)]]).det()
    charts.append({'name': 'A', 'subs': subsA, 'f': fA, 'jac': sp.simplify(JA)})

    subsB = {x: u**w1, y: u**w2 * v}
    fB = sp.expand(f.subs(subsB))
    JB = sp.Matrix([[sp.diff(u**w1,     u), sp.diff(u**w1,     v)],
                    [sp.diff(u**w2 * v, u), sp.diff(u**w2 * v, v)]]).det()
    charts.append({'name': 'B', 'subs': subsB, 'f': fB, 'jac': sp.simplify(JB)})
    return charts


def order_along(f, var):
    if f == 0:
        return None
    free = list(f.free_symbols)
    if not free:
        return 0
    poly = sp.Poly(f, *free)
    if var not in poly.gens:
        return 0
    idx = poly.gens.index(var)
    ord_ = None
    for m, c in poly.terms():
        if c != 0:
            e = m[idx]
            if ord_ is None or e < ord_:
                ord_ = e
    return ord_


# ============ グレブナー基底 ============
def groebner_basis_of_jacobian_ideal(f, x, y, order='grevlex'):
    """ヤコビイデアル (∂f/∂x, ∂f/∂y) のグレブナー基底を計算。失敗時 None。"""
    gx = sp.diff(f, x)
    gy = sp.diff(f, y)
    try:
        G = sp.groebner([gx, gy], x, y, order=order)
        return G
    except Exception as e:
        print(f"[warn] groebner failed: {e}")
        return None


def extract_centers_from_groebner(G, x, y):
    """
    グレブナー基底 G からブローアップ中心候補を抽出（ヒューリスティック）。

    戻り値: 各候補は dict
        {'generators': [多項式,...],
         'weights': (w1, w2),
         'type': 'origin_standard' | 'weighted_origin' | 'axis_x' | 'axis_y',
         'lm_set': set of LMタプル}

    2次元局所解析では中心は本質的に原点（点）であり、初期イデアルの
    形状から重み付きブローアップの重みを推測するのが実用的。
    """
    if G is None:
        return [{'generators': [x, y], 'weights': (1, 1),
                 'type': 'origin_default', 'lm_set': set()}]

    try:
        lms = [tuple(m) for m in G.LM]
    except Exception:
        lms = []
    lm_set = set(lms)

    centers = []

    # 候補1: 標準的な原点ブローアップ (weights=(1,1))
    centers.append({'generators': [x, y], 'weights': (1, 1),
                    'type': 'origin_standard', 'lm_set': lm_set})

    # 候補2: 初期イデアルの最小指数から重みを推測
    #   LM = {x^a, ...} と LM = {y^b, ...} から w = (b, a) など
    a_vals = [m[0] for m in lms if m[0] > 0]
    b_vals = [m[1] for m in lms if m[1] > 0]
    if a_vals and b_vals:
        min_a = min(a_vals)
        min_b = min(b_vals)
        for w in [(min_b, min_a), (min_a, min_b)]:
            if all(isinstance(t, (int, sp.Integer)) and int(t) >= 1 for t in w):
                wt = (int(w[0]), int(w[1]))
                if wt != (1, 1) and wt not in [c['weights'] for c in centers]:
                    centers.append({'generators': [x, y], 'weights': wt,
                                    'type': 'weighted_origin', 'lm_set': lm_set})

    # 候補3: 軸方向（2次元ではブローアップしても意味がないが記録だけ）
    if lms and all(m[0] > 0 for m in lms):
        centers.append({'generators': [x], 'weights': (1, 0),
                        'type': 'axis_x', 'lm_set': lm_set})
    if lms and all(m[1] > 0 for m in lms):
        centers.append({'generators': [y], 'weights': (0, 1),
                        'type': 'axis_y', 'lm_set': lm_set})

    return centers


# ============ Singular版（コメントアウト） ============
# def extract_centers_from_groebner_singular(f, x, y):
#     """
#     Singularを使ってブローアップ中心を抽出する版。
#
#     前提:
#       - Singular (https://www.singular.uni-kl.de/) がインストール済み、
#         または passagemath-singular (pip install passagemath-singular)。
#       - 係数は有理数(0)を基底体に使う。浮動小数点は数値不安定。
#
#     利点:
#       - 局所順序(ds, Ds)が使える → 特異点論の標準的な設定
#       - resolve.lib で完全なHironaka流の解消が可能
#       - normal.lib で正規化が可能
#       - minAssGTZ で最小素成分（中心候補）が得られる
#
#     注意:
#       - 下記は骨格。出力パースはSingularのバージョンに依存。
#       - passagemath-singular経由ならsingular.lib('resolve.lib')等で呼べる。
#     """
#     import subprocess, tempfile, os
#
#     script = f"""
# LIB "primdec.lib";
# LIB "normal.lib";
# ring r = 0,(x,y),ds;   // ds: local degree reverse lex (局所順序)
# poly f = {f};
# ideal J = jacob(f);     // ヤコビイデアル
# ideal LI = lead(J);     // 初期イデアル
# list minP = minAssGTZ(J); // 最小素成分
# "LEADING_IDEAL:"; LI;
# "MIN_PRIMES:"; minP;
# // resolve.lib による完全な解消（重いので通常は使わない）
# // LIB "resolve.lib";
# // list res = resolve(J, 1);
# // "RESOLUTION:"; res;
# """
#     with tempfile.NamedTemporaryFile(mode='w', suffix='.sing',
#                                       delete=False, encoding='utf-8') as fh:
#         fh.write(script)
#         fname = fh.name
#     try:
#         r = subprocess.run(['Singular', '-q', fname],
#                            capture_output=True, text=True, timeout=180)
#         out = r.stdout
#     except Exception as e:
#         print(f"[warn] Singular call failed: {e}")
#         return None
#     finally:
#         try:
#             os.unlink(fname)
#         except OSError:
#             pass
#
#     # 簡易パース: LEADING_IDEAL の各単項式から重みを推測
#     # （実際にはSingularの出力フォーマットに合わせたパーサが必要）
#     centers = [{'generators': [x, y], 'weights': (1, 1),
#                 'type': 'singular_default', 'raw_output': out}]
#     # 例: 出力に x^2, y^3 が現れていれば weights=(3,2) を追加、など
#     return centers


# ============ 中心に沿ったブローアップ ============
def blowup(f, x, y, center, u, v):
    """
    center: extract_centers_from_groebner の出力要素
    {'generators':..., 'weights':(w1,w2), 'type':...}
    """
    w1, w2 = center.get('weights', (1, 1))
    ctype = center.get('type', 'origin_standard')
    if ctype in ('origin_standard', 'origin_default', 'weighted_origin') \
       and w1 >= 1 and w2 >= 1:
        return weighted_blowup_2d(f, x, y, w1, w2, u, v)
    # 軸方向や退化した重み → identity（Cartier因子なので解消に寄与しない）
    return [{'name': 'identity', 'subs': {}, 'f': f, 'jac': sp.Integer(1)}]


# ============ メインの再帰解消 ============
def resolve_with_linear_and_groebner(f, x, y, u, v,
                                     depth=0, max_depth=5, history=None,
                                     strata_mode='default',
                                     strata_budget_calls=12,
                                     strata_budget_seconds=60.0):
    if history is None:
        history = []
    if depth > max_depth:
        return [{'f': f, 'jac': sp.Integer(1), 'depth': depth,
                 'history': history, 'degenerate': True,
                 'note': 'max depth reached'}]
    # 原点で非零なら解消済み
    try:
        f0 = sp.simplify(f.subs({x: 0, y: 0}))
        if f0 != 0 and not f0.is_zero:
            return [{'f': f, 'jac': sp.Integer(1), 'depth': depth,
                     'history': history, 'degenerate': False,
                     'note': f'f(0,0)={f0}≠0'}]
    except Exception:
        pass

    degen_faces, global_sing = detect_degeneracy(f, x, y)
    if not degen_faces and not global_sing:
        return [{'f': f, 'jac': sp.Integer(1), 'depth': depth,
                 'history': history, 'degenerate': False,
                 'note': 'Newton非退化かつ大域特異点なし'}]

    # ---- 優先度1: 線形変換 ----
    for witness in global_sing:
        for M in generate_linear_transforms(witness):
            try:
                f_new, subs = apply_linear_transform(f, x, y, M, u, v)
            except Exception:
                continue
            degen_new, sing_new = detect_degeneracy(f_new, u, v)
            if not degen_new and not sing_new:
                return [{'f': f_new, 'jac': sp.Integer(1), 'depth': depth,
                         'history': history + [{'linear_M': M, 'subs': subs}],
                         'degenerate': False,
                         'note': '線形変換で解消'}]
            if len(degen_new) < len(degen_faces):
                return resolve_with_linear_and_groebner(
                    f_new, u, v,
                    sp.Symbol(f'ul{depth}'), sp.Symbol(f'vl{depth}'),
                    depth+1, max_depth,
                    history + [{'linear_M': M, 'subs': subs}])

    # ---- 優先度2: モード切替付き中心抽出 ----
    budget = Budget(max_singular_calls=strata_budget_calls,
                    max_seconds=strata_budget_seconds)
    centers_info = extract_centers_bm_dispatch(
        f, x, y, mode=strata_mode, budget=budget,
        K=10, max_components=4)
    history = history + [{'bm_budget_log': budget.log[:],
                          'strata_mode': strata_mode}]

    # Singular版を使う場合は上をコメントアウトし、下を有効化:
    # centers_info = extract_centers_from_groebner_singular(f, x, y)
    groebner_results = []
    for C in centers_info:
        if C['type'] in ('axis_x', 'axis_y'):
            continue
        charts = blowup(f, x, y, C, u, v)
        if all(ch['name'] == 'identity' for ch in charts):
            continue
        for ch in charts:
            f_new, jac = ch['f'], ch['jac']
            ord_f = order_along(f_new, u)
            ord_j = order_along(jac, u)
            strict = (sp.simplify(f_new / u**ord_f)
                      if ord_f and ord_f > 0 else f_new)
            inv = C.get('inv', {})
            new_history = history + [{
                'center_type': C['type'], 'weights': C['weights'],
                'center_uncertain': C.get('uncertain', False),
                'inv_depth': inv.get('computed_depth', 0),
                'inv_normal_flat': inv.get('normal_flat'),
                'inv_reason': inv.get('reason', ''),
                'chart': ch['name'], 'ord_f': ord_f, 'ord_jac': ord_j}]
            sub = resolve_with_linear_and_groebner(
                strict, u, v,
                sp.Symbol(f'ug{depth}'), sp.Symbol(f'vg{depth}'),
                depth + 1, max_depth, new_history,
                strata_mode=strata_mode,                       # ← 伝播
                strata_budget_calls=strata_budget_calls,
                strata_budget_seconds=strata_budget_seconds)
            for s in sub:
                s.setdefault('outer', []).append({
                    'chart': ch['name'], 'ord_f': ord_f, 'ord_jac': ord_j,
                    'source': 'bm_invariant',
                    'center_uncertain': C.get('uncertain', False)})
                if C.get('uncertain'):
                    s['uncertain'] = True
                groebner_results.append(s)
    if groebner_results and any(not s.get('degenerate') for s in groebner_results):
        return groebner_results
    

    # ---- 優先度3: 退化面の法線による重み付きブローアップ ----
    if degen_faces:
        v1, v2 = degen_faces[0]['face']
        dx, dy = v2[0]-v1[0], v2[1]-v1[1]
        w1, w2 = abs(dy), abs(dx)
        if w1 == 0: w1 = 1
        if w2 == 0: w2 = 1
        results = []
        for ch in weighted_blowup_2d(f, x, y, w1, w2, u, v):
            f_new, jac = ch['f'], ch['jac']
            ord_f = order_along(f_new, u)
            ord_j = order_along(jac, u)
            strict = sp.simplify(f_new / u**ord_f) if ord_f and ord_f > 0 else f_new
            new_history = history + [{
                'face': (v1, v2), 'w': (w1, w2), 'chart': ch['name'],
                'ord_f': ord_f, 'ord_jac': ord_j}]
            sub = resolve_with_linear_and_groebner(
                strict, u, v,
                sp.Symbol(f'uw{depth}'), sp.Symbol(f'vw{depth}'),
                depth+1, max_depth, new_history,
                strata_mode=strata_mode, strata_budget_calls=strata_budget_calls, strata_budget_seconds=strata_budget_seconds)
            for s in sub:
                s.setdefault('outer', []).append({
                    'chart': ch['name'], 'ord_f': ord_f, 'ord_jac': ord_j,
                    'source': 'face_weight'})
                results.append(s)
        return results

    return [{'f': f, 'jac': sp.Integer(1), 'depth': depth,
             'history': history, 'degenerate': True,
             'note': 'どの戦略でも解消できず'}]


# ============ RLCT候補（簡易版） ============
def compute_rlct_candidates(results):
    """既知の限界5を参照。厳密なRLCTではなく候補値。"""
    cands = []
    for r in results:
        if r.get('degenerate'):
            continue
        steps = list(r.get('outer', []))
        if not steps:
            cands.append((1.0, r.get('note', '')))
            continue
        local = []
        for s in steps:
            of, oj = s['ord_f'], s['ord_jac']
            if of is not None and oj is not None and oj > 0:
                local.append((of + 1) / oj)
        if local:
            cands.append((max(local), 'outer_steps'))
    return cands


# ============ 出力 ============
def print_resolution(results, f=None):
    if f is not None:
        print(f"\n{'='*60}\nResolution of f = {f}\n{'='*60}")
    for i, r in enumerate(results):
        print(f"\n[{i}] depth={r['depth']} degenerate={r['degenerate']}")
        if r.get('note'):
            print(f"    note: {r['note']}")
        print(f"    f = {sp.factor(r['f'])}")
        for h in r['history']:
            print(f"    step: {h}")
        if 'outer' in r:
            print(f"    outer: {r['outer']}")


# ============ テスト ============
def test_old():
    x, y, u, v = sp.symbols('x y u v')
    tests = [
        ('x^2 + y^2 (非退化)',                          x**2 + y**2),
        ('(x+y)^2 (退化,線形で解決)',                    (x+y)**2),
        ('(x+y)^2 + y^4 (退化,線形で解決)',              (x+y)**2 + y**4),
        ('x^3 + y^3 (非退化)',                           x**3 + y**3),
        ('x^2*y^2 (退化,重み付きブローアップ)',          x**2 * y**2),
        ('(x^2+y^3)^2 (退化,グレブナー候補のテスト)',    (x**2 + y**3)**2),
        ('x^2 + y^2 + x^3*y (Newton非退化・大域特異点)', x**2 + y**2 + x**3*y),
    ]
    for name, f in tests:
        print(f"\n\n### Test: {name} ###")
        degen, sing = detect_degeneracy(f, x, y)
        print(f"  degen_faces = {degen}")
        print(f"  global_sing = {sing}")
        res = resolve_with_linear_and_groebner(f, x, y, u, v, max_depth=3)
        print_resolution(res)
        print(f"  RLCT候補: {compute_rlct_candidates(res)}")
# ============ テスト ============        
def main():
    parser = argparse.ArgumentParser(
        description='2変数多項式の特異点解消 + RLCT 候補計算')
    parser.add_argument('--strata',
                        choices=['default', 'use_fullcosupp', 'budget'],
                        default='default',
                        help='中心抽出の層化モード（default/use_fullcosupp/budget）')
    parser.add_argument('--budget-calls', type=int, default=12,
                        help='Singular 呼び出し回数の上限')
    parser.add_argument('--budget-seconds', type=float, default=60.0,
                        help='全体の秒数上限')
    parser.add_argument('--max-depth', type=int, default=5)
    args = parser.parse_args()

    x, y, u, v = sp.symbols('x y u v')
    tests = [
        ('x^2+y^2 (孤立)',              x**2 + y**2),
        ('(x+y)^2 (直線特異点)',        (x+y)**2),
        ('x^2*y^2 (2直線交差)',         x**2 * y**2),
        ('x^2*y^2 + x^3 (y軸特異点)',   x**2*y**2 + x**3),
        ('x^2+y^3 (孤立・非退化)',      x**2 + y**3),
    ]
    for name, f in tests:
        print(f"\n\n### {name} [strata={args.strata}] ###")
        res = resolve_with_linear_and_groebner(
            f, x, y, u, v, max_depth=args.max_depth,
            strata_mode=args.strata,
            strata_budget_calls=args.budget_calls,
            strata_budget_seconds=args.budget_seconds)
        print_resolution(res)
        print(f"  RLCT候補: {compute_rlct_candidates(res)}")

if __name__ == "__main__":
    main()