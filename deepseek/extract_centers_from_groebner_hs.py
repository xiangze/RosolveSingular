import subprocess, tempfile, os, re
import sympy as sp

def extract_centers_bm_stratified(f, x, y, K=10):
    """
    Bierstone-Milman の層化を近似し、最大層から中心候補を抽出。
    戻り値: list of dict
        {'weights': (w1,w2), 'type': 'bm_max_stratum',
         'hs': [...], 'cosupp_dims': {...}, 'center_eqs': [...]}
    """
    f_str = str(f).replace('**', '^')
    script = f"""
LIB "primdec.lib";
ring r = 0,(x,y),ds;
poly f = {f_str};
ideal J = jacob(f);

// --- Hilbert-Samuel 関数 H(k) = dim O/(J + m^k) ---
int K = {K};
intvec hs;
for (int k = 1; k <= K; k++) {{
    ideal mk = std(maxideal(k));
    ideal Jk = std(J + mk);
    int d = (dim(Jk) == 0) ? degree(Jk) : -1;  // 0次元でなければ -1
    hs = hs, d;
}}
"HS:"; hs;

// --- cosupp(J, d): 初期イデアルの次数 d 未満の単項式が生成するイデアル ---
ideal LI = lead(std(J));
for (int d = 1; d <= K; d++) {{
    ideal LId = 0;
    int i;
    for (i = 1; i <= size(LI); i++) {{
        if (deg(LI[i]) < d) {{ LId = LId + LI[i]; }}
    }}
    if (LId != 0) {{
        ideal C = std(LId);
        int cd = dim(C);
        "COSUPP_D" + string(d) + "_DIM:"; cd;
        "COSUPP_D" + string(d) + "_GEN:"; C;
    }}
}}
exit;
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.sing',
                                     delete=False, encoding='utf-8') as fh:
        fh.write(script); fname = fh.name
    try:
        r = subprocess.run(['Singular', '-q', fname],
                           capture_output=True, text=True, timeout=120)
        out = r.stdout
    except Exception as e:
        print(f"[warn] Singular failed: {e}"); return []
    finally:
        try: os.unlink(fname)
        except OSError: pass

    return _parse_bm_output(out, x, y)


def _parse_bm_output(out, x, y):
    # Hilbert-Samuel 値
    hs = []
    m = re.search(r'HS:\s*([0-9,\-\s]+)', out)
    if m:
        hs = [int(v) for v in re.findall(r'-?\d+', m.group(1)) if int(v) >= 0]

    # cosupp の次元と生成元
    cosupp_info = {}
    for d in range(1, 20):
        dim_m = re.search(rf'COSUPP_D{d}_DIM:\s*(\d+)', out)
        gen_m = re.search(rf'COSUPP_D{d}_GEN:\s*(.*?)(?:\n\s*COSUPP|\Z)',
                          out, re.DOTALL)
        if dim_m:
            cosupp_info[d] = {
                'dim': int(dim_m.group(1)),
                'gens': gen_m.group(1).strip() if gen_m else ''
            }

    # 最大の Hilbert-Samuel 値を与える k を探す
    max_hs = max(hs) if hs else 0
    max_k = hs.index(max_hs) + 1 if hs else 1

    centers = []
    # 最大 HS を与える cosupp（存在すれば）を中心候補に
    if max_k in cosupp_info and cosupp_info[max_k]['dim'] <= 1:
        gens = cosupp_info[max_k]['gens']
        # 生成元から重みを推測（x^a, y^b の最小指数）
        a_vals = [int(t) if t else 1 for t in re.findall(r'x(\d*)', gens)]
        b_vals = [int(t) if t else 1 for t in re.findall(r'y(\d*)', gens)]
        if a_vals and b_vals:
            min_a, min_b = min(a_vals), min(b_vals)
            if min_a >= 1 and min_b >= 1:
                centers.append({
                    'weights': (min_b, min_a), 'type': 'bm_max_stratum',
                    'hs': hs, 'cosupp_dims': {d: v['dim'] for d, v in cosupp_info.items()},
                    'center_eqs': gens, 'max_hs': max_hs, 'max_k': max_k
                })
    # フォールバック: 標準 (1,1)
    if not centers:
        centers.append({'weights': (1, 1), 'type': 'bm_fallback',
                        'hs': hs, 'cosupp_dims': {}, 'center_eqs': ''})
    return centers