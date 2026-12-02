"""python run_examples.py  -- same examples as run_examples.sing"""
import time
import sympy as sp
from rlct_filter import rlct_filter, rrr_setup, rrr_top_strata, aoyagi_rrr

x, y, z, t = sp.symbols("x y z t")

print("################ A. sanity checks ################")
cases_A = [
    ("A1 cusp (x^2+y^3)^2   [true 5/12]", [x**2 + y**3], [x, y], [t**3, -t**2]),
    ("A2 A2 surface         [true 1/2, m=1]", [x**2 + y**3 + z**2], [x, y, z], [t**3, -t**2, 0]),
    ("A3 x^2+y^2+z^2        [true real 3/4]", [x**2 + y**2 + z**2], [x, y, z], None),
    ("A4 (xy, z)            [true 1, m=2]", [x*y, z], [x, y, z], [t, 0, 0]),
]
for name, F, X, arc in cases_A:
    print("\n### " + name)
    arc = [sp.sympify(a) for a in arc] if arc else None
    rlct_filter(F, X, arc, t)

print("\n################ B. reduced rank regression / 2-layer linear net ################")
cases_B = [(1,1,1,0), (2,1,1,0), (1,2,1,0), (1,1,3,0), (2,2,1,0), (3,3,1,0), (1,3,2,0),
           (2,2,2,0), (2,3,2,0), (3,3,2,0), (2,2,1,1), (2,2,2,1), (3,3,2,1), (3,2,2,1)]
rows = []
for (M, N, H, r) in cases_B:
    print(f"\n### (M,N,H,r) = ({M},{N},{H},{r})")
    t0 = time.time()
    F, X, arc, tt = rrr_setup(M, N, H, r)
    rep = rlct_filter(F, X, arc, tt, mcmc_radius=1.0 if r == 0 else 0.5)
    lam_aw, m_aw = aoyagi_rrr(M, N, H, r)
    ntop = rrr_top_strata(M, N, H, r)
    print(f"   Aoyagi-Watanabe: lambda = {lam_aw}, m = {m_aw} | c/2 = {rep.lam_c2}, "
          f"#top strata = {ntop} | {time.time()-t0:.1f}s")
    rows.append((M, N, H, r, rep.lam_c2, ntop, lam_aw, m_aw, rep.mcmc["raw"], rep.mcmc["lam"],
                 rep.newton_ub))

print("\n################ C. summary ################")
print(" (M,N,H,r)  | c/2   #top | AW lam  m | MCMC raw   fit  | Newton ub | c/2==AW")
for (M, N, H, r, c2, nt, la, ma, el, em, nub) in rows:
    print(f" ({M},{N},{H},{r})  | {str(c2):5s} {nt:3d}  | {str(la):6s} {ma} | {el:7.3f} {em:6.3f} "
          f"| {str(nub):9s} | {c2 == la}")
