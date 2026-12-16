"""NN ベンチマークの全項目で λ の上界・下界・証明書が出ているかを棚卸しする。

    python exp/nn_bounds_audit.py                 # 既定のグリッド
    python exp/nn_bounds_audit.py --max-params 60 --timeout 120
    python exp/nn_bounds_audit.py --csv out.csv

`bench/nn_cases.run_case` は `rlct` と `mult` しか記録しておらず、**Est の
上界・下界も証明書も残していない**。したがって「どの項目で括弧が出ていないか」
は従来わからなかった。ここでは各項目について

  upper  …… 健全な上界が出たか           (λ は min なので作れた chart から常に出るはず)
  lower  …… **無条件の**下界が出たか     (全葉が解消済み & 下界を塞ぐ仮定なし)
  exact  …… 厳密値が出たか               (Est の exact_value が非 None)
  cert   …… 証明書 (PartialResult) が付いたか

を記録して、欠けている組合せを数える。
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sympy as sp                                              # noqa: E402
from bench import nn_cases as NC                                # noqa: E402
from rlct.models.nn_rlct import local_rlct_from_ideal            # noqa: E402


def _audit_worker(c, max_depth, max_charts, q, mem_mb):
    # **メモリにも予算を課す。** 時間と同じく際限が無い資源で、実測では
    # transformer の `zero_ffn` T2 が 8GB を使い切ってセッションごと
    # OOM kill された (2026-12-16)。子の中で MemoryError にしておけば
    # 親は生き残り、「メモリ超過」として記録できる。
    if mem_mb:
        try:
            import resource
            lim = int(mem_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:                                      # noqa: BLE001
            pass
    try:
        q.put(audit_one(c, max_depth=max_depth, max_charts=max_charts))
    except MemoryError:
        q.put({"status": "oom", "note": f"{mem_mb}MB を超過"})


def audit_one_timed(c, *, max_depth: int, max_charts: int, timeout: int,
                    mem_mb: int = 0):
    """**項目ごとに別プロセスで時間を切る。**

    `signal.alarm` は長い sympy / SDP を割り込めない (本件で何度も確認)。
    実際 `relu 3-3-1 redundant n=8 T1` は `newton_exact` -> `sos_minorant`
    の SDP で 20 分以上返らなかった。`bench/nn_cases.run_case` は
    `signal.alarm` を使っているので、同じ項目で止まる。
    """
    import multiprocessing as mp
    if timeout <= 0:
        return audit_one(c, max_depth=max_depth, max_charts=max_charts)
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    pr = ctx.Process(target=_audit_worker,
                     args=(c, max_depth, max_charts, q, mem_mb))
    t0 = time.time()
    pr.start()
    pr.join(timeout)
    if pr.is_alive():
        pr.terminate()
        pr.join(5)
        return {"name": c.name, "activation": c.activation,
                "arch": "-".join(map(str, c.widths)),
                "degeneracy": c.degeneracy, "n_params": len(c.variables),
                "n_gens": len(c.generators), "taylor": c.taylor_order,
                "status": "timeout", "note": f"{timeout}s で返らず",
                "time": round(time.time() - t0, 1)}
    try:
        r = q.get_nowait()
        if r.get("status") == "oom":
            r.setdefault("name", c.name)
            r.setdefault("n_params", len(c.variables))
            r["time"] = round(time.time() - t0, 1)
        return r
    except Exception:                                          # noqa: BLE001
        # SIGKILL (-9) はカーネルの OOM killer。子だけが死ぬ。
        ec = pr.exitcode
        st = "oom" if ec in (-9, 137) else "error"
        return {"name": c.name, "status": st,
                "note": ("メモリ不足で kill された" if st == "oom"
                         else f"子プロセスが結果を返さなかった (exit {ec})"),
                "n_params": len(c.variables),
                "time": round(time.time() - t0, 1)}


def audit_one(c, *, max_depth: int, max_charts: int):
    rec = {"name": c.name, "activation": c.activation,
           "arch": "-".join(map(str, c.widths)),
           "degeneracy": c.degeneracy, "n_params": len(c.variables),
           "n_gens": len(c.generators), "taylor": c.taylor_order}
    t0 = time.time()
    try:
        L = local_rlct_from_ideal(c.generators, c.variables,
                                  symmetry_vectors=c.symmetries,
                                  max_depth=max_depth, max_charts=max_charts)
    except MemoryError:
        # メモリ律速を時間律速と混ぜない。原因が別で、打つ手も別になる。
        rec.update(status="oom", note="MemoryError (RLIMIT_AS 到達)",
                   time=round(time.time() - t0, 1))
        return rec
    except Exception as e:                                     # noqa: BLE001
        rec.update(status="error", note=f"{type(e).__name__}: {e}"[:70],
                   time=round(time.time() - t0, 1))
        return rec
    dt = time.time() - t0
    est = getattr(L, "est", None)
    pr = getattr(L, "partial", None)
    up = lo = ex = None
    if est is not None:
        if est.high is not None and est.high.value is not None:
            up = sp.Rational(est.high.value)
        if est.low is not None and est.low.value is not None:
            lo = sp.Rational(est.low.value)
        ex = est.exact_value()
    rec.update(status="ok", time=round(dt, 1), rlct=str(L.rlct),
               route=L.core_route, n_core=len(L.core_vars),
               upper=str(up) if up is not None else "",
               lower=str(lo) if lo is not None else "",
               exact=str(ex) if ex is not None else "",
               cert=("yes" if pr is not None else "no"),
               uncond_lower=(str(pr.lower) if (pr is not None
                                               and pr.lower is not None)
                             else ""),
               n_charts=(pr.n_charts if pr is not None else ""),
               n_open=(pr.n_open if pr is not None else ""),
               assumptions=("|".join(
                   f"{a.name}={a.holds}" for a in pr.assumptions)
                   if pr is not None else ""))
    # **健全性の自己点検**: 下界が上界を超えていないか
    if up is not None and lo is not None and lo > up:
        rec["status"] = "**不健全**"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-params", type=int, default=40)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--max-charts", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 件だけ")
    ap.add_argument("--mem-mb", type=int, default=2500,
                    help="項目ごとのメモリ上限 MB (0 で無制限)")
    ap.add_argument("--timeout", type=int, default=120,
                    help="項目ごとの制限秒 (別プロセスで切る。0 で無制限)")
    ap.add_argument("--stride", type=int, default=1,
                    help="仕様を等間隔に間引く (全 1856 件は重い)")
    ap.add_argument("--transformer", action="store_true",
                    help="transformer_specs を使う")
    ap.add_argument("--lazy", action="store_true",
                    help="relu_specs から必要な分だけ構築する (--limit が効く)")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    # **構築も 1 件ずつ。** `grid()` も transformer も、全件を作ってから
    # 表示に入る作りだと構築中は何も見えない (実測: grid(max_params=40) が
    # 35 分、transformer_specs の構築が 25 分、いずれも 1 行も出ない)。
    # 仕様だけ先に並べ、1 件作っては 1 件監査する。
    if args.transformer:
        specs = list(NC.transformer_specs())
        mk = NC.transformer_case_from_spec
    elif args.lazy:
        specs = list(NC.relu_specs(max_params=args.max_params))
        mk = NC.case_from_spec
    else:
        specs = None
        mk = None
    if specs is not None:
        if args.stride > 1:
            specs = specs[::args.stride]
        if args.limit:
            specs = specs[:args.limit]
        cases = None
        n_items = len(specs)
    else:
        cases = NC.grid(max_params=args.max_params)
        if args.limit:
            cases = cases[:args.limit]
        specs = None
        n_items = len(cases)

    print(f"= {'transformer' if args.transformer else 'NN'} ベンチ "
          f"{n_items} 件 =", flush=True)
    print(f"{'名前':46s} {'par':>4s} {'上界':>8s} {'下界':>8s} {'厳密':>8s} "
          f"{'証明書':>5s} {'葉/未':>8s} {'経路':<16s} {'秒':>6s}", flush=True)

    def iter_cases():
        if cases is not None:
            for c in cases:
                yield c
            return
        for sp_ in specs:
            t0 = time.time()
            try:
                c = mk(sp_)
            except Exception as e:                             # noqa: BLE001
                print(f"{str(sp_)[:34]:34s} 構築で例外 "
                      f"{type(e).__name__}: {str(e)[:40]} "
                      f"[{time.time()-t0:.1f}s]", flush=True)
                continue
            if c is None:
                print(f"{str(sp_)[:34]:34s} 構築が None "
                      f"[{time.time()-t0:.1f}s]", flush=True)
                continue
            yield c

    recs = []
    for c in iter_cases():
        r = audit_one_timed(c, max_depth=args.max_depth,
                            max_charts=args.max_charts,
                            timeout=args.timeout, mem_mb=args.mem_mb)
        recs.append(r)
        if r["status"] == "ok" or r["status"].startswith("**"):
            print(f"{r['name'][:46]:46s} {r['n_params']:>4d} "
                  f"{r['upper'] or '-':>8s} {r['lower'] or '-':>8s} "
                  f"{r['exact'] or '-':>8s} {r['cert']:>5s} "
                  f"{str(r['n_charts'])+'/'+str(r['n_open']):>8s} "
                  f"{r['route'][:16]:<16s} {r['time']:>6.1f}"
                  + ("  **不健全**" if r["status"].startswith("**") else ""),
                  flush=True)
        else:
            print(f"{r['name'][:46]:46s} {r['n_params']:>4d} "
                  f"{'':>8s} {'':>8s} {'':>8s} {'':>5s} {'':>8s} "
                  f"{r['status']:<16s} {r.get('time', 0):>6.1f}  "
                  f"{r.get('note','')[:50]}", flush=True)

    ok = [r for r in recs if r["status"] == "ok"]
    print("\n" + "=" * 70)
    print(f"  全 {len(recs)} 件 / 完了 {len(ok)} 件")
    print(f"  上界あり        : {sum(1 for r in ok if r['upper'])}")
    print(f"  下界あり (Est)  : {sum(1 for r in ok if r['lower'])}")
    print(f"  **無条件の下界** : {sum(1 for r in ok if r['uncond_lower'])}")
    print(f"  厳密値あり      : {sum(1 for r in ok if r['exact'])}")
    print(f"  証明書あり      : {sum(1 for r in ok if r['cert'] == 'yes')}")
    bad = [r for r in recs if r["status"].startswith("**")]
    print(f"  **不健全**       : {len(bad)}")
    n_to = sum(1 for r in recs if r["status"] == "timeout")
    n_oom = sum(1 for r in recs if r["status"] == "oom")
    if n_to or n_oom:
        print(f"  時間律速 {n_to} 件 / **メモリ律速 {n_oom} 件** "
              "(原因が別なので分けて数える)")
    miss_up = [r for r in ok if not r["upper"]]
    miss_cert = [r for r in ok if r["cert"] != "yes"]
    no_exact = [r for r in ok if not r["exact"]]
    if miss_up:
        print(f"\n  上界が出ていない {len(miss_up)} 件: "
              f"{[r['name'] for r in miss_up][:6]}")
    if miss_cert:
        print(f"  証明書が無い {len(miss_cert)} 件: "
              f"{[r['name'] for r in miss_cert][:6]}")
    if no_exact:
        print(f"  厳密値が出ていない {len(no_exact)} 件:")
        from collections import Counter
        for rt, k in Counter(r["route"] for r in no_exact).most_common():
            print(f"    経路 {rt:20s} {k} 件")
    err = [r for r in recs if r["status"] in ("error", "timeout", "oom")]
    if err:
        from collections import Counter
        print(f"  打ち切り/例外 {len(err)} 件:")
        for nt, k in Counter(r.get("note", r["status"])[:40]
                             for r in err).most_common(6):
            print(f"    {nt:42s} {k} 件")

    if args.csv:
        keys = sorted({k for r in recs for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(recs)
        print(f"\n  CSV: {os.path.abspath(args.csv)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
