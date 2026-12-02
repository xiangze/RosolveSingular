r"""
traj_nn.py — ReLU / tanh の CNN・FNN の学習軌跡上で
             厳密 λ・λ̂・h_min・λ̂ の有効区間を実測して JSON に落とす

`traj.py` (深層線形網) の一般化。DLN では厳密 λ が Aoyagi の閉形式から
積の階数だけで決まったが、ReLU / tanh には閉形式が無いので
`torch_rlct.torch_local_rlct` (解消 + 証明書) を呼ぶ。

------------------------------------------------------------------
何を測っているのか
------------------------------------------------------------------
θ_t は学習途中の点で、元の損失 L_n の極小点とは限らない (鞍点・非臨界点)。
それでも次の 2 つは定義できる。

  厳密 λ : **θ_t 自身を真とした自己教師問題**の局所 RLCT。
           生成元が g_i(w) = f_i(w) − f_i(θ_t) なので構成上 θ_t で消え、
           θ_t は新しい問題の大域最小点になる。臨界性は一切使わない。
           → `torch_local_rlct` がこれを計算する (fiber ideal は常に
             「θ* のモデルが真」として作られる)。

  λ̂     : **元の** L_n を使う局所化推定量。
             λ̂ = nβ ( E_{w|θ_t,β,γ}[L_n] − L_n(θ_t) )
           二次近似 L_n − L_n* = (1/2) Σ f_i y_i² のもとで厳密に

             E[nβ(L_n − L_n*)] = (1/2) Σ_i  nβ f_i / (nβ f_i + γ)

           (この閉形式は厳密 Gauss 事後からの直接標本抽出と小数 4 桁まで
            一致することを確認済み。`DOCUMENTATION.ja.md` §4.6.8)

           **f_i < 0 があると分母が符号を変える。**局所化付き事後
             exp(−nβ L_n(w) − γ‖w−θ_t‖²/2)
           が正規化できるのは

             **h_min > −γ/(nβ)**

           のときだけで、これが λ̂ の有効条件。鞍点ではこれが破れる。

------------------------------------------------------------------
部分空間をそろえること
------------------------------------------------------------------
λ も λ̂ も h_min も、**同じ `--params` の部分空間**で計算する。
揃えないと 3 つが別の量になって図が意味を持たない。
制限した部分空間の λ は全体の λ の**下界**である (毎回書くこと)。

------------------------------------------------------------------
使い方
------------------------------------------------------------------
    # 1 本
    python traj_nn.py --arch cnn --act relu --depth 2 --out cnn_relu.json

    # 4 通り (CNN/FNN × ReLU/tanh) をまとめて
    python traj_nn.py --batch --out-dir traj_out

    # 厳密 λ も 10 点だけ入れる (遅い。既定は 0 = 入れない)
    python traj_nn.py --arch fnn --act tanh --exact 10 --exact-timeout 180

作図は `fig_valid_nn.py`。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["run_trajectory", "lam_hat", "build", "DeepFNN"]


# ----------------------------------------------------------------------
# リポジトリを import path に載せる (このファイルの場所を基準にする。
# 絶対パスを焼き込むと別の環境で動かない)
# ----------------------------------------------------------------------
def _ensure_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, os.path.dirname(here)):
        if os.path.exists(os.path.join(cand, "train_rlct.py")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            return cand
    if here not in sys.path:
        sys.path.insert(0, here)
    return here


REPO = _ensure_path()


# ----------------------------------------------------------------------
# pulp 4.x 互換
# ----------------------------------------------------------------------
def disable_broken_pulp(verbose: bool = True) -> bool:
    """pulp の古い構築 API が壊れていれば LP を scipy(HiGHS) に寄せる。

    pulp 4.2 では `LpVariable(name, lowBound=0)` が
    `TypeError: unexpected keyword argument 'lowBound'` になる
    (`LpVariable.__init__` が rust コアの変数を取るようになった)。
    `resolve_singularity._HAS_PULP` を False にすると `_pick_backend` が
    'auto' を scipy に解決するので、ソースを触らずに回避できる。

    Returns True なら無効化した。
    """
    try:
        import pulp
    except Exception:                                   # noqa: BLE001
        return False
    try:
        pulp.LpVariable("probe", lowBound=0)
        return False                                    # 旧 API が生きている
    except TypeError:
        pass
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import resolve_singularity as rs
        if getattr(rs, "_HAS_PULP", False):
            rs._HAS_PULP = False
            if verbose:
                print("[compat] pulp の構築 API が非互換なので LP を "
                      "scipy(HiGHS) に切り替えました", file=sys.stderr)
            return True
    except Exception:                                   # noqa: BLE001
        pass
    return False


# ----------------------------------------------------------------------
# モデル
# ----------------------------------------------------------------------
def DeepFNN(shape, n_out: int, *, depth: int = 2, width: int = 8,
            act: str = "relu"):
    r"""層数を指定できる全結合網。`train_rlct.DeepCNN` の FNN 版。

        Flatten -> [Linear(width) -> act] x depth -> Linear(n_out)

    `train_rlct.MLPClassifier` は ReLU 固定なので、活性化を選べるものを
    ここに置く。構造は `nn.Sequential` なので `torch_local_rlct` の
    記号フォワードがそのまま通る。
    """
    import torch.nn as nn

    from train_rlct import _act_module

    C, Hh, Ww = shape
    dims = [C * Hh * Ww] + [width] * depth
    mods: List = [nn.Flatten()]
    for a, b in zip(dims, dims[1:]):
        mods += [nn.Linear(a, b), _act_module(act)]
    mods.append(nn.Linear(dims[-1], n_out))
    return nn.Sequential(*mods)


def params_last_layers(model, k: int) -> List[str]:
    r"""パラメータを持つ**最後の k 個のモジュール**の全パラメータを返す。

    なぜ層を跨ぐ必要があるか: 最終層だけを動かすと、回帰の L_n はその
    部分空間で**凸**になる (出力が最終層の重みに線形)。Hesse 行列が常に
    半正定値なので h_min >= 0、鞍点が存在せず λ̂ はいつでも有効になって
    しまう。鞍点を見るには**連続する 2 層以上**を動かす必要がある。
    """
    by_mod: Dict[str, List[str]] = {}
    for n, _p in model.named_parameters():
        by_mod.setdefault(n.rsplit(".", 1)[0], []).append(n)
    mods = list(by_mod)                       # dict は挿入順 = 層の順
    return [n for m in mods[-k:] for n in by_mod[m]]


def build(spec: Dict):
    """(model, ds, moved_names) を返す。"""
    import torch

    from cnn_sweep import _params_for
    from train_rlct import (DeepCNN, synthetic_classification,
                            synthetic_regression)

    shape = (spec["channels_in"], spec["size"], spec["size"])
    if spec["loss"] == "regression":
        ds = synthetic_regression(n=spec["n"], shape=shape,
                                  n_out=spec["n_out"], seed=spec["seed"])
        n_out = spec["n_out"]
    else:
        ds = synthetic_classification(n=spec["n"], shape=shape,
                                      n_classes=spec["n_classes"],
                                      seed=spec["seed"])
        n_out = spec["n_classes"]

    torch.manual_seed(spec["seed"])
    if spec["arch"] == "cnn":
        model = DeepCNN(ds.shape, n_out, depth=spec["depth"],
                        channels=spec["channels"], hidden=spec["hidden"],
                        kernel=spec["kernel"], act=spec["act"])
    elif spec["arch"] == "fnn":
        model = DeepFNN(ds.shape, n_out, depth=spec["depth"],
                        width=spec["width"], act=spec["act"])
    else:
        raise ValueError(f"未知の arch {spec['arch']}")

    if spec["params"].startswith("last"):
        k = int(spec["params"][4:] or 2)
        names = params_last_layers(model, k)
    else:
        names = _params_for(model, spec["params"], spec["max_vars"])
        if names is None:
            names = [n for n, _ in model.named_parameters()]

    # **動かす側だけ**小さく初期化する。凍結する特徴抽出器は通常の初期値の
    # まま残したいので、全体を縮めるのではなく部分空間だけ原点に寄せる。
    # こうすると動かす部分空間の原点が鞍点になり、saddle-to-saddle が出る。
    if spec["init_scale"] != 1.0:
        d = dict(model.named_parameters())
        with torch.no_grad():
            for n in names:
                d[n].mul_(spec["init_scale"])

    nv = sum(dict(model.named_parameters())[n].numel() for n in names)
    if nv > spec["max_vars"]:
        raise ValueError(
            f"動かす変数が {nv} 個で --max-vars {spec['max_vars']} を超えます。"
            f"幅/チャンネル数を減らすか --max-vars を上げてください "
            f"({names})")
    return model, ds, names


# ----------------------------------------------------------------------
# 損失 (llc_estimate.nll と同じ規約)
# ----------------------------------------------------------------------
def nll_from_out(out, y, loss: str):
    r"""`llc_estimate.nll` を出力テンソルに対して書いたもの。

    回帰   : (1/n) Σ (1/2)‖y − f‖²   (出力次元は**和**、係数 1/2)
    分類   : ソフト教師なら −Σ_c y_c log p_c の平均、整数ラベルなら交差エントロピー

    起動時に `check_nll_matches` で本家と一致することを確かめている。
    """
    import torch
    import torch.nn.functional as F

    if loss == "regression":
        return 0.5 * ((out - y) ** 2).sum(dim=1).mean()
    logp = F.log_softmax(out, dim=1)
    if y.dtype in (torch.int64, torch.int32, torch.long):
        return F.nll_loss(logp, y)
    return -(y * logp).sum(dim=1).mean()


def check_nll_matches(model, X, y, loss: str, tol: float = 1e-10) -> None:
    """自前の損失が `llc_estimate.nll` と一致することを確かめる。"""
    import torch

    from llc_estimate import nll as ref_nll

    with torch.no_grad():
        a = float(ref_nll(model, X, y, loss=loss))
        b = float(nll_from_out(model(X), y, loss))
    if abs(a - b) > tol * max(1.0, abs(a)):
        raise AssertionError(
            f"損失が llc_estimate.nll と一致しません: {a} 対 {b}")


# ----------------------------------------------------------------------
# Hesse 行列 (動かす部分空間に制限)
# ----------------------------------------------------------------------
def _loss_closure(model, names, X, y, loss: str):
    """平坦なベクトル -> L_n。`torch.func.functional_call` で部分空間を張る。"""
    import torch

    base = {k: v.detach() for k, v in model.named_parameters()}
    bufs = {k: v.detach() for k, v in model.named_buffers()}
    meta = [(n, base[n].shape, base[n].numel()) for n in names]

    def f(vec):
        d = dict(base)
        i = 0
        for n, sh, k in meta:
            d[n] = vec[i:i + k].view(sh)
            i += k
        out = torch.func.functional_call(model, (d, bufs), (X,))
        return nll_from_out(out, y, loss)

    vec0 = torch.cat([base[n].reshape(-1) for n in names]).clone()
    return f, vec0


def hessian_eigs(model, names, X, y, loss: str):
    """動かす部分空間に制限した L_n の Hesse 行列の固有値 (昇順)。

    ReLU / MaxPool は二階微分が 0 なので、autograd が返すのは
    **前活性化の符号が変わらない範囲での** Hesse 行列。前活性化が厳密に 0 の
    データ点があるとそこは微分不可能で、値は片側のものになる。
    ほとんど至る所で正しく、セル境界ちょうどでだけ注意が要る。
    """
    import torch

    f, vec0 = _loss_closure(model, names, X, y, loss)
    Hm = torch.autograd.functional.hessian(f, vec0, vectorize=True)
    Hm = 0.5 * (Hm + Hm.T)
    return np.linalg.eigvalsh(Hm.detach().double().numpy())


def lam_hat(fs, gamma: float, nbeta: float):
    r"""E[nβ(L_n − L_n*)] = (1/2) Σ_i nβ f_i / (nβ f_i + γ)。

    Returns (λ̂, 最小分母)。**最小分母 <= 0 なら事後が正規化できない**ので
    λ̂ の値には意味が無い (式自体はそれらしい数を返すので要注意)。
    """
    a = nbeta * np.asarray(fs, dtype=float)
    den = a + gamma
    return float(0.5 * np.sum(a / den)), float(den.min())


# ----------------------------------------------------------------------
# 活性化の診断 (死んだ ReLU / 飽和した tanh)
# ----------------------------------------------------------------------
def act_diagnostics(model, X, act: str) -> Dict:
    """隠れユニットのうち「全データで死んでいる / 飽和している」本数。"""
    import torch
    import torch.nn as nn

    pres: List = []
    hooks = []
    target = nn.ReLU if act == "relu" else nn.Tanh

    def mk(_m):
        def hook(_mod, inp, _out):
            pres.append(inp[0].detach())
        return hook

    for m in model.modules():
        if isinstance(m, target):
            hooks.append(m.register_forward_hook(mk(m)))
    with torch.no_grad():
        model(X)
    for h in hooks:
        h.remove()

    dead = total = 0
    for z in pres:
        z = z.reshape(z.shape[0], -1)
        total += z.shape[1]
        if act == "relu":
            dead += int((z.max(dim=0).values <= 0).sum())
        else:
            dead += int((z.abs().min(dim=0).values > 2.5).sum())
    return {"dead": dead, "units": total}


# ----------------------------------------------------------------------
# 厳密 λ (別プロセス + タイムアウト)
# ----------------------------------------------------------------------
def _exact_worker(spec, state, Xnp, shape, names, q):
    sys.path.insert(0, spec["_repo"])
    t0 = time.time()
    try:
        import torch

        disable_broken_pulp(verbose=False)
        from torch_rlct import torch_local_rlct

        model, _ds, _n = build(spec)
        model.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
        X = torch.tensor(Xnp)
        rep = torch_local_rlct(
            model, X.reshape(X.shape[0], -1), loss=spec["loss"],
            params=names, input_shape=tuple(shape),
            max_vars=spec["max_vars_hard"],
            taylor_order=spec["taylor_order"],
            zero_tol=spec["zero_tol"],
            max_depth=spec["max_depth"])
        L = rep.local
        q.put(dict(status="ok", lam=float(L.rlct), lam_str=str(L.rlct),
                   m=int(L.multiplicity),
                   n_vars=int(L.n_vars_initial),
                   free=len(L.free_vars), gauge=len(L.gauge_fixed),
                   regular=len(L.regular_vars), core=len(L.core_vars),
                   certified=getattr(L, "status", ""),
                   t=round(time.time() - t0, 2)))
    except Exception as e:                                # noqa: BLE001
        q.put(dict(status="error", note=f"{type(e).__name__}: {str(e)[:160]}",
                   t=round(time.time() - t0, 2)))


def exact_lambda(spec, model, Xnp, shape, names, timeout: int) -> Dict:
    """`torch_local_rlct` を別プロセスで呼ぶ。固まっても軌跡は止めない。"""
    import multiprocessing as mp

    state = {k: v.detach().cpu().numpy()
             for k, v in model.state_dict().items()}
    q = mp.Queue()
    p = mp.Process(target=_exact_worker,
                   args=(dict(spec, _repo=REPO), state, Xnp, shape, names, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"status": "timeout", "t": timeout}
    try:
        return q.get_nowait()
    except Exception:                                     # noqa: BLE001
        return {"status": "nores"}


# ----------------------------------------------------------------------
# 軌跡
# ----------------------------------------------------------------------
def run_trajectory(spec: Dict, verbose: bool = True) -> Dict:
    import torch

    model, ds, names = build(spec)
    X, y = ds.X, ds.y
    n = X.shape[0]
    nbeta = n / math.log(n)
    dim = sum(dict(model.named_parameters())[k].numel() for k in names)
    d_all = sum(p.numel() for p in model.parameters())

    check_nll_matches(model, X, y, spec["loss"])

    # 厳密 λ に渡すデータ点は少なくする (生成元の本数 = n_data x 出力次元)
    from train_rlct import _stratified
    idx = _stratified(ds, min(spec["n_data"], n))
    Xe = X[idx]

    if verbose:
        print(f"[{spec['label']}] 動かす {dim} 変数 / 全 {d_all}  "
              f"n={n}  nβ*={nbeta:.1f}  λ≤d/2={dim / 2:g}")
        print(f"  params={spec['params']}: " + ", ".join(names))

    checks = sorted(set(np.unique(np.round(np.geomspace(
        1, spec["steps"], spec["checkpoints"]))).astype(int)))
    cset = set(checks)
    exact_at = set()
    if spec["exact"] > 0:
        pick = np.unique(np.round(np.geomspace(
            1, len(checks), min(spec["exact"], len(checks))))).astype(int)
        exact_at = {checks[i - 1] for i in pick}

    opt = torch.optim.SGD(model.parameters(), lr=spec["lr"],
                          momentum=spec["momentum"])
    recs: List[Dict] = []
    t_start = time.time()
    for t in range(1, spec["steps"] + 1):
        opt.zero_grad()
        nll_from_out(model(X), y, spec["loss"]).backward()
        opt.step()
        if t not in cset:
            continue

        with torch.no_grad():
            L = float(nll_from_out(model(X), y, spec["loss"]))
        fs = hessian_eigs(model, names, X, y, spec["loss"])
        diag = act_diagnostics(model, X, spec["act"])
        rec = {
            "step": int(t), "loss": L,
            "h_min": float(fs[0]), "h_max": float(fs[-1]),
            "rank_H": int(np.sum(fs > spec["eig_tol"])),
            "eig": [float(v) for v in fs],
            "dead": diag["dead"], "units": diag["units"],
        }
        for g in spec["gammas"]:
            lh, den = lam_hat(fs, g, nbeta)
            rec[f"lam_hat_{g:g}"] = lh
            rec[f"den_min_{g:g}"] = den
            rec[f"valid_{g:g}"] = bool(den > 0)
        if t in exact_at:
            rec["exact"] = exact_lambda(spec, model, Xe.numpy(), ds.shape,
                                        names, spec["exact_timeout"])
            if verbose:
                e = rec["exact"]
                print(f"  step {t:>6}: 厳密 λ = "
                      f"{e.get('lam_str', e.get('status'))}  "
                      f"(core={e.get('core')}, {e.get('t')}s)")
        recs.append(rec)
        if verbose and len(recs) % 20 == 0:
            print(f"  step {t:>6}  L_n={L:.4e}  h_min={fs[0]:+.4f}  "
                  f"rank(H)={rec['rank_H']}/{dim}  dead={diag['dead']}")

    return {
        "spec": spec, "label": spec["label"], "exact_kind": "certify",
        "nbeta": nbeta, "dim": dim, "d_all": d_all, "n_data": int(n),
        "n_data_exact": len(idx),
        "gammas": list(spec["gammas"]), "moved": names,
        "wall": round(time.time() - t_start, 1),
        "traj": recs,
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def default_spec(**kw) -> Dict:
    s = dict(
        arch="cnn", act="relu", depth=2, loss="regression",
        channels_in=1, size=8, n=256, n_out=1, n_classes=3,
        channels=2, hidden=3, kernel=3, width=4,
        params="last2", max_vars=48, max_vars_hard=48,
        steps=20000, lr=0.02, momentum=0.9, init_scale=0.05,
        checkpoints=90, seed=0, eig_tol=1e-8,
        gammas=[1.0, 10.0, 100.0],
        exact=0, exact_timeout=180,
        taylor_order=2, zero_tol=1e-8, max_depth=12, n_data=8,
    )
    s.update(kw)
    o = f" n={s['taylor_order']}" if s["act"] != "relu" else ""
    s["label"] = (f"{s['arch'].upper()} {s['act']}{o} depth={s['depth']} "
                  f"({s['loss'][:3]})")
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--arch", default="cnn", choices=["cnn", "fnn"])
    ap.add_argument("--act", default="relu", choices=["relu", "tanh"])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--loss", default="regression",
                    choices=["regression", "classification"])
    ap.add_argument("--params", default="last2",
                    choices=["all", "head", "conv", "last2", "last3"],
                    help="last2 = 最後の 2 層 (既定)。head だと凸になり"
                         "鞍点が出ない")
    ap.add_argument("--max-vars", type=int, default=48,
                    help="動かす変数の上限 (Hesse 行列の大きさ)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--init-scale", type=float, default=0.05,
                    help="**動かす側だけ**の初期重みの倍率。"
                         "小さいほど鞍点に長く留まる")
    ap.add_argument("--checkpoints", type=int, default=90)
    ap.add_argument("--gammas", default="1,10,100")
    ap.add_argument("--exact", type=int, default=0,
                    help="厳密 λ を計算する点数 (0 なら計算しない)")
    ap.add_argument("--exact-timeout", type=int, default=180)
    ap.add_argument("--taylor-order", type=int, default=2,
                    help="tanh の展開次数 (**次数ごとに別のモデル**)")
    ap.add_argument("--n-data", type=int, default=8,
                    help="厳密 λ に渡すデータ点数 (生成元の本数を決める)")
    ap.add_argument("--width", type=int, default=4,
                    help="FNN の隠れ幅")
    ap.add_argument("--channels", type=int, default=2,
                    help="CNN のチャンネル数")
    ap.add_argument("--hidden", type=int, default=3,
                    help="CNN の全結合隠れ幅")
    ap.add_argument("--size", type=int, default=8, help="入力画像の一辺")
    ap.add_argument("--n", type=int, default=256, help="学習データ点数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", action="store_true",
                    help="CNN/FNN × ReLU/tanh の 4 通りを回す")
    ap.add_argument("--out-dir", default="traj_out")
    a = ap.parse_args()

    disable_broken_pulp()
    gammas = [float(x) for x in a.gammas.split(",")]
    common = dict(depth=a.depth, loss=a.loss, params=a.params,
                  max_vars=a.max_vars, max_vars_hard=a.max_vars,
                  steps=a.steps, lr=a.lr,
                  init_scale=a.init_scale, checkpoints=a.checkpoints,
                  gammas=gammas, exact=a.exact,
                  exact_timeout=a.exact_timeout,
                  taylor_order=a.taylor_order, n_data=a.n_data,
                  seed=a.seed, width=a.width, channels=a.channels,
                  hidden=a.hidden, size=a.size, n=a.n)

    combos = ([("cnn", "relu"), ("cnn", "tanh"),
               ("fnn", "relu"), ("fnn", "tanh")] if a.batch
              else [(a.arch, a.act)])
    outdir = a.out_dir if a.batch else None
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    for arch, act in combos:
        spec = default_spec(arch=arch, act=act, **common)
        print(f"\n=== {spec['label']} ===")
        res = run_trajectory(spec)
        path = (a.out or f"traj_{arch}_{act}_d{a.depth}.json")
        if outdir:
            path = os.path.join(outdir, f"traj_{arch}_{act}_d{a.depth}.json")
        with open(path, "w") as fh:
            json.dump(res, fh)
        tr = res["traj"]
        print(f"  -> {path}  ({len(tr)} 点、{res['wall']}s)")
        for g in gammas:
            v = np.array([r[f"valid_{g:g}"] for r in tr])
            print(f"     γ={g:>6g}  閾値 {-g / res['nbeta']:+.4f}  "
                  f"有効 {100 * v.mean():>3.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
