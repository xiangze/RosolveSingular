r"""
fig_valid_nn.py — 学習軌跡上の厳密 λ・λ̂・h_min・λ̂ の有効区間を 4 段で描く

`traj_nn.py` (ReLU / tanh の CNN・FNN) と `traj.py` (深層線形網) の
どちらの JSON も読める。違いは厳密 λ の出所だけ:

  exact_kind = "aoyagi"  : 全点で閉形式が引ける    -> 階段線で描く
  exact_kind = "certify" : 一部の点でしか解けない  -> 点で描く
                           (塗りつぶし = 解けた、白抜き = 失敗/時間切れ)

------------------------------------------------------------------
4 段 (横軸は共有、ステップ数の対数)
------------------------------------------------------------------
  (a) 訓練損失 L_n
  (b) λ と λ̂。λ ≤ d/2 の帯、rank(H)/2 の参照線、
      λ̂ は**実線 = 事後が正規化できる区間、点線 = できない区間**
  (c) 実測 h_min と閾値 −γ/(nβ)
  (d) λ̂ の有効区間

------------------------------------------------------------------
rank(H)/2 の参照線について
------------------------------------------------------------------
W₀ が滑らかで法方向に非退化なら λ = codim/2 = rank(H)/2 になる
(準正則)。したがって

  厳密 λ が rank(H)/2 と一致   -> その点は「穏やかな特異点」
  厳密 λ が rank(H)/2 より小   -> 法方向に余分な平坦さがある (深い特異点)

一般に λ ≤ codim/2 なので、この線は**厳密 λ の上界**でもある。
原点など Hesse 行列が恒等的に 0 の点では rank(H)/2 = 0 になるが
真の λ は正なので、そこでは参照線のほうが外れる。

------------------------------------------------------------------
使い方
------------------------------------------------------------------
    python fig_valid_nn.py traj_out/*.json --out-dir fig_out
    python fig_valid_nn.py traj.json --out llc_validity.png
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

# ---- 配色 (検証済みパレットの slot 1/2/3 + ink) ---------------------
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#9a9790"
GRID = "#e6e4de"
SPINE = "#c9c6bd"
SURFACE = "#fcfcfb"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

mpl.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 9,
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": SPINE, "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.labelsize": 9.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "legend.frameon": False, "legend.fontsize": 8.3,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})


def runs(mask) -> List:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _nice_xlim(step, frac=0.02):
    """先頭の変化が無い区間を落として、動きのある範囲だけ出す。"""
    return max(1.0, float(step[0])), float(step[-1])


def draw(d: Dict, out_path: str, xlo=None, xhi=None) -> Dict:
    tr = d["traj"]
    nbeta, dim = d["nbeta"], d["dim"]
    gammas = sorted(float(g) for g in d["gammas"])
    gcol = {g: SLOTS[i % len(SLOTS)] for i, g in enumerate(gammas)}
    # 古い traj.py の JSON には exact_kind が無いので内容から判定する
    kind = d.get("exact_kind")
    if kind is None:
        kind = "aoyagi" if "lam_exact" in tr[0] else "certify"
    if "label" not in d and "H" in d:
        d["label"] = f"深層線形網 $H$={tuple(d['H'])}"

    step = np.array([r["step"] for r in tr], float)
    lossv = np.array([r["loss"] for r in tr])
    hmin = np.array([r["h_min"] for r in tr])
    if "rank_H" in tr[0]:
        rankH = np.array([r["rank_H"] for r in tr], float)
    elif "eig" in tr[0]:
        tol = 1e-8
        rankH = np.array([float(np.sum(np.array(r["eig"]) > tol))
                          for r in tr])
    else:
        rankH = np.full(len(tr), np.nan)
    lam_h = {g: np.array([r[f"lam_hat_{g:g}"] for r in tr]) for g in gammas}
    valid = {g: np.array([r[f"valid_{g:g}"] for r in tr]) for g in gammas}
    # 正規化できることは**必要条件にすぎない**。h_min が閾値のすぐ上だと
    # 分母が 0 に近い項が出て λ̂ が負になったり d/2 を超えたりする。
    # λ は 0 < λ <= d/2 でなければならないので、そこまで見て初めて使える。
    sane = {g: (valid[g] & (lam_h[g] > 0) & (lam_h[g] <= dim / 2))
            for g in gammas}

    XLO = xlo or max(1.0, step[0])
    XHI = xhi or step[-1]
    dmax = dim / 2

    # ---- 厳密 λ ----
    if kind == "aoyagi":
        lam_ex = np.array([r["lam_exact"] for r in tr])
        rank = np.array([r["rank"] for r in tr])
        trans = [int(step[i]) for i in range(1, len(tr))
                 if rank[i] != rank[i - 1]]
    else:
        lam_ex, trans = None, []
        ex_ok = [(r["step"], r["exact"]["lam"], r["exact"].get("lam_str", ""))
                 for r in tr
                 if r.get("exact", {}).get("status") == "ok"]
        ex_bad = [(r["step"], r["exact"].get("status", "?")) for r in tr
                  if r.get("exact") and r["exact"].get("status") != "ok"]

    fig, axes = plt.subplots(
        4, 1, figsize=(7.6, 8.9), sharex=True,
        gridspec_kw={"height_ratios": [0.78, 1.6, 1.25, 0.38], "hspace": 0.34})
    axA, axB, axC, axD = axes
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(XLO, XHI)
        ax.spines[["top", "right"]].set_visible(False)
        for x in trans:
            ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)

    # ---------- (a) 損失 ----------
    axA.plot(step, lossv, color=INK, lw=1.8, solid_capstyle="round", zorder=3)
    axA.set_yscale("log")
    axA.set_ylabel("訓練損失 $L_n$")
    axA.set_title(f"{d.get('label', '')} — "
                  r"厳密 $\lambda$ と $\hat{\lambda}$ の有効区間",
                  pad=28, loc="left", fontweight="bold", color=INK,
                  fontsize=10.5)
    sub = (f"動かす変数 $d$={dim}"
           + (f" / 全 {d['d_all']}" if "d_all" in d else "")
           + f"、$n$={d['n_data']}、" + rf"$n\beta^*$={nbeta:.1f}")
    if any("dead" in r for r in tr):
        dd = [r["dead"] for r in tr if "dead" in r]
        u = tr[0].get("units")
        sub += f"、死んだユニット {dd[0]}→{dd[-1]} / {u}"
    axA.text(0, 1.17, sub, transform=axA.transAxes, fontsize=8.4, color=INK2)

    # ---------- (b) λ ----------
    top = max(dmax * 1.35, 12.0)
    axB.axhspan(dmax, top, color=GRID, alpha=0.9, zorder=0, lw=0)
    axB.axhline(dmax, color=MUTED, lw=1.0, ls=(0, (2, 2)), zorder=2)
    axB.text(XLO * 1.06, dmax + top * 0.022,
             rf"$\lambda\leq d/2={dmax:g}$ — この上は原理的に不可能",
             ha="left", va="bottom", fontsize=8, color=INK2)
    axB.axhline(0, color=MUTED, lw=0.8, zorder=2)

    if np.isfinite(rankH).any():
        axB.step(step, rankH / 2, where="post", color=INK2, lw=1.3,
                 ls=(0, (5, 2.5)), zorder=4)

    for g in gammas:
        y, c, v = lam_h[g], gcol[g], valid[g]
        axB.plot(step, y, color=c, lw=1.0, ls=(0, (1.5, 2)), alpha=0.6,
                 zorder=3)
        for a, b in runs(v):
            axB.plot(step[a:b + 1], y[a:b + 1], color=c, lw=2.0,
                     solid_capstyle="round", zorder=5)

    handles = []
    if kind == "aoyagi":
        axB.step(step, lam_ex, where="post", color=INK, lw=2.3,
                 solid_capstyle="round", zorder=6)
        handles.append(Line2D([], [], color=INK, lw=2.3,
                              label=r"厳密 $\lambda$（閉形式）"))
    else:
        if ex_ok:
            xs = [p[0] for p in ex_ok]
            ys = [p[1] for p in ex_ok]
            axB.plot(xs, ys, "o", ms=7, color=INK, mec=SURFACE, mew=1.3,
                     ls="none", zorder=7)
            for x, yv, s in ex_ok:
                axB.annotate(rf"${s}$", xy=(x, yv), xytext=(0, 8),
                             textcoords="offset points", ha="center",
                             fontsize=8, color=INK, zorder=8)
            handles.append(Line2D([], [], color=INK, marker="o", ms=7,
                                  ls="none", label=r"厳密 $\lambda$（解消）"))
        if ex_bad:
            axB.plot([p[0] for p in ex_bad],
                     [dmax * 0.5] * len(ex_bad), "o", ms=7, mfc="none",
                     mec=INK2, mew=1.3, ls="none", zorder=7)
            handles.append(Line2D([], [], marker="o", ms=7, mfc="none",
                                  mec=INK2, mew=1.3, ls="none",
                                  label="解けず（" +
                                        "/".join(sorted({p[1] for p in ex_bad}))
                                        + "）"))
    if np.isfinite(rankH).any():
        handles.append(Line2D([], [], color=INK2, lw=1.3, ls=(0, (5, 2.5)),
                              label=r"rank$(H)/2$（準正則ならこの値）"))
    handles += [Line2D([], [], color=gcol[g], lw=2.0,
                       label=rf"$\hat{{\lambda}}$   $\gamma$={g:g}")
                for g in gammas]
    handles.append(Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1.5, 2)),
                          label="点線 ＝ 事後が正規化できない区間"))

    # **有効な値だけ**から下端を決める。無効区間の λ̂ は外れ値なので
    # そこに合わせると図が潰れる (クリップされて見えなくなるのは正しい)
    ok = [lam_h[g][sane[g]] for g in gammas if sane[g].any()]
    if not ok:
        ok = [lam_h[g][valid[g]] for g in gammas if valid[g].any()]
    lo_b = min([float(np.min(v)) for v in ok] + [0.0]) if ok else -0.3 * dmax
    axB.set_ylim(max(min(lo_b * 1.25, -0.08 * dmax), -1.2 * dmax), top)
    axB.set_ylabel(r"$\lambda$  /  $\hat{\lambda}$")
    axB.legend(handles=handles, loc="lower left",
               bbox_to_anchor=(-0.005, 1.012), ncol=3, columnspacing=1.6,
               handlelength=1.9, labelspacing=0.3, fontsize=8.1)

    # ---------- (c) h_min ----------
    axC.axhline(0, color=MUTED, lw=0.8, zorder=2)
    span = max(abs(float(hmin.min())), gammas[0] / nbeta)
    ylo, yhi = -span * 1.30, span * 0.20
    off = []
    for i, g in enumerate(gammas):
        thr = -g / nbeta
        if thr < ylo:                      # 軸外: 線を引かず注記にまわす
            off.append((g, thr))
            continue
        axC.axhline(thr, color=gcol[g], lw=1.5, ls=(0, (5, 3)), zorder=3)
        if i == 0:
            tx, ha, va, dy = XLO * 1.06, "left", "bottom", 1
        elif i == 1:
            tx, ha, va, dy = XHI * 0.97, "right", "top", -1
        else:
            tx, ha, va, dy = XHI * 0.97, "right", "bottom", 1
        axC.text(tx, thr, rf"$-\gamma/(n\beta)$ = {thr:.3f}"
                 rf"  （$\gamma$={g:g}）", fontsize=8, color=INK2,
                 va=va, ha=ha,
                 transform=axC.transData).set_y(thr + dy * 0.02 *
                                                (abs(hmin.min()) + 0.2))
    axC.plot(step, hmin, color=INK, lw=2.0, solid_capstyle="round", zorder=5)
    for g in gammas:
        cr = np.where(hmin > -g / nbeta)[0]
        if len(cr):
            axC.plot([step[cr[0]]], [hmin[cr[0]]], "o", ms=6, color=gcol[g],
                     mec=SURFACE, mew=1.4, zorder=6)
    axC.set_ylim(ylo, yhi)
    if off:
        axC.text(XHI * 0.97, yhi * 0.45,
                 "／".join(rf"$\gamma$={g:g} の閾値 {t:.3f} は軸外"
                           "（全区間で有効）" for g, t in off),
                 fontsize=8, color=INK2, va="bottom", ha="right")
    axC.set_ylabel(r"$h_{\min}$   ($L_n$ の Hesse 最小固有値)")
    axC.text(XLO * 1.06, ylo * 0.94,
             r"太い黒線 ＝ 実測 $h_{\min}$ ／ 破線 ＝ 閾値 "
             r"$-\gamma/(n\beta)$ ／ ● ＝ 有効区間の始まり",
             fontsize=8, color=INK2, va="bottom", ha="left")

    # ---------- (d) 有効区間 ----------
    for k, g in enumerate(gammas):
        yy = len(gammas) - 1 - k
        for a, b in runs(valid[g]):            # 薄い帯 = 正規化できる
            lo = step[a]
            hi = step[b] if b + 1 == len(step) else step[b + 1]
            axD.barh(yy, hi - lo, left=lo, height=0.5, color=gcol[g],
                     alpha=0.3, edgecolor=SURFACE, linewidth=1.4, zorder=3)
        for a, b in runs(sane[g]):             # 濃い帯 = さらに 0<λ̂<=d/2
            lo = step[a]
            hi = step[b] if b + 1 == len(step) else step[b + 1]
            axD.barh(yy, hi - lo, left=lo, height=0.5, color=gcol[g],
                     edgecolor=SURFACE, linewidth=1.4, zorder=4)
        axD.text(XHI * 1.02, yy,
                 f"{100 * sane[g].mean():.0f}% / {100 * valid[g].mean():.0f}%",
                 va="center", ha="left", fontsize=8.2, color=INK2)
    axD.set_yticks(range(len(gammas)))
    axD.set_yticklabels([rf"$\gamma$={g:g}" for g in reversed(gammas)])
    axD.set_ylim(-0.6, len(gammas) - 0.4)
    axD.set_xlabel("勾配法のステップ数（対数軸）")
    axD.set_ylabel(r"$\hat{\lambda}$ 有効", labelpad=4)
    axD.grid(axis="y", visible=False)

    fig.text(0.012, 0.006,
             r"厳密 $\lambda$ は $\theta_t$ を真とした自己教師問題の値。"
             r"動かす部分空間に制限しているので全体の $\lambda$ の下界。"
             "\n"
             r"$\hat{\lambda}=\frac{1}{2}\sum_i n\beta f_i/(n\beta f_i+\gamma)$"
             r"（二次近似下の局所化事後の閉形式）、有効条件 "
             r"$h_{\min}>-\gamma/(n\beta)$。3 者とも同じ部分空間。"
             "\n"
             r"(d) 濃い帯 ＝ 正規化でき、かつ $0<\hat{\lambda}\leq d/2$／"
             r"薄い帯 ＝ 正規化はできるが $\hat{\lambda}$ が範囲外"
             r"（右の数字は その割合 / 正規化できる割合）。",
             fontsize=7.6, color=INK2, va="bottom", linespacing=1.5)

    fig.subplots_adjust(left=0.112, right=0.885, top=0.915, bottom=0.125)
    root = os.path.splitext(out_path)[0]
    for ext in ("png", "pdf"):
        fig.savefig(f"{root}.{ext}", dpi=200)
    plt.close(fig)

    summary = {"out": f"{root}.png",
               "valid": {f"{g:g}": float(valid[g].mean()) for g in gammas},
               "sane": {f"{g:g}": float(sane[g].mean()) for g in gammas},
               "h_min_range": [float(hmin.min()), float(hmin.max())],
               "d_half": dmax}
    if kind != "aoyagi":
        summary["exact_ok"] = len(ex_ok)
        summary["exact_failed"] = len(ex_bad)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("json", nargs="+", help="traj_nn.py / traj.py の出力")
    ap.add_argument("--out", default=None, help="1 本のときの出力先")
    ap.add_argument("--out-dir", default="fig_out")
    ap.add_argument("--xlo", type=float, default=None)
    ap.add_argument("--xhi", type=float, default=None)
    a = ap.parse_args()

    if len(a.json) > 1 or a.out is None:
        os.makedirs(a.out_dir, exist_ok=True)
    for path in a.json:
        with open(path) as fh:
            d = json.load(fh)
        out = (a.out if (a.out and len(a.json) == 1) else
               os.path.join(a.out_dir,
                            os.path.splitext(os.path.basename(path))[0]
                            + ".png"))
        s = draw(d, out, xlo=a.xlo, xhi=a.xhi)
        print(f"{d.get('label', path)}")
        print(f"  -> {s['out']}")
        print(f"     d/2={s['d_half']:g}  h_min∈"
              f"[{s['h_min_range'][0]:+.4f}, {s['h_min_range'][1]:+.4f}]")
        print("     使える率 / 正規化できる率 " + "、".join(
            f"γ={k}: {100 * s['sane'][k]:.0f}% / {100 * v:.0f}%"
            for k, v in s["valid"].items()))
        if "exact_ok" in s:
            print(f"     厳密 λ: 解けた {s['exact_ok']} / "
                  f"解けず {s['exact_failed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
