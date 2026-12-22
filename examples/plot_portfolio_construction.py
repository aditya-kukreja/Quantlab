"""Plot reports/portfolio_construction.csv as change-vs-original heatmaps. Run from the project root."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
t = pd.read_csv("reports/portfolio_construction.csv")
base = t[t.variant=="as_is"].set_index(["universe","base"])
v = t[t.variant!="as_is"].copy()
for m in ["cagr","sharpe","max_drawdown"]:
    v["d_"+m] = v.apply(lambda r: r[m]-base.loc[(r.universe,r.base),m], axis=1)
uni_lab = {"us_sectors":"US sectors","global_assets":"Global assets","uk_etfs":"UK ETFs"}
base_lab = {"buy_and_hold":"Buy & hold","xs_momentum":"Momentum","trend_vol_target":"Trend"}
var_lab = {"erc_shrink":"Risk parity","hrp":"HRP","minvar_rmt_cap40":"Min-var\n(cap 40%)",
           "maxdiv_shrink_cap40":"Max-div\n(cap 40%)","erc_shrink_vol10":"Risk parity\n+10% vol"}
rows = [(u,b) for u in uni_lab for b in base_lab]
cols = list(var_lab)
cmap = LinearSegmentedColormap.from_list("div", ["#ec4647","#efefef","#257de0"])
INK, INK2 = "#191919", "#666666"
panels = [("d_cagr","Change in CAGR","pp",100,"{:+.1f}"),
          ("d_sharpe","Change in Sharpe ratio","",1,"{:+.2f}"),
          ("d_max_drawdown","Change in max drawdown","pp, + = shallower",100,"{:+.0f}")]
fig, axes = plt.subplots(1,3, figsize=(17,7.6), constrained_layout=True)
for ax,(col,title,unit,scale,fmt) in zip(axes,panels):
    M = np.array([[v[(v.universe==u)&(v.base==b)&(v.variant==c)][col].iloc[0]*scale for c in cols] for u,b in rows])
    lim = np.abs(M).max()
    ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0,-lim,lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            strong = abs(M[i,j]) > 0.6*lim
            ax.text(j,i,fmt.format(M[i,j]),ha="center",va="center",fontsize=10,
                    color="white" if strong else INK)
    # 2px surface gaps between cells
    for k in range(1,M.shape[1]): ax.axvline(k-0.5,color="white",lw=2)
    for k in range(1,M.shape[0]): ax.axhline(k-0.5,color="white",lw=2 if k%3 else 6)
    ax.set_xticks(range(len(cols)), [var_lab[c] for c in cols], fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [f"{uni_lab[u]} · {base_lab[b]}" for u,b in rows] if ax is axes[0] else [""]*len(rows), fontsize=10, color=INK)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{title}" + (f"  ({unit})" if unit else ""), loc="left", fontsize=12, color=INK, pad=38, fontweight="bold")
fig.suptitle("Risk-based sizing vs each strategy's original sizing (real data, Trading 212 costs on)\n"
             "Blue = better than original, red = worse.  US/global from 2005/2007, UK from 2009.",
             x=0.01, ha="left", fontsize=13, color=INK)
fig.savefig("reports/portfolio_construction.png", dpi=150, facecolor="white")
