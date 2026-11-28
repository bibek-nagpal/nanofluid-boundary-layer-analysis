"""Final publication figures (results/final/). Reads stored results; recomputes only cheap closure maps."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from closures import closure_value

OUT = FIGURES
# validated categorical order (dataviz reference palette, light mode), fixed order, never cycled
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f2f1ee", "#eb6834"])
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)), (0, (1, 1)), (0, (6, 2))]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
KF = 0.613; R_FE = 6.0 / KF


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300); fig.savefig(f"{OUT}/{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


# ---------------- Fig. 1: far-field consistency / truncation dependence
fp = json.load(open(DATA / 'farfield_precise.json'))
wp = json.load(open(DATA / "wellposedness.json"))
ec = json.load(open(DATA / "energy_curved_drift.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6))
series = [("derived_M0", "derived Eq. (9), M = 0"), ("derived_M1", "derived Eq. (9), M = 1"),
          ("printed_M0", "printed equation, M = 0"), ("printed_M1", "printed equation, M = 1")]
for i, (k, lab) in enumerate(series):
    rows = [r for r in fp[k] if r["status"] == 0]
    ax[0].plot([r["L"] for r in rows], [r["F2_0"] for r in rows], ls=LS[i], marker=MK[i], ms=4, color=C[i], label=lab)
ax[0].set_xscale("log"); ax[0].set_yscale("symlog", linthresh=10)
ax[0].set_xlabel(r"truncation length $L$"); ax[0].set_ylabel(r"$F''(0)$")
ax[0].set_title(r"(a) curved stagnation flow, $\kappa=1$, $\lambda=3$, $F'(\infty)=1$", fontsize=8.5)
ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5,-0.22), ncol=2)
ax[0].set_xticks([5,10,20,40,80,160,320]); ax[0].set_xticklabels(["5","10","20","40","80","160","320"]); ax[0].minorticks_off()
L = wp["energy"]["L"]
e_series = [(wp["energy"]["cases"]["free-stream sources (Br=0.1, A=0.01)"], "flat, Br = 0.1, A = 0.01, B = 0"),
            (wp["energy"]["cases"]["no free-stream sources (Br=0, A=0)"], "flat, Br = A = B = 0"),
            ([r[2] for r in ec["rows"]["Br=0.1,A=0.01"]], r"curved $\kappa=1$, Br = 0.1, A = 0.01, B = 0"),
            ([r[2] for r in ec["rows"]["Br=0,A=0"]], r"curved $\kappa=1$, Br = A = B = 0")]
Lc = [r[0] for r in ec["rows"]["Br=0,A=0"]]
for i, (v, lab) in enumerate(e_series):
    xs = L if i < 2 else Lc
    ax[1].plot(xs, v, ls=LS[i], marker=MK[i], ms=4, color=C[i], label=lab)
lnL = np.log(L); v0 = np.array(e_series[0][0])
ax[1].plot(L, v0[3] + wp["energy"]["predicted_dNu_dlnL"] * (lnL - lnL[3]), color=INK2, lw=1, ls=":", label="asymptotic slope (flat)")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"truncation length $L$"); ax[1].set_ylabel(r"Nu Re$^{-1/2}$")
ax[1].set_title("(b) energy equation with free-stream sources", fontsize=8.5)
ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5,-0.22), ncol=2)
ax[1].set_xticks([5,10,20,40,80]); ax[1].set_xticklabels(["5","10","20","40","80"]); ax[1].minorticks_off()
fig.tight_layout(); save(fig, "fig6_truncation_dependence")

# ---------------- Fig. 2: curved stretching benchmark versus L
bt = json.load(open(DATA / 'curved_sheet_truncation.json'))
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for i, K in enumerate(["5", "10", "30"]):
    d = bt["data"][K]; conv = d["Cs"][-1]
    ax.plot(d["L"], 100 * (np.array(d["Cs"]) - conv) / conv, ls=LS[i], marker=MK[i], ms=4, color=C[i], label=f"K = {K}")
    ax.plot([10], [100 * (bt["ref_common"][K] - conv) / conv], marker="o", mfc="none", mec=INK, ms=7, ls="none",
            label="value repeated in literature" if i == 0 else None)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.01)
ax.set_ylim(0, 6); ax.set_xticks([6,10,20,40,80,120]); ax.set_xticklabels(["6","10","20","40","80","120"]); ax.minorticks_off()
ax.set_xlabel(r"truncation length $L$"); ax.set_ylabel("deviation from converged value (%)")
ax.set_title(r"curved stretching sheet, $-(F''(0)-1/K)$", fontsize=8.5); ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); save(fig, "fig7_benchmark_truncation")

# ---------------- Fig. 3: effective conductivity versus phi
phis = np.linspace(0, 0.05, 51)
sph = [("murshed_sph_printed", "Murshed sphere, printed (p = 2)"), ("murshed_sph", "Murshed sphere, corrected"),
       ("coated_sph", "coated sphere (Yu–Choi)"), ("maxwell", "Maxwell = HC n = 3")]
cyl = [("murshed_cyl", "Murshed cylinder (2-D, aligned)"), ("coated_cyl_transverse", "coated cyl., aligned transverse"),
       ("rayleigh2d", "aligned transverse, no layer"), ("hc6", "Hamilton–Crosser n = 6"),
       ("random_cyl", "random long cylinders"), ("coated_cyl_random", "coated cyl., random")]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for a, group, title in ((ax[0], sph, "(a) spherical closures"), (ax[1], cyl, "(b) cylindrical closures")):
    for i, (k, lab) in enumerate(group):
        a.plot(phis, [closure_value(k, p, R_FE, 3.0, 0.1) for p in phis], ls=LS[i], color=C[i], label=lab)
    a.set_xlabel(r"$\phi$"); a.set_title(title, fontsize=8.5); a.legend(fontsize=6.5)
ax[0].set_ylabel(r"$k_{nf}/k_f$")
fig.suptitle(r"Fe$_3$O$_4$–water ($k_p/k_f=9.79$), $h/a=0.1$, $k_l=3k_f$", fontsize=8.5)
fig.tight_layout(); save(fig, "fig1_closures")

# ---------------- Fig. 4: ranking maps
ha = np.linspace(0.0, 0.5, 101); gg = np.linspace(1.0, 12.0, 111)
pairs = [("(a) Murshed sphere vs\nMurshed 2-D cylinder", "murshed_sph", "murshed_cyl"),
         ("(b) coated sphere vs\ncoated aligned cylinder", "coated_sph", "coated_cyl_transverse"),
         ("(c) coated sphere vs\ncoated random cylinders", "coated_sph", "coated_cyl_random")]
Zs = [np.array([[closure_value(s, 0.03, R_FE, g, h) - closure_value(c, 0.03, R_FE, g, h) for h in ha] for g in gg]) for _, s, c in pairs]
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
for a, (title, _, _), Z in zip(axs, pairs, Zs):
    vm = abs(Z).max()
    im = a.pcolormesh(ha, gg, Z, cmap=DIVERGING, vmin=-vm, vmax=vm, shading="auto", rasterized=True)
    if Z.min() < 0 < Z.max(): a.contour(ha, gg, Z, levels=[0], colors=INK, linewidths=1.2)
    a.plot([0.1], [3.0], marker="*", color=INK, ms=8)
    a.set_title(title, fontsize=7.2); a.set_xlabel(r"$h/a$"); a.grid(False)
    cb = fig.colorbar(im, ax=a, orientation="horizontal", pad=0.25, shrink=0.9); cb.ax.tick_params(labelsize=6.5)
    cb.set_label(r"$(k_{sph}-k_{cyl})/k_f$", fontsize=7)
axs[0].set_ylabel(r"$k_l/k_f$")
fig.suptitle(r"$\phi=0.03$, Fe$_3$O$_4$–water. Orange: sphere higher; blue: cylinder higher; black line: tie; ★: $k_l=3k_f$, $h/a=0.1$", fontsize=7.5)
fig.tight_layout()
save(fig, "fig2_ranking_maps")

print("figures written to", OUT)
