"""Figures for manuscript v3: source-free propagation (quadrature), positive-B non-uniqueness and exact selected
solution, and reversal maps/thresholds under the two heating-parameter controls (fixed B, fixed C)."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from repo_paths import DATA, FIGURES, VERIFY  # noqa: F401
import json, numpy as np, mpmath as mp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from exact_source_solution import Phi, elasticity_exact, mu_star, H_family
from curved_bvp import property_ratios

OUT = FIGURES
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
                     "savefig.bbox": "tight"})
LS = ["-", "--", "-.", ":"]; MK = ["o", "s", "^", "D"]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300); fig.savefig(f"{OUT}/{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


# ---------------- Fig. 5: source-free propagation (quadrature)
pairs = json.load(open(DATA / "pairs_sourcefree.json")); sq = json.load(open(DATA / "sourcefree_quadrature.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
aligned = {"Murshed (corrected) vs Murshed 2-D", "Murshed (printed) vs Murshed 2-D", "Coated sphere vs coated aligned cylinder", "Maxwell vs Rayleigh 2-D"}
for ci, cfg in enumerate(("W1", "W2")):
    for name, rows in pairs["cases"][cfg].items():
        dk = [r["dk_pct"] for r in rows]; dn = [r["dNu_pct"] for r in rows]
        ax[0].plot(dk, dn, ls="none", marker=MK[ci], ms=3.5, color=C[ci], mfc=C[ci] if name in aligned else "none")
ax[0].plot([], [], ls="none", marker=MK[0], color=C[0], label="W1 (flat stagnation)")
ax[0].plot([], [], ls="none", marker=MK[1], color=C[1], label=r"W2 (curved sheet, $\kappa=5$)")
xx = np.linspace(-11, 11, 3)
ax[0].plot(xx, xx, color=INK2, lw=0.8, ls="--", label=r"$\Delta Nu/Nu=\Delta k/k$")
# rigorous finite-difference bound (Corollary): |ln(Nu_s/Nu_c)| < |ln((k_s+Ra)/(k_c+Ra))|, here with k_c ~ 1.1, Ra = 0.5
kc = 1.12; ks = kc * (1 + xx / 100); bnd = 100 * ((ks + 0.5) / (kc + 0.5) - 1)
ax[0].plot(xx, bnd, color=INK2, lw=0.8, ls=":", label=r"bound $(k_s+Ra)/(k_c+Ra)-1$, $k_c=1.12$")
ax[0].set_xlabel(r"$(k_{sph}-k_{cyl})/k_{cyl}$ (%)"); ax[0].set_ylabel(r"$(Nu_{sph}-Nu_{cyl})/Nu_{cyl}$ (%)")
ax[0].set_title(r"(a) source-free, Pr = 6.2, Ra = 0.5, $0.005\leq\phi\leq0.05$", fontsize=8.2); ax[0].legend(fontsize=6.2, loc="upper left")
for i, cfg in enumerate(("W1", "W2")):
    rows = sorted([g for g in sq["grid"] if g["cfg"] == cfg and g["Ra"] == 0.5 and g["A6"] == 1.3], key=lambda g: g["Pr"])
    ax[1].plot([g["Pr"] for g in rows], [g["elasticity"] for g in rows], ls=LS[i], marker=MK[i], color=C[i],
               label={"W1": "W1, Ra = 0.5", "W2": "W2, Ra = 0.5"}[cfg])
    rows = sorted([g for g in sq["grid"] if g["cfg"] == cfg and g["Ra"] == 2.0 and g["A6"] == 1.3], key=lambda g: g["Pr"])
    ax[1].plot([g["Pr"] for g in rows], [g["elasticity"] for g in rows], ls=LS[i + 2], marker=MK[i], mfc="none", color=C[i],
               label={"W1": "W1, Ra = 2", "W2": "W2, Ra = 2"}[cfg])
ax[1].axhline(1.3 / 1.8, color=INK2, lw=0.8, ls=":", label="bound, Ra = 0.5"); ax[1].axhline(1.3 / 3.3, color=INK2, lw=0.8, ls="-.", label="bound, Ra = 2")
ax[1].set_xscale("log"); ax[1].set_ylim(0, 0.8); ax[1].set_xlabel("Pr"); ax[1].set_ylabel(r"$\partial\ln Nu/\partial\ln(k_{nf}/k_f)$")
ax[1].set_title(r"(b) exact elasticity (quadrature), $A_6=1.3$", fontsize=8.2); ax[1].legend(fontsize=6.2, ncol=2, loc="upper right")
fig.tight_layout(); save(fig, "fig3_sourcefree_propagation")

# ---------------- Fig. 6: non-uniqueness and exact selected solution (lambda = 1, S = 0)
ex = json.load(open(DATA / "exact_source_solution.json"))["nonuniqueness_example"]
mu0, eps0, cs = ex["mu"], ex["eps"], ex["c_star"]
xs = np.logspace(-2, 3, 300)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for i, (frac, lab) in enumerate([(1.0, r"$c=c_*$ (selected; Nu = 0.416)"), (0.5, r"$c=c_*/2$ (Nu = 0.208)"), (0.0, r"$c=0$ (Nu = 0)")]):
    H = [abs(float(H_family(x, mu0, eps0, cs * frac))) for x in xs]
    ax[0].plot(xs, np.maximum(H, 1e-30), ls=LS[i], color=C[i], label=lab)
ax[0].plot(xs[150:], 0.25 * xs[150:]**(-mu0), color=INK2, lw=0.8, ls=":", label=r"$\propto\xi^{-\mu}$ (slow mode)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-8, 2)
ax[0].set_xlabel(r"$\xi$"); ax[0].set_ylabel(r"$|H(\xi)|$")
ax[0].set_title(r"(a) all satisfy $H(0)=1$, $H(\infty)=0$ ($\mu=0.69$)", fontsize=8.2); ax[0].legend(fontsize=6.3, loc="lower left")
mus = np.linspace(0.0, 1.97, 400)
nr = [float(Phi(m) / Phi(0)) for m in mus]
ax[1].axvspan(1, 2, color=GRID, alpha=0.6, lw=0)
ax[1].plot(mus, nr, color=C[0], label=r"$Nu_*(\mu)/Nu_*(0)$")
for j, ratio in enumerate((1.0, 0.7)):
    D = 1.0; A6 = ratio
    E = [float(elasticity_exact(m, A6, D)) if m < 0.985 else np.nan for m in mus]
    ax[1].plot(mus[mus < 1], np.array(E)[mus < 1], ls=LS[j + 1], color=C[j + 1], label=rf"elasticity, fixed $B$, $A_6/D={ratio}$")
    ms = float(mu_star(ratio)); ax[1].plot([ms], [0], marker="o", color=C[j + 1], ms=5)
ax[1].plot([0, 1], [0.35, 0.35], ls=":", color=C[3], lw=1.8, label=r"elasticity, fixed $C$, $A_6/D=0.7$")
ax[1].axhline(0, color=INK2, lw=0.8); ax[1].axvline(2, color=INK2, lw=0.6, ls=":")
ax[1].text(1.5, 0.08, "Nu < 0", fontsize=6.5, color=INK2); ax[1].text(1.62, -1.35, r"$\mu_c=2$", fontsize=6.5, color=INK2)
ax[1].set_ylim(-1.5, 1.1); ax[1].set_xlim(0, 2); ax[1].set_xlabel(r"$\mu=A_1A_6B/(A_2A_5\mathrm{Pr})$")
ax[1].set_title(r"(b) selected solution ($S=0$): Nu and conductivity elasticity", fontsize=8.2); ax[1].legend(fontsize=5.8, loc="upper right", framealpha=0.9, frameon=True)
fig.tight_layout(); save(fig, "fig4_internal_heating_exact")

# ---------------- Fig. 7: reversal maps (fixed B) and thresholds under both controls
w1 = json.load(open(DATA / "w1_selected.json"))["map"]; Bs = np.array(w1["B"]); Prs = np.array(w1["Pr"])
th = json.load(open(DATA / "w1_reversal_thresholds.json"))
pr = property_ratios(0.03); A6 = 1.15; Ra = 0.5; D = A6 + Ra
cmap4 = ListedColormap(["#e34948", "#eb6834", "#2a78d6"])  # Nu<0 | reversed | normal
Bf = np.linspace(0, 1.0, 201); Prf = np.logspace(np.log10(0.85), np.log10(11.5), 141)
Z = np.zeros((len(Prf), len(Bf))); mst = float(mu_star(A6 / D))
for i, p in enumerate(Prf):
    mu = pr['A1'] * A6 * Bf / (pr['A2'] * pr['A5'] * p)
    Z[i] = np.where(mu >= 1, -1, np.where(mu > mst, 0, 1))
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
axs[0].pcolormesh(Bf, Prf, Z, cmap=cmap4, vmin=-1.5, vmax=1.5, shading="auto", rasterized=True)
axs[0].set_title("(a) exact, $\\lambda=1$, $S=0$, fixed $B$", fontsize=7.8)
S = np.array(w1["slope"]); Nu = np.array(w1["Nu"])
Zw = np.where(Nu <= 0, -1, np.where(S < 0, 0, 1))
axs[1].pcolormesh(Bs, Prs, Zw, cmap=cmap4, vmin=-1.5, vmax=1.5, shading="nearest", rasterized=True)
axs[1].set_title("(b) W1, $\\lambda=3$, $S=0.5$, fixed $B$", fontsize=7.8)
for a in axs[:2]:
    a.set_yscale("log"); a.set_yticks([1, 2, 3, 5, 10]); a.set_yticklabels(["1", "2", "3", "5", "10"]); a.grid(False)
    a.set_xlabel(r"heat-source parameter $B$"); a.set_ylim(0.85, 11.5)
axs[0].set_ylabel("Pr")
P = [r["Pr"] for r in th]
axs[2].plot(P, [r["B_c"] for r in th], color=INK2, marker="s", ms=3.5, label=r"critical $B_c$ ($q=q_1$)")
axs[2].plot(P, [r["fixed_C"][0]["B"] for r in th], color=C[3], marker="^", ms=4, ls="--", label=r"reversal, fixed $C$")
axs[2].plot(P, [r["fixed_B"][0]["B"] for r in th], color=C[1], marker="o", ms=3.5, label=r"reversal, fixed $B$")
from matplotlib.ticker import NullFormatter
axs[2].set_xscale("log"); axs[2].set_yscale("log"); axs[2].xaxis.set_minor_formatter(NullFormatter()); axs[2].set_xticks([1, 2, 3, 4, 6.2]); axs[2].set_xticklabels(["1", "2", "3", "4", "6.2"])
axs[2].set_xlabel("Pr"); axs[2].set_ylabel(r"$B$ at baseline $A_6=1.15$"); axs[2].legend(fontsize=6.0, loc="upper left")
axs[2].set_title("(c) W1 thresholds", fontsize=7.8)
fig.legend(handles=[Patch(color="#2a78d6", label=r"$\partial Nu/\partial k_{nf}>0$ (ranking follows $k_{nf}$)"),
                    Patch(color="#eb6834", label=r"$\partial Nu/\partial k_{nf}<0$ (ranking reversed)"),
                    Patch(color="#e34948", label=r"$Nu\leq0$")], loc="lower center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "fig5_reversal_thresholds")
print("ok", mst)
