"""
test_hf_reference.py
====================
Impact of the subtracted reference density matrix ("none" | "half" | "cnp" | "valence") on the converged
Hartree-Fock solution, at a few (n, D) points.

For every (point, reference) the ground state is searched with the scan's strategy (symmetric start + random
per-flavor seeds, lowest-energy converged run wins; the SAME seeds are used for all references). Stored/printed:
phase, flavor densities, mu, Hartree Sigma_z, Sigma(k=0) per flavor, energy, and the full Sigma(k) arrays (.npz).

Figures (DATA_DIR / FIGURES_DIR / "reference_test"):
  bands_<point>.png : 2 x 2 band structures (one panel per reference) of the converged effective Hamiltonian
                      h0 + Sigma_0 +/- sqrt((Delta + Sigma_z + Sigma_z^H)^2 + |X + Sigma_12|^2) along k_y = 0,
                      4 flavors, SCF chemical potential mu (dashed) and charge-neutrality point (CNP, dotted):
                      the mu for which the total carrier density of these converged bands is 0.
                      If the converged bands are gapped at neutrality, the gap is shaded and the CNP is its midpoint.
  sigma_<point>.png : Sigma_0(k) - Sigma_0(0), Sigma_z(k), |Sigma_12|(k) along k_y = 0 of the most occupied flavor,
                      one curve per reference.

All parameters are set in the PARAMETERS block below.
Cost ~ (1 + N_SEEDS) SCF runs x 4 references x 5 points; reduce N_SEEDS / increase DK, or use POINT_INDICES, for a quick look.
"""

import json
import time
import numpy as np
from scipy.optimize import brentq
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import model.config as config
from model.analysis import (
    get_kmesh, build_coulomb_kernels_fft, build_hf_model, solve_scf_hf,
    pauli_components, count_degenerate_flavors,
    get_bands_from_arrays, get_flavor_density_from_bands,
)

# ===================================================
#                    PARAMETERS
# ===================================================
# (n [cm^-2], D [meV])
POINTS = [(-1.75e12, 0.0), (-1.3e12, 0.0), (-5e11, 0.0), (-1.75e12, 7.0), (-5e11, 7.0)]
REFERENCES = ["none", "half", "cnp", "valence"]
POINT_INDICES = None                      # None = all points, or a list of indices into POINTS, e.g. [0, 3]

# k-mesh (M = round(K_LIM / DK), N = 2M + 1 points)
K_LIM = 0.25                              # [1/a]
DK = 1e-3                                 # [1/a]
N_SEEDS = 4                               # random seeds per (point, reference), plus the symmetric start

TOLERANCE, MAX_ITER, MIXING = 1e-6, 600, 0.4
MU_MIN, MU_MAX = -0.3, 0.3
AMPLITUDES = (3e-3, 6e-3, 12e-3)          # seed amplitudes [eV], cycled
SEED0 = 1000
THRESHOLD, PHASE_RTOL = 1e6, 1e-3         # phase classification (as in the scan)
CNP_EPS = 1e3                             # |n| [cm^-2] below which the density counts as zero (CNP search)
GAP_SHOW = 0.5e-3                         # [eV] shade the neutrality gap above this width
K_PLOT = 0.15                             # [1/a] half-width of the k-axis in the band plots
Y_WINDOW = 0.05                           # [eV] half-height of the band plot around mu/CNP

FLAVOR_LABELS = ["K↑", "K'↑", "K↓", "K'↓"]   # canonical order of build_systems_with_displacement
REF_COLORS = {"none": "C3", "half": "C1", "cnp": "C0", "valence": "C2"}


# ===================================================
#                    HELPERS
# ===================================================
def build_model(D, reference, KX, KY, kernels):
    """build_hf_model, with 'none' (nothing subtracted) added on top without touching the package."""
    if reference == "none":
        m = build_hf_model(D, KX, KY, config, reference="half", kernels=kernels)
        m["ref_mode"], m["Delta_ref"] = "none", np.zeros(m["n_flavors"])
        return m
    return build_hf_model(D, KX, KY, config, reference=reference, kernels=kernels)


def effective_bands(model, Sigma, SzH):
    """Effective (h0, Delta, X) arrays and bands (E+, E-) per flavor from a self-energy."""
    S0 = 0.5 * (Sigma[:, 0, 0] + Sigma[:, 1, 1]).real
    Sz = 0.5 * (Sigma[:, 0, 0] - Sigma[:, 1, 1]).real
    h0e = model["h0"] + S0
    De = model["Delta"][:, None, None] + Sz + SzH
    Xe = model["X"] + Sigma[:, 0, 1]
    return [get_bands_from_arrays(h0e[a], De[a], Xe[a]) for a in range(model["n_flavors"])]


def total_density(bands, mu, model):
    return sum(get_flavor_density_from_bands(b, mu, model["T_eff"], model["prefactor"], model["unit_cell_to_cm2"])
               for b in bands)


def find_cnp(bands, model):
    """
    Chemical potential(s) at which the total carrier density of `bands` is zero.
    Returns (mu_cnp, mu_lo, mu_hi): n(mu_lo) = -CNP_EPS, n(mu_hi) = +CNP_EPS; mu_cnp is their midpoint.
    mu_hi - mu_lo is ~0 for a metal and the gap for an insulator (n = 0 on the whole gap).
    """
    f = lambda mu, s: total_density(bands, mu, model) - s * CNP_EPS
    out = []
    for s in (-1, +1):
        w = MU_MAX
        while w <= 3.0:                                   # widen the bracket if needed
            if f(-w, s) * f(w, s) < 0:
                out.append(brentq(f, -w, w, args=(s,), xtol=1e-9))
                break
            w *= 2
        else:
            out.append(np.nan)
    mu_lo, mu_hi = out
    return 0.5 * (mu_lo + mu_hi), mu_lo, mu_hi


def solve_point(model, n, seeds, verbose=True):
    """Multi-start SCF; returns (best result, label, list of (label, E, converged))."""
    starts = [(f"rand{i}", dict(seed_shifts=s)) for i, s in enumerate(seeds)]
    runs, best = [], None
    for label, kw in starts:
        r = solve_scf_hf(model, n, mu_min=MU_MIN, mu_max=MU_MAX, max_iter=MAX_ITER, tolerance=TOLERANCE,
                         mixing=MIXING, verbose=False, **kw)
        ok = r is not None and r["converged"]
        runs.append((label, r["energy"] if ok else np.nan, ok))
        if ok and (best is None or r["energy"] < best[0]["energy"]):
            best = (r, label)
    return best, runs


# ===================================================
#                      PLOTS
# ===================================================
def plot_bands(point_tag, title, results, KX, outdir):
    kx = KX[0]
    c = len(kx) // 2
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    styles = [("C0", "-", 2.2), ("C1", "--", 1.8), ("C2", "-.", 1.4), ("C4", ":", 1.6)]
    for ax, ref in zip(axes.ravel(), REFERENCES):
        R = results.get(ref)
        if R is None:
            ax.set_title(f"{ref}: no converged solution", fontsize=10)
            continue
        for a, bnd in enumerate(R["bands"]):
            col, ls, lw = styles[a]
            for i, E in enumerate(bnd):
                ax.plot(kx, E[c, :] * 1e3, color=col, ls=ls, lw=lw, label=FLAVOR_LABELS[a] if i == 0 else None)
        mu, cnp, lo, hi = R["mu"] * 1e3, R["mu_cnp"] * 1e3, R["cnp_lo"] * 1e3, R["cnp_hi"] * 1e3
        if hi - lo > GAP_SHOW * 1e3:
            ax.axhspan(lo, hi, color="magenta", alpha=0.12, lw=0)
        # ax.axhline(cnp, color="magenta", ls=(0, (1, 1.5)), lw=1.8, label=f"CNP = {cnp:.2f} meV")
        ax.axhline(mu, color="k", ls="--", lw=1.2, label=f"μ = {mu:.2f} meV")
        # ax.set_ylim(min(mu, cnp) - Y_WINDOW * 1e3, max(mu, cnp) + Y_WINDOW * 1e3)
        ax.set_ylim(mu - Y_WINDOW * 1e3, mu + Y_WINDOW * 1e3)
        n12 = np.array(R["n_flavs"]) / 1e12
        ax.set_title(f"ref = {ref} | phase {R['phase']} | n_α = " + ", ".join(f"{x:+.2f}" for x in n12)
                     + " ×1e12" + ("" if R["converged"] else " (NOT conv.)"), fontsize=9)
        ax.set_xlabel(r"$k_x$ [1/a]  ($k_y=0$)")
        ax.set_ylabel("E [meV]")
        ax.set_xlim(-K_PLOT, K_PLOT)
        ax.legend(fontsize=7, ncol=3, loc="upper center", framealpha=0.85)
    fig.suptitle(title + "   (shared flavor colors; degenerate flavors overlap)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"bands_{point_tag}.png", dpi=150)
    plt.close(fig)


def plot_sigma(point_tag, title, results, KX, outdir):
    kx = KX[0]
    c = len(kx) // 2
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ref in REFERENCES:
        R = results.get(ref)
        if R is None:
            continue
        a = int(np.argmax(np.abs(R["n_flavs"])))
        S0, _, _, Sz = pauli_components(R["Sigma"][a])
        S12 = np.abs(R["Sigma"][a][0, 1])
        kw = dict(color=REF_COLORS[ref], label=ref)
        axes[0].plot(kx, (S0[c] - S0[c, c]) * 1e3, **kw)
        axes[1].plot(kx, Sz[c] * 1e3, **kw)
        axes[2].plot(kx, S12[c] * 1e3, **kw)
    for ax, t in zip(axes, [r"$\Sigma_0(k)-\Sigma_0(0)$", r"$\Sigma_z^F(k)$", r"$|\Sigma_{12}(k)|$"]):
        ax.set_title(t)
        ax.set_xlabel(r"$k_x$ [1/a]")
        ax.set_ylabel("meV")
    axes[0].legend()
    fig.suptitle(title + "  (flavor with the largest |n_α|, per reference)", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"sigma_{point_tag}.png", dpi=150)
    plt.close(fig)


# ===================================================
#                       MAIN
# ===================================================
def main():
    idx = range(len(POINTS)) if POINT_INDICES is None else POINT_INDICES
    M = int(round(K_LIM / DK))
    N = 2 * M + 1
    KX, KY = get_kmesh(K_LIM, N)
    dk = KX[0, 1] - KX[0, 0]
    kernels = build_coulomb_kernels_fft(N, dk, config.e2_over_eps, config.d_layers)
    phase_idx = {l: i for i, l in enumerate(config.PHASE_ORDER)}

    fig_dir = config.FIGURES_DIR / "reference_test"
    data_dir = config.DATA_DIR / "reference_test"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    seeds = [AMPLITUDES[i % len(AMPLITUDES)] * np.random.default_rng(SEED0 + i).uniform(-1, 1, 4)
             for i in range(N_SEEDS)]
    # NOTE: seed i = amp_i * u_i with u_i = rng(SEED0 + i).uniform(-1, 1, 4), as in test_hf_scf_convergence.py;
    # the same seeds are used for every reference.

    print(f"mesh N = {N}, dk = {dk:.2e}, K_LIM = {K_LIM}, seeds = {N_SEEDS}, T = {config.T_eff/8.617e-5:.1f} K")
    summary = []

    for ip in idx:
        n, D_meV = POINTS[ip]
        D = D_meV * 1e-3
        tag = f"P{ip}_n{n:.2e}_D{D_meV:g}meV".replace("+", "")
        title = f"n = {n:.2e} cm$^{{-2}}$, D = {D_meV:g} meV"
        print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
        results, npz = {}, {}

        for ref in REFERENCES:
            t0 = time.time()
            model = build_model(D, ref, KX, KY, kernels)
            best, runs = solve_point(model, n, seeds)
            if best is None:
                print(f"  [{ref:7s}] no converged run ({len(runs)} starts)  [{time.time()-t0:.0f} s]")
                summary.append(dict(point=ip, n=n, D_meV=D_meV, reference=ref, converged=False))
                continue
            r, label = best
            bands = effective_bands(model, r["Sigma"], r["SzH"])
            mu_cnp, lo, hi = find_cnp(bands, model)
            phase, _ = count_degenerate_flavors(r["n_flavs"], phase_idx, threshold=THRESHOLD, rtol=PHASE_RTOL)
            n_check = total_density(bands, r["mu"], model)
            S0c, Szc = [], []
            for a in range(4):
                S0, _, _, Sz = pauli_components(r["Sigma"][a])
                S0c.append(S0[M, M]); Szc.append(Sz[M, M])
            E_runs = np.array([e for _, e, ok in runs if ok])
            n_conv, n_dist = len(E_runs), len(np.unique(np.round(E_runs / abs(E_runs.min()), 5)))

            print(f"  [{ref:7s}] phase {phase:5s} | n_α [1e12] = " + np.array2string(r["n_flavs"] / 1e12, precision=4, floatmode="fixed")
                  + f" | start {label}, {r['n_iter']} it, conv {n_conv}/{len(runs)}, distinct E: {n_dist}")
            print(f"            mu = {r['mu']*1e3:+9.3f} meV | CNP = {mu_cnp*1e3:+9.3f} meV"
                  f" | ∆n = {r['delta_n']:.4e} cm^-2"
                  f" | E = {r['energy']*1e3:.5f} meV/a^2"
                  f" | SzH = {r['SzH']*1e3:+.3f} meV  [{time.time()-t0:.0f} s]")
            print("            Sigma_0(0) [meV] = " + np.array2string(np.array(S0c) * 1e3, precision=3, floatmode="fixed")
                  + " | Sigma_z^F(0) [meV] = " + np.array2string(np.array(Szc) * 1e3, precision=3, floatmode="fixed"))

            results[ref] = dict(bands=bands, mu=r["mu"], mu_cnp=mu_cnp, cnp_lo=lo, cnp_hi=hi, n_flavs=r["n_flavs"],
                                phase=phase, converged=r["converged"], Sigma=r["Sigma"])
            npz.update({f"{ref}_Sigma": r["Sigma"], f"{ref}_SzH": r["SzH"], f"{ref}_n_flavs": r["n_flavs"],
                        f"{ref}_mu": r["mu"], f"{ref}_mu_cnp": mu_cnp, f"{ref}_cnp_window": [lo, hi],
                        f"{ref}_energy": r["energy"], f"{ref}_phase": phase})
            summary.append(dict(point=ip, n=n, D_meV=D_meV, reference=ref, converged=bool(r["converged"]), phase=phase,
                                n_flavs=[float(x) for x in r["n_flavs"]], mu=float(r["mu"]), mu_cnp=float(mu_cnp),
                                cnp_window=[float(lo), float(hi)], SzH=float(r["SzH"]), Sigma0_k0=[float(x) for x in S0c],
                                SigmaZ_k0=[float(x) for x in Szc], energy=float(r["energy"]), winner=label,
                                n_conv=n_conv, n_runs=len(runs)))

        np.savez_compressed(data_dir / f"{tag}.npz", n=n, D=D, dk=dk, k_lim=K_LIM, N=N, **npz)
        plot_bands(tag, title, results, KX, fig_dir)
        plot_sigma(tag, title, results, KX, fig_dir)

    with open(data_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nSaved figures to {fig_dir}\nSaved data to {data_dir}")
    print("NOTE: energies are only comparable between runs with the same reference.")


if __name__ == "__main__":
    main()