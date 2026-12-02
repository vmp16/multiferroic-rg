"""
test_hf_components.py
=====================
Effect of the subtracted reference density matrix ("none" | "half" | "cnp" | "valence") on EACH component of the
Hartree-Fock self-energy, at ONE (n, D) point.

For every HF component the SCF is made self-consistent in that component ALONE (the others are zero at every
iteration), once per reference:

    hartree     : Sigma_z^H                                       (opposes layer polarization)
    fock_intra  : Fock, layer-diagonal  -> Sigma_0^F, Sigma_z^F   (favours layer polarization)
    fock_inter  : Fock, layer-off-diagonal -> Sigma_12^F          (renormalizes X(k), i.e. the kinetic term)
    all         : full HF (check; the pieces are not additive)

Fock matrix: direct summation Sigma(p) = -int d^2k/(2pi)^2 V(|p-k|) rho(k) (same result as
get_fock_self_energy_direct, but the kernel V is tabulated once on the offsets (m-n)*dk and each p is a windowed
dot product, ~10x faster). FOCK_METHOD = "fft" uses the FFT convolution instead.

Each (component, reference) is solved from the symmetric start plus N_SEEDS random starts that break the flavor
symmetry (Sigma_0, Sigma_z shifts per flavor); the lowest-energy converged run wins. The SAME seeds are used for
every reference. Energies are only comparable between runs with the same reference.

Output (FIGURES_DIR / "components_test", DATA_DIR / "components_test"):
    bands_<component>.png : 2 x 2 panels (one per reference): bands of the converged effective Hamiltonian,
                            4 flavors, along k_y = 0; bare bands in grey, SCF mu dashed.
    sigma_<component>.png : Sigma_0(k) - Sigma_0(0), Sigma_z(k) (Fock + Hartree), |Sigma_12|(k) of the most
                            occupied flavor, one curve per reference.
    <component>.npz, summary.json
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
    get_kmesh, build_coulomb_kernels_fft, build_hf_model,
    pauli_components, count_degenerate_flavors,
    get_bands_from_arrays, get_flavor_density_from_bands, density_matrix_from_arrays,
    coulomb_kernels, get_fock_self_energy_fft, get_hartree_sigma_z, hf_energy,
)

# ===================================================
#                    PARAMETERS
# ===================================================
N_TARGET, D_MEV = -1.75e12, 0.0                      # point (n [cm^-2], D [meV])
REFERENCES = ["none", "half", "cnp", "valence"]
COMPONENTS = {                                      # name -> (hartree, fock_intra, fock_inter)
    "hartree":    (True,  False, False),
    "fock_intra": (False, True,  False),
    "fock_inter": (False, False, True),
    "all":        (True,  True,  True),
}

K_LIM, DK = 0.25, 1e-3                              # k-mesh, N = 2*round(K_LIM/DK) + 1 (k = 0 on the mesh)
FOCK_METHOD = "fft"                              # "direct" | "fft"
N_SEEDS = 3                                         # random starts per (component, reference)
AMPLITUDES = (3e-3, 1e-2, 3e-2)                     # seed amplitudes [eV], cycled
SEED0 = 1000

TOLERANCE, MAX_ITER, MIXING = 1e-6, 400, 0.4
MU_MIN, MU_MAX = -0.25, 0.25
THRESHOLD, PHASE_RTOL = 1e6, 1e-3

K_PLOT = 0.12                                       # [1/a] half-width of the k-axis in the plots
Y_WINDOW = 0.05                                     # [eV] half-height of the band plots around mu

FLAVOR_LABELS = ["K↑", "K'↑", "K↓", "K'↓"]
REF_COLORS = {"none": "C3", "half": "C1", "cnp": "C0", "valence": "C2"}

if not hasattr(config, "d_layers"):                 # missing in the config.py snapshot
    config.d_layers = 3.35 / config.a
    print(f"[warning] config.d_layers not defined; using 3.35 A / a = {config.d_layers:.4f}")


# ===================================================
#                 FOCK (DIRECT, TABULATED)
# ===================================================
def build_direct_tables(N, dk, e2_over_eps, d):
    """Vs, Vd on all offsets (m-n)*dk, flipped so that the window for p = (i, j) is a plain slice."""
    q1d = np.arange(-(N - 1), N) * dk
    QX, QY = np.meshgrid(q1d, q1d)
    Vs, Vd = coulomb_kernels(np.hypot(QX, QY), dk, e2_over_eps, d)
    return Vs[::-1, ::-1].copy(), Vd[::-1, ::-1].copy()


def fock_direct(rho, tables, dk):
    """Sigma_F(p) = -pref * sum_k V(|p-k|) rho(k) for every p on the mesh. rho: (2, 2, N, N)."""
    Vs_f, Vd_f = tables
    N = rho.shape[-1]
    pref = dk ** 2 / (2 * np.pi) ** 2
    R = np.stack([rho[0, 0].real, rho[1, 1].real])
    r12 = rho[0, 1]
    S = np.empty((2, 2, N, N), dtype=complex)
    for i in range(N):
        si = slice(N - 1 - i, 2 * N - 1 - i)
        for j in range(N):
            sl = (si, slice(N - 1 - j, 2 * N - 1 - j))
            d = np.einsum("ab,cab->c", Vs_f[sl], R)
            S[0, 0, i, j], S[1, 1, i, j] = d
            S[0, 1, i, j] = np.sum(Vd_f[sl] * r12)
    S *= -pref
    S[1, 0] = np.conj(S[0, 1])
    return S


# ===================================================
#                      HELPERS
# ===================================================
def build_model(D, reference, KX, KY, kernels):
    """build_hf_model, with 'none' (nothing subtracted) added on top without touching the package."""
    if reference == "none":
        m = build_hf_model(D, KX, KY, config, reference="half", kernels=kernels)
        m["ref_mode"], m["Delta_ref"] = "none", np.zeros(m["n_flavors"])
        return m
    return build_hf_model(D, KX, KY, config, reference=reference, kernels=kernels)


def effective_bands(model, Sigma, SzH):
    S0 = 0.5 * (Sigma[:, 0, 0] + Sigma[:, 1, 1]).real
    Sz = 0.5 * (Sigma[:, 0, 0] - Sigma[:, 1, 1]).real
    h0e, De, Xe = model["h0"] + S0, model["Delta"][:, None, None] + Sz + SzH, model["X"] + Sigma[:, 0, 1]
    return [get_bands_from_arrays(h0e[a], De[a], Xe[a]) for a in range(model["n_flavors"])]


def solve_scf(model, n_target, comps, tables, Sigma_seed=None, SzH_seed=0.0):
    """SCF self-consistent only in the active components (hartree, fock_intra, fock_inter). None if mu is not bracketed."""
    hartree, intra, inter = comps
    n_f, N = model["n_flavors"], model["N"]
    T, conv, pref, dk = model["T_eff"], model["unit_cell_to_cm2"], model["prefactor"], model["dk"]
    ks_fft, kd_fft, L = model["kernels"]

    def mask(S):                                    # keep only the active Fock entries
        out = np.zeros_like(S)
        if intra:
            out[:, 0, 0], out[:, 1, 1] = S[:, 0, 0], S[:, 1, 1]
        if inter:
            out[:, 0, 1], out[:, 1, 0] = S[:, 0, 1], S[:, 1, 0]
        return out

    Sigma = np.zeros((n_f, 2, 2, N, N), dtype=complex) if Sigma_seed is None else mask(Sigma_seed)
    SzH = float(SzH_seed) if hartree else 0.0
    converged, history = False, []

    for it in range(MAX_ITER):
        # Update bands with the self-energy
        bands = effective_bands(model, Sigma, SzH)

        # Get the Fermi level mu
        resid = lambda mu: sum(get_flavor_density_from_bands(b, mu, T, pref, conv) for b in bands) - n_target
        try:
            mu = brentq(resid, MU_MIN, MU_MAX, xtol=1e-10)
        except ValueError:
            return None

        # Extract ∑^F components
        S0 = 0.5 * (Sigma[:, 0, 0] + Sigma[:, 1, 1]).real
        Sz = 0.5 * (Sigma[:, 0, 0] - Sigma[:, 1, 1]).real
        # Update hamiltonian and rebuild rho
        h0e, De, Xe = model["h0"] + S0, model["Delta"][:, None, None] + Sz + SzH, model["X"] + Sigma[:, 0, 1]
        rhos = [density_matrix_from_arrays(h0e[a], De[a], Xe[a], mu, T, reference=model["ref_mode"],
                                           Delta_ref=model["Delta_ref"][a], X_ref=model["X"][a]) for a in range(n_f)]
        # Update ∑ matrix
        Sigma_new = np.zeros_like(Sigma)
        if intra or inter:
            F = np.empty_like(Sigma)
            for a in range(n_f):
                F[a] = (fock_direct(rhos[a], tables, dk) if FOCK_METHOD == "direct"
                        else get_fock_self_energy_fft(rhos[a], ks_fft, kd_fft, L, dk))
            Sigma_new = mask(F)
        SzH_new = get_hartree_sigma_z(rhos, dk, model["e2_over_eps"], model["d_layers"]) if hartree else 0.0

        # Evaluate convergence
        res = max(np.max(np.abs(Sigma_new - Sigma)), abs(SzH_new - SzH))
        history.append(res)
        if res < TOLERANCE:
            converged = True
            break
        Sigma = (1 - MIXING) * Sigma + MIXING * Sigma_new
        SzH = (1 - MIXING) * SzH + MIXING * SzH_new

    n_flavs = np.array([get_flavor_density_from_bands(b, mu, T, pref, conv) for b in bands])
    dn = conv * pref * sum(np.sum((r[0, 0] - r[1, 1]).real) for r in rhos)     # n_top - n_bottom [cm^-2]
    return dict(Sigma=Sigma_new, SzH=SzH_new, mu=mu, n_flavs=n_flavs, delta_n=dn, converged=converged,
                n_iter=len(history), energy=hf_energy(model, rhos, Sigma_new, SzH_new))


def make_seeds(n_f, N):
    """Start 0: symmetric. Starts 1..N_SEEDS: random Sigma_0 and Sigma_z shifts per flavor (same for all runs)."""
    out = [("sym", None, 0.0)]                # add to include the symmetric start: ("sym", None, 0.0)
    for i in range(N_SEEDS):
        rng = np.random.default_rng(SEED0 + i)
        amp = AMPLITUDES[i % len(AMPLITUDES)]
        s0, sz = amp * rng.uniform(-1, 1, n_f), amp * rng.uniform(-1, 1, n_f)
        S = np.zeros((n_f, 2, 2, N, N), dtype=complex)
        for a in range(n_f):
            S[a, 0, 0], S[a, 1, 1] = s0[a] + sz[a], s0[a] - sz[a]
        out.append((f"rand{i}", S, float(sz.sum() * 0.25)))
    return out


# ===================================================
#                       PLOTS
# ===================================================
def plot_bands(comp, title, results, bare_bands, bare_mu, kx, outdir):
    c = len(kx) // 2
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    styles = [("C0", "-", 2.2), ("C1", "--", 1.8), ("C2", "-.", 1.4), ("C4", ":", 1.6)]
    for ax, ref in zip(axes.ravel(), REFERENCES):
        # Uncomment to include non-interacting bands
        # for bnd in bare_bands:
        #     for E in bnd:
        #         ax.plot(kx, E[c] * 1e3, color="0.6", lw=0.8, zorder=0)
        R = results.get(ref)
        if R is None:
            ax.set_title(f"{ref}: no converged solution", fontsize=10)
            continue
        for a, bnd in enumerate(R["bands"]):
            col, ls, lw = styles[a]
            for i, E in enumerate(bnd):
                ax.plot(kx, E[c] * 1e3, color=col, ls=ls, lw=lw, label=FLAVOR_LABELS[a] if i == 0 else None)
        mu = R["mu"] * 1e3
        ax.axhline(mu, color="k", ls="--", lw=1.0, label=f"μ = {mu:.2f} meV")
        ax.set_ylim(mu - Y_WINDOW * 1e3, mu + Y_WINDOW * 1e3)
        ax.set_xlim(-K_PLOT, K_PLOT)
        n12 = np.asarray(R["n_flavs"]) / 1e12
        ax.set_title(f"ref = {ref} | phase {R['phase']} | n_α = " + ", ".join(f"{x:+.2f}" for x in n12)
                     + " ×1e12" + ("" if R["converged"] else " (NOT conv.)"), fontsize=9)
        ax.set_xlabel(r"$k_x$ [1/a]  ($k_y=0$)")
        ax.set_ylabel("E [meV]")
        ax.legend(fontsize=7, ncol=3, loc="upper center", framealpha=0.85)
    fig.suptitle(f"{comp} only — {title}   (grey: bare bands)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / f"bands_{comp}_n{N_TARGET:.2e}_D{D_MEV:g}meV.png", dpi=150)
    plt.close(fig)


def plot_sigma(comp, title, results, kx, outdir):
    c = len(kx) // 2
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ref in REFERENCES:
        R = results.get(ref)
        if R is None:
            continue
        a = int(np.argmax(np.abs(R["n_flavs"])))
        S0, _, _, Sz = pauli_components(R["Sigma"][a])
        kw = dict(color=REF_COLORS[ref], label=ref)
        axes[0].plot(kx, (S0[c] - S0[c, c]) * 1e3, **kw)
        axes[1].plot(kx, (Sz[c] + R["SzH"]) * 1e3, **kw)
        axes[2].plot(kx, np.abs(R["Sigma"][a][0, 1])[c] * 1e3, **kw)
    for ax, t in zip(axes, [r"$\Sigma_0(k)-\Sigma_0(0)$", r"$\Sigma_z^F(k)+\Sigma_z^H$", r"$|\Sigma_{12}(k)|$"]):
        ax.set_title(t)
        ax.set_xlabel(r"$k_x$ [1/a]")
        ax.set_ylabel("meV")
        ax.set_xlim(-K_PLOT, K_PLOT)
    axes[0].legend()
    fig.suptitle(f"{comp} only — {title}  (most occupied flavor)", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"sigma_{comp}_n{N_TARGET:.2e}_D{D_MEV:g}meV.png", dpi=150)
    plt.close(fig)


# ===================================================
#                        MAIN
# ===================================================
def main():
    D = D_MEV * 1e-3
    M = int(round(K_LIM / DK))
    N = 2 * M + 1
    KX, KY = get_kmesh(K_LIM, N)
    dk = KX[0, 1] - KX[0, 0]
    kernels = build_coulomb_kernels_fft(N, dk, config.e2_over_eps, config.d_layers)
    tables = build_direct_tables(N, dk, config.e2_over_eps, config.d_layers)
    phase_idx = {l: i for i, l in enumerate(config.PHASE_ORDER)}
    kx = KX[0]
    title = f"n = {N_TARGET:.2e} cm$^{{-2}}$, D = {D_MEV:g} meV"

    fig_dir, data_dir = config.FIGURES_DIR / "components_test", config.DATA_DIR / "components_test"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    models = {ref: build_model(D, ref, KX, KY, kernels) for ref in REFERENCES}
    n_f = models[REFERENCES[0]]["n_flavors"]
    seeds = make_seeds(n_f, N)

    # bare bands (reference-independent: n is counted from the bands)
    m0 = models[REFERENCES[0]]
    zero = np.zeros((n_f, 2, 2, N, N), dtype=complex)
    bare_bands = effective_bands(m0, zero, 0.0)
    bare_mu = brentq(lambda mu: sum(get_flavor_density_from_bands(b, mu, m0["T_eff"], m0["prefactor"], m0["unit_cell_to_cm2"])
                                    for b in bare_bands) - N_TARGET, MU_MIN, MU_MAX, xtol=1e-10)

    print(f"{title.replace('$','')} | mesh N = {N}, dk = {dk:.2e}, Fock = {FOCK_METHOD}, starts = {len(seeds)}")
    summary = []
    for comp, comps in COMPONENTS.items():
        print("\n" + "=" * 80 + f"\n component: {comp}\n" + "=" * 80)
        results, npz = {}, {}
        for ref in REFERENCES:
            t0 = time.time()
            best, runs = None, []
            for label, S_seed, szh_seed in seeds:
                r = solve_scf(models[ref], N_TARGET, comps, tables, Sigma_seed=S_seed, SzH_seed=szh_seed)
                ok = r is not None and r["converged"]
                runs.append(ok)
                if ok and (best is None or r["energy"] < best[0]["energy"]):
                    best = (r, label)
            if best is None:
                print(f"  [{ref:7s}] no converged run ({len(runs)} starts) [{time.time()-t0:.0f} s]")
                continue
            r, label = best
            phase, _ = count_degenerate_flavors(r["n_flavs"], phase_idx, threshold=THRESHOLD, rtol=PHASE_RTOL)
            S0, _, _, Sz = zip(*[pauli_components(r["Sigma"][a]) for a in range(n_f)])
            S0c = np.array([s[M, M] for s in S0]) * 1e3
            Szc = np.array([s[M, M] for s in Sz]) * 1e3
            S12c = np.array([abs(r["Sigma"][a, 0, 1, M, M]) for a in range(n_f)]) * 1e3
            print(f"  [{ref:7s}] phase {phase:5s} | n_a [1e12] = " + np.array2string(r["n_flavs"] / 1e12, precision=3, floatmode="fixed")
                  + f" | dn/|n| = {r['delta_n']/abs(N_TARGET):+.3f} | start {label}, {r['n_iter']} it, conv {sum(runs)}/{len(runs)}"
                  f" [{time.time()-t0:.0f} s]")
            print(f"            mu = {r['mu']*1e3:+8.3f} meV | SzH = {r['SzH']*1e3:+7.3f} | S0F(0) = "
                  + np.array2string(S0c, precision=2, floatmode="fixed") + " | SzF(0) = "
                  + np.array2string(Szc, precision=2, floatmode="fixed") + " | |S12F(0)| = "
                  + np.array2string(S12c, precision=2, floatmode="fixed") + "  [meV]")
            results[ref] = dict(bands=effective_bands(models[ref], r["Sigma"], r["SzH"]), mu=r["mu"], n_flavs=r["n_flavs"],
                                phase=phase, converged=r["converged"], Sigma=r["Sigma"], SzH=r["SzH"])
            npz.update({f"{ref}_Sigma": r["Sigma"], f"{ref}_SzH": r["SzH"], f"{ref}_n_flavs": r["n_flavs"],
                        f"{ref}_mu": r["mu"], f"{ref}_delta_n": r["delta_n"], f"{ref}_energy": r["energy"]})
            summary.append(dict(component=comp, reference=ref, phase=phase, n_flavs=[float(x) for x in r["n_flavs"]],
                                delta_n=float(r["delta_n"]), mu=float(r["mu"]), SzH=float(r["SzH"]),
                                S0F_k0=S0c.tolist(), SzF_k0=Szc.tolist(), S12F_k0=S12c.tolist(),
                                energy=float(r["energy"]), winner=label, n_iter=int(r["n_iter"])))
        np.savez_compressed(data_dir / f"{comp}.npz", n=N_TARGET, D=D, dk=dk, k_lim=K_LIM, N=N, **npz)
        plot_bands(comp, title, results, bare_bands, bare_mu, kx, fig_dir)
        plot_sigma(comp, title, results, kx, fig_dir)

    with open(data_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nSaved figures to {fig_dir}\nSaved data to {data_dir}")
    print("NOTE: energies are only comparable between runs with the same reference.")


if __name__ == "__main__":
    main()