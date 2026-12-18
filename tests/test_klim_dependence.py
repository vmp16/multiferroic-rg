"""
Dependence of the HF ground state on the box size K_LIM at fixed (n, D).
  mode "N"  : K_LIM varies, number of mesh points fixed  (dk = 2 K_LIM / (N-1) changes)
  mode "dk" : K_LIM varies, mesh spacing fixed           (N changes)
Per K_LIM: lowest-energy converged SCF among the symmetric start and N_SEEDS random seeds (same seeds for all).
Checked: mu, E_HF, and the bands E - mu along kx (ky = 0).
"""
import numpy as np
import matplotlib.pyplot as plt

import model.config as config
from model.analysis import (
    get_kmesh, build_hf_eig_model, random_seed_densities, solve_scf_hf_eig, count_degenerate_flavors,
)

# ======================================================
#                     PARAMETERS
# ======================================================
n_target = -3.0e12          # total carrier density [cm^-2]
D = 0.010                   # displacement field [eV]

K_LIMS = (0.15, 0.20, 0.25, 0.30, 0.35)
N_FIXED = 201               # mode "N":  points per side
DK_FIXED = 2e-3             # mode "dk": mesh spacing [1/a]

TOLERANCE, MAX_ITER, MIXING = 1e-6, 500, 0.4
N_SEEDS, AMPLITUDE, RNG_SEED = 3, 1.0, 2024
E_WINDOW = 80               # meV
K_COMPARE = 0.12            # bands are compared for |kx| < K_COMPARE [1/a] and |E - mu| < E_WINDOW

FLAVORS = ("K up", "K' up", "K down", "K' down")
PHASES = {p: i for i, p in enumerate(config.PHASE_ORDER)}


def solve_point(K_LIM, N_PTS):
    N_PTS = N_PTS + (N_PTS % 2 == 0)                       # odd: the mesh contains k = 0
    KX, KY = get_kmesh(K_LIM, N_PTS)
    model = build_hf_eig_model(D, KX, KY, config)
    rng = np.random.default_rng(RNG_SEED)
    starts = [None] + [random_seed_densities(n_target, amplitude=AMPLITUDE, rng=rng) for _ in range(N_SEEDS)]

    best = None
    for seed in starts:
        res = solve_scf_hf_eig(model, n_target, n_flavs_init=seed, max_iter=MAX_ITER,
                               tolerance=TOLERANCE, mixing=MIXING, verbose=False)
        if res is not None and res["converged"] and (best is None or res["energy"] < best["energy"]):
            best = res
    if best is None:
        return None

    S = best["Sigma"]
    h0 = model["h0"] + 0.5 * (S[:, 0, 0] + S[:, 1, 1]).real
    De = model["Delta"][:, None, None] + 0.5 * (S[:, 0, 0] - S[:, 1, 1]).real + best["SzH"]
    Xe = model["X"] + S[:, 0, 1]
    iy = np.argmin(np.abs(KY[:, 0]))
    bands = np.array([s.get_energy(KX, KY, h0=h0[f], Delta=De[f], X=Xe[f])
                      for f, s in enumerate(model["systems"])])[:, :, iy, :]     # (flavor, band, kx)

    return dict(K_LIM=K_LIM, N=N_PTS, dk=model["dk"], mu=best["mu"], E=best["energy"], n_flavs=best["n_flavs"],
                phase=count_degenerate_flavors(best["n_flavs"], PHASES, threshold=1e6, rtol=1e-3)[0],
                kx=KX[iy], bands=(bands - best["mu"]) * 1e3)                      # E - mu in meV


results = {}
for mode in ("N", "dk"):
    results[mode] = []
    for K_LIM in K_LIMS:
        N_PTS = N_FIXED if mode == "N" else 2 * int(round(K_LIM / DK_FIXED)) + 1
        r = solve_point(K_LIM, N_PTS)
        results[mode].append(r)
        print(f"[{mode:2s}] K_LIM = {K_LIM:.2f}  N = {r['N']:3d}  dk = {r['dk']:.2e}  phase {r['phase']:>3s}  "
              f"mu = {r['mu']*1e3:9.3f} meV  E = {r['E']:.6e} eV/a^2  "
              f"n_f/1e12 = {np.round(r['n_flavs']/1e12, 3)}", flush=True)

# ======================================================
#            BAND COMPARISON (reference: largest K_LIM)
# ======================================================
print(f"\nmax |Delta(E - mu)| w.r.t. K_LIM = {K_LIMS[-1]}, for |kx| < {K_COMPARE} and |E - mu| < {E_WINDOW} meV [meV]")
print("(each flavor is matched to the reference flavor, or its kx mirror, that agrees best: the degenerate")
print(" solutions differ only by which equivalent flavor is empty, and valleys K, K' are kx mirrors)")


def band_error(r, f, ref, g, mirror, kc):
    err = 0.0
    for b in range(2):
        e_ref = np.interp(kc, ref["kx"], ref["bands"][g, b])
        e_r = np.interp(-kc if mirror else kc, r["kx"], r["bands"][f, b])
        m = np.abs(e_ref) < E_WINDOW
        err = max(err, np.abs(e_r - e_ref)[m].max()) if m.any() else err
    return err


for mode in results:
    ref = results[mode][-1]
    kc = ref["kx"][np.abs(ref["kx"]) < K_COMPARE]
    for r in results[mode][:-1]:
        err = max(min(band_error(r, f, ref, g, mir, kc) for g in range(4) for mir in (False, True)) for f in range(4))
        print(f"  [{mode:2s}] K_LIM = {r['K_LIM']:.2f}: {err:.3f}")

# ======================================================
#                       PLOTS
# ======================================================
labels = {"N": f"fixed N = {N_FIXED}", "dk": f"fixed dk = {DK_FIXED:g}"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for mode, mk in (("N", "o-"), ("dk", "s--")):
    K = [r["K_LIM"] for r in results[mode]]
    axs[0].plot(K, [r["mu"] * 1e3 for r in results[mode]], mk, label=labels[mode])
    axs[1].plot(K, [r["E"] for r in results[mode]], mk, label=labels[mode])
axs[0].set_ylabel(r"$\mu$ [meV]"); axs[1].set_ylabel(r"$E_{HF}$ [eV/a$^2$]")
for ax in axs:
    ax.set_xlabel("K_LIM [1/a]"); ax.legend()
fig.suptitle(f"n = {n_target:.1e} cm$^{{-2}}$, D = {D*1e3:.0f} meV")

colors = plt.cm.viridis(np.linspace(0, 0.9, len(K_LIMS)))
for mode in results:
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, constrained_layout=True)
    for f, ax in enumerate(axs.ravel()):
        for r, c in zip(results[mode], colors):
            for b in range(2):
                ax.plot(r["kx"], r["bands"][f, b], color=c, lw=1.2, label=f"K_LIM = {r['K_LIM']:.2f}" if b == 0 else None)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_title(FLAVORS[f])
    axs[0, 0].set_xlim(-0.2, 0.2); axs[0, 0].set_ylim(-E_WINDOW, E_WINDOW); axs[0, 0].legend(fontsize=8)
    for ax in axs[-1]: ax.set_xlabel(r"$k_x$ [1/a]  ($k_y = 0$)")
    for ax in axs[:, 0]: ax.set_ylabel(r"$E - \mu$ [meV]")
    fig.suptitle(f"Bands vs K_LIM, {labels[mode]}")
plt.show()