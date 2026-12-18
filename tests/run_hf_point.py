"""
Hartree-Fock ground state at one (n, D) point: several SCF starts, the lowest-energy converged one wins.
"""
import numpy as np
import matplotlib.pyplot as plt
import time

import model.config as config
from model.analysis import (
    get_kmesh,
    build_hf_eig_model,
    random_seed_densities,
    solve_scf_hf_eig,
    pauli_components,
    count_degenerate_flavors,
)

# ======================================================
#                     PARAMETERS
# ======================================================
n_target = -0.0e12          # total carrier density [cm^-2]
D = 0.001                   # displacement field [eV]

K_LIM = 0.25                # half-side of the k-mesh [1/a]
DK = 1.0e-3                 # mesh spacing [1/a]

TOLERANCE = 1e-6            # [eV] on max|Sigma_new - Sigma_in|
MAX_ITER = 300
MIXING = 0.5

N_SEEDS = 3                 # random starts, besides the symmetric one
AMPLITUDE = 1.0             # relative deviation of the seed densities from n_target/4
RNG_SEED = 2024

THRESHOLD = 1e7             # |n_f| above this counts as occupied [cm^-2]
PHASE_RTOL = 1e-2
E_WINDOW = 40               # plotted energy range around mu [meV]

FLAVORS = ("K up", "K' up", "K down", "K' down")

# ======================================================
#                        MODEL
# ======================================================
N_PTS = 2 * int(round(K_LIM / DK))      # odd contains k = 0, even doesn't
KX, KY = get_kmesh(K_LIM, N_PTS)
model = build_hf_eig_model(D, KX, KY, config)

ix = np.argmin(np.abs(KX[0, :]))              # column kx = 0
iy = np.argmin(np.abs(KY[:, 0]))              # row    ky = 0

# ======================================================
#                    SCF, ALL STARTS
# ======================================================
rng = np.random.default_rng(RNG_SEED)
starts = [None] + [random_seed_densities(n_target, amplitude=AMPLITUDE, rng=rng) for _ in range(N_SEEDS)]

print(f"n = {n_target:.3e} cm^-2,  D = {D*1e3:.2f} meV,  mesh {N_PTS}x{N_PTS}, K_LIM = {K_LIM}\n")

best = None
for i, seed in enumerate(starts):
    t0 = time.time()

    res = solve_scf_hf_eig(
        model,
        n_target,
        n_flavs_init=seed,
        max_iter=MAX_ITER,
        tolerance=TOLERANCE,
        mixing=MIXING,
        verbose=False
    )
    t1 = time.time()

    label = "symmetric" if seed is None else f"random {i}"
    # If SCF didn't converge:
    if res is None:
        print(f"  {label:10s}: failed")
        continue
    # If SCF converged:
    print(f"  {label:10s}: converged = {res['converged']!s:5}"
          f"iterations = {res['n_iter']:3d}  "
          f"E = {res['energy']:.9e} eV/a^2"
          f"  t = {t1-t0:.3} s")
    # Take the best realization:
    if res["converged"] and (best is None or res["energy"] < best["energy"]):
        best = res

if best is None:
    raise SystemExit("No start converged: increase MAX_ITER or lower MIXING.")

# ======================================================
#                       RESULTS
# ======================================================
phase, _ = count_degenerate_flavors(
    best["n_flavs"], {p: i for i, p in enumerate(config.PHASE_ORDER)},
    threshold=THRESHOLD, rtol=PHASE_RTOL)

print("\n===== GROUND STATE =====")
print(f"Phase            : {phase}")
print(f"HF energy        : {best['energy']:.9e} eV/a^2 = "
      f"{best['energy'] * config.unit_cell_to_cm2:.9e} eV/cm^2")
print(f"mu               : {best['mu']*1e3:.3f} meV")
print(f"Total density    : {best['n_flavs'].sum():.4e} cm^-2")
print(f"Hartree Sigma_z  : {best['SzH']*1e3:.3f} meV (same for all flavors)")

print("\nFlavor densities and Fock self-energy at k = 0 [meV]:")
print(f"{'flavor':8s} {'n [cm^-2]':>12s} {'S_0':>9s} {'S_x':>9s} {'S_y':>9s} {'S_z':>9s}")
for f, name in enumerate(FLAVORS):
    comps = [c[iy, ix] * 1e3 for c in pauli_components(best["Sigma"][f])]
    print(f"{name:8s} {best['n_flavs'][f]:12.4e} " + " ".join(f"{c:9.3f}" for c in comps))

# ======================================================
#               BANDS OF THE GROUND STATE
# ======================================================
S = best["Sigma"]
h0_eff = model["h0"] + 0.5 * (S[:, 0, 0] + S[:, 1, 1]).real
Delta_eff = model["Delta"][:, None, None] + 0.5 * (S[:, 0, 0] - S[:, 1, 1]).real + best["SzH"]
X_eff = model["X"] + S[:, 0, 1]

# Flavor indices: 0 = K up, 1 = K' up, 2 = K down, 3 = K' down
VALLEYS = {"K": (0, 2), "K'": (1, 3)}             # (spin up, spin down) flavor of each valley
SPIN_COLORS = ("red", "blue")
SPIN_LS = ("-", "--")

bands_eff = [syst.get_energy(KX, KY, h0=h0_eff[f], Delta=Delta_eff[f], X=X_eff[f])
             for f, syst in enumerate(model["systems"])]


def plot_bands_along(axis):
    """axis = 'x': bands along kx (ky = 0);  axis = 'y': bands along ky (kx = 0)."""
    k = KX[iy] if axis == "x" else KY[:, ix]
    fig, axs = plt.subplots(1, 2, figsize=(7, 4), sharex=True, sharey=True, constrained_layout=True)
    for ax, (valley, flavs) in zip(axs, VALLEYS.items()):
        for f, ls, color, spin in zip(flavs, SPIN_LS, SPIN_COLORS, ("up", "down")):
            for E in bands_eff[f]:
                cut = E[iy] if axis == "x" else E[:, ix]
                line, = ax.plot(k, (cut - best["mu"]) * 1e3, ls=ls, color=color, lw=1.5)
            line.set_label(f"spin {spin}  (n = {best['n_flavs'][f]:.2e} cm$^{{-2}}$)")
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_title(f"valley {valley}")
        ax.set_xlabel(rf"$k_{axis}$ [1/a]  ($k_{'y' if axis == 'x' else 'x'} = 0$)")
        ax.set_xlim(-0.16, 0.16)
        ax.set_xticks([-0.1, 0.0, 0.1])
        ax.legend(loc="lower center", fontsize=8)
    axs[0].set_ylim(-E_WINDOW, E_WINDOW)
    axs[0].set_ylabel(r"$E - \mu$ [meV]")
    fig.suptitle(f"n = {n_target:.2e} cm$^{{-2}}$,  D = {D*1e3:.1f} meV,  phase {phase}")


plot_bands_along("x")
plot_bands_along("y")


def plot_fermi_surface():
    """Contours E_b(k) = mu of both bands, valley by valley; red = spin up, blue = spin down."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True, constrained_layout=True)
    for ax, (valley, flavs) in zip(axs, VALLEYS.items()):
        handles = []
        for f, ls, color, spin in zip(flavs, SPIN_LS, SPIN_COLORS, ("up", "down")):
            for E in bands_eff[f]:
                if E.min() < best["mu"] < E.max():              # avoids the empty-contour warning
                    ax.contour(KX, KY, E, levels=[best["mu"]], colors=color, linestyle=ls, linewidths=1.5, linestyles="solid")
            handles.append(plt.Line2D([], [], linestyle=ls, color=color, label=f"spin {spin}  (n = {best['n_flavs'][f]:.2e} cm$^{{-2}}$)"))
        ax.set_aspect("equal")
        ax.set_title(f"valley {valley}")
        ax.set_xlabel(r"$k_x$ [1/a]")
        ax.legend(handles=handles, loc="upper right", fontsize=8)
    axs[0].set_ylabel(r"$k_y$ [1/a]")
    fig.suptitle(f"Fermi surface:  n = {n_target:.2e} cm$^{{-2}}$,  D = {D*1e3:.1f} meV,  phase {phase}")


plot_fermi_surface()
plt.show()