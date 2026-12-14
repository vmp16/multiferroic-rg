"""
Hartree-Fock ground state at one (n, D) point: several SCF starts, the lowest-energy converged one wins.
"""
import numpy as np
import matplotlib.pyplot as plt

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
n_target = -1.0e12          # total carrier density [cm^-2]
D = 0.005                   # displacement field [eV]

K_LIM = 0.25                # half-side of the k-mesh [1/a]
DK = 2e-3                   # mesh spacing [1/a]

TOLERANCE = 1e-5            # [eV] on max|Sigma_new - Sigma_in|
MAX_ITER = 300
MIXING = 0.6

N_SEEDS = 5                 # random starts, besides the symmetric one
AMPLITUDE = 1.0             # relative deviation of the seed densities from n_target/4
RNG_SEED = 2024

THRESHOLD = 1e6             # |n_f| above this counts as occupied [cm^-2]
PHASE_RTOL = 1e-3
E_WINDOW = 50               # plotted energy range around mu [meV]

FLAVORS = ("K up", "K' up", "K down", "K' down")

# ======================================================
#                        MODEL
# ======================================================
N_PTS = 2 * int(round(K_LIM / DK)) # + 1        # odd, so that the mesh contains k = 0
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
    res = solve_scf_hf_eig(model, n_target, n_flavs_init=seed, max_iter=MAX_ITER,
                           tolerance=TOLERANCE, mixing=MIXING, verbose=False)
    label = "symmetric" if seed is None else f"random {i}"
    if res is None:
        print(f"  {label:10s}: failed")
        continue
    print(f"  {label:10s}: converged = {res['converged']!s:5}  iterations = {res['n_iter']:3d}  "
          f"E = {res['energy']:.9e} eV/a^2")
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

fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, constrained_layout=True)
for f, (ax, syst) in enumerate(zip(axs.ravel(), model["systems"])):
    E_up, E_low = syst.get_energy(KX, KY, h0=h0_eff[f], Delta=Delta_eff[f], X=X_eff[f])
    ax.plot(KX[iy], (E_up[iy] - best["mu"]) * 1e3, label=r"$E_+$")
    ax.plot(KX[iy], (E_low[iy] - best["mu"]) * 1e3, label=r"$E_-$")
    ax.axhline(0, color="k", ls="--", lw=1, label=r"$\mu$")
    ax.set_title(f"{FLAVORS[f]}:  n = {best['n_flavs'][f]:.2e} cm$^{{-2}}$")

axs[0, 0].set_ylim(-E_WINDOW, E_WINDOW)
axs[0, 0].legend()
for ax in axs[-1]:
    ax.set_xlabel(r"$k_x$ [1/a]  ($k_y = 0$)")
for ax in axs[:, 0]:
    ax.set_ylabel(r"$E - \mu$ [meV]")
fig.suptitle(f"n = {n_target:.2e} cm$^{{-2}}$,  D = {D*1e3:.1f} meV,  phase {phase}")
plt.show()