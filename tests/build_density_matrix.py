import numpy as np
import matplotlib.pyplot as plt

from model.model import McCannCarts
from model.analysis import (
    get_kmesh,
    fermi_distrib,
    build_systems_with_displacement,
    precompute_flavor_bands,
)

import model.config as config

# ======================================================
#                     PARAMETERS
# ======================================================

# ------------------ External Fields -------------------
D = 0.0                         # displacement field [eV]
n_target = -1e12                # carrier density [cm-2]

print(15*"=", f"DENSITY MATRIX FOR (n, D) = ({n_target:.2}, {D:.2})", 15*"=")

# ---------------------- K-Space -----------------------
N_SIDE = 1000                          # number of points on a mesh's side
N_POINTS = N_SIDE ** 2                # number of points in the k-mesh
K_LIM = 0.25                          # half-side of the mesh [1/a]
dk = (2 * K_LIM) / N_SIDE       # spacing between k-points [1/a]

print("\nK-MESH PARAMETERS (dimensionless):")
print(f"   size  = {N_SIDE}x{N_SIDE} = {N_POINTS} points")
print(f"   k_lim = LAMBDA / 2 = {K_LIM}")
print(f"   dk    = {dk:.3}")

# ======================================================
#                   DENSITY CONSTANTS
# ======================================================

LAMBDA = 2 * K_LIM                     # k-lentgh cutoff [1/a]

n_half = (LAMBDA / (2 * np.pi)) ** 2   # half-filling density [1/a^2]
n_eff = n_target * (config.a * 1e-8) ** 2   # carrier density [1/a^2]

# Check densities
print("\nDENSITIES:")
print(f"   n_half = {n_half:.3} [1/a^2]")
print(f"   n_eff = {n_eff:.3} [1/a^2]")
print(f"\n   n_half = {n_half/((config.a*1e-8)**2):.3} [1/cm^2]")
print(f"   n_eff = {n_target:.3} [1/cm^2]")

N_occ = round(N_POINTS * (1 + n_eff / n_half))

print("\n   N_occ =", N_occ)

# ======================================================
#                  BUILD ENERGY BANDS
# ======================================================

# ---------------------- Get k-mesh ----------------------
KX, KY = get_kmesh(K_LIM, N_SIDE, centered=True)

# print(f"Check dk:", dk, KX[0,1]-KX[0,0])      OK
dk = KX[0, 1] - KX[0, 0]
assert np.isclose(dk, LAMBDA / N_SIDE)

# --------------------- Get energies ---------------------

print("\nBuilding the systems...")
systems, _ = build_systems_with_displacement(D, config)

print("\nGetting the energy bands...")
bands = precompute_flavor_bands(systems, KX, KY)   # list of (E+, E-) per flavor

print("\nGetting the eigenstates...")
# eigenstates[flavor, band, component, ky, kx]; band 0 = upper, 1 = lower
eigenstates = np.array([
    [np.array(syst.get_eigenstate_components(KX, KY, b)) for b in (0, 1)]
    for syst in systems
])

# --------------- Flatten & Sort Energies ----------------
print("\nGetting the Fermi levels...")
energies_sort = [np.sort(np.concatenate([E0.ravel(), E1.ravel()])) for E0, E1 in bands]

mu_flavs = []
for e in energies_sort:
    e_ho = e[N_occ - 1]
    e_lu = e[N_occ]
    mu_flavs.append((e_ho + e_lu) / 2)

# ======================================================
#               BUILD DENSITY MATRIX
# ======================================================
print("\nBuilding the density matrix...")

# ------------------ Occupation Funcion ------------------
mu = np.asarray(mu_flavs)[:, None, None, None]            # (4, 1, 1, 1)
E = np.array([[b0, b1] for b0, b1 in bands])         # (4, 2, Ny, Nx)
n_n = fermi_distrib(E, mu, config.T_eff)                    # mu scalar, or (4,1,1,1) per flavor
# n_n = (E < mu).astype(float)                  # step function for T=0 

# ------------- Building the Density Matrix --------------

# eigenstates[f, b, alpha, kx, ky]
#       -> flavor, bands, component, k-mesh
# eigenstates[f, b, i, kx, ky] * conj(eigenstates[f, b, j, kx, ky])
# 'fbikl, fbjkl -> fbijkl'  for a given band
# 'fbikl, fbjkl -> fijkl'   sum over the bands
#       =>  f = flavor,   (i, j) = 2x2 rho matrix,  (k, l) = k-mesh

rho = np.einsum('fbkl, fbikl, fbjkl -> fijkl', n_n, eigenstates, eigenstates.conj())

print("\nEND. RESULTS:")
print(f"   rho shape = {rho.shape}")

# ======================================================
#                       CHECKS
#                NOTE: made by Claude 
# ======================================================
tol = 1e-10
herm = lambda A: A.conj().swapaxes(-1, -2)
mm   = lambda A: np.moveaxis(A, (1, 2), (-2, -1))     # (f,i,j,ky,kx) -> (f,ky,kx,i,j)

# --- T = 0 reference at the same mu (sharp occupations)
n_0   = (E < mu).astype(float)                         # (4, 2, Ny, Nx)
rho_0 = np.einsum('fbkl,fbikl,fbjkl->fijkl', n_0, eigenstates, eigenstates.conj())

# --- H(k) = h0*1 + [[Delta, X], [X*, -Delta]],  shape (4, 2, 2, Ny, Nx)
H = np.zeros(rho.shape, dtype=complex)
for f, s in enumerate(systems):
    h0 = np.broadcast_to(s.get_h0_at_k(KX, KY), KX.shape)
    X  = s.X_at_k(KX, KY)
    H[f, 0, 0] = h0 + s.Delta
    H[f, 1, 1] = h0 - s.Delta
    H[f, 0, 1] = X
    H[f, 1, 0] = np.conj(X)

rho_m, rho0_m, H_m = mm(rho), mm(rho_0), mm(H)         # matrices on the last two axes
tr  = np.trace(rho_m,  axis1=-2, axis2=-1).real        # (4, Ny, Nx)
tr0 = np.trace(rho0_m, axis1=-2, axis2=-1).real

# 0) Eigen-equation H|psi_b> = E_b|psi_b>  (validates eigenvectors AND band order)
Hpsi = np.einsum('fijkl,fbjkl->fbikl', H, eigenstates)
assert np.allclose(Hpsi, E[:, :, None] * eigenstates, atol=tol)

# 1) Finite T: Hermitian, eigenvalues of rho = occupations in [0,1]
assert np.allclose(rho_m, herm(rho_m), atol=tol)
lam = np.linalg.eigvalsh(rho_m)                        # (4, Ny, Nx, 2), ascending
assert lam.min() > -tol and lam.max() < 1 + tol
assert np.allclose(lam, np.sort(np.moveaxis(n_n, 1, -1), axis=-1), atol=1e-8)

# 2) [rho, H] = 0  (finite T and T = 0)
comm = lambda A, B: A @ B - B @ A
assert np.allclose(comm(rho_m,  H_m), 0, atol=tol)
assert np.allclose(comm(rho0_m, H_m), 0, atol=tol)

# 3) T = 0: true projector, Tr in {0,1,2}
assert np.allclose(rho0_m @ rho0_m, rho0_m, atol=tol)
assert np.allclose(tr0, np.round(tr0), atol=tol) and set(np.round(tr0).astype(int).ravel()) <= {0, 1, 2}

# 4) Counting, per flavor
cm2 = (config.a * 1e-8) ** 2
mean_T, mean_0 = tr.mean(axis=(1, 2)), tr0.mean(axis=(1, 2))
assert np.allclose(mean_0, N_occ / N_POINTS, atol=1e-12)                 # exact at T = 0
n_back_0 = (mean_0 - 1) * n_half / cm2                                   # [cm^-2]
n_back_T = (mean_T - 1) * n_half / cm2
assert np.allclose(n_back_0, n_target, atol=n_half / cm2 / N_POINTS)     # rounding of N_occ only
print("\nCOUNTING  (mean Tr rho vs 1 + n_rel/n_half =", 1 + n_eff / n_half, ")")
print("   T=0  :", mean_0, "-> n_rel =", n_back_0, "cm^-2")
print("   T>0  :", mean_T, "-> n_rel =", n_back_T, "cm^-2  (differs by O(T*DOS), not an error)")

# 5) Energy: sum_k Tr[rho H] = sum of occupied eigenvalues
E_tr   = np.einsum('fijkl,fjikl->f', rho,   H).real
E_tr0  = np.einsum('fijkl,fjikl->f', rho_0, H).real
E_band = (n_n * E).sum(axis=(1, 2, 3))
E_occ0 = np.array([E[f][E[f] < mu_flavs[f]].sum() for f in range(len(systems))])
assert np.allclose(E_tr,  E_band, rtol=1e-10)
assert np.allclose(E_tr0, E_occ0, rtol=1e-10)
print("ALL CHECKS PASSED")

# ======================================================
#                       PLOTS
#                NOTE: made by Claude 
# ======================================================

# ----------------------- Tr ρ(k) ------------------------
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharex=True, sharey=True, constrained_layout=True)
for f, ax in enumerate(axs):
    im = ax.pcolormesh(KX, KY, tr[f], shading='auto', vmin=0, vmax=2, cmap='viridis')
    for b, ls in zip((0, 1), ('-', '--')):
        if E[f, b].min() < mu_flavs[f] < E[f, b].max():        # avoids empty-contour warning
            ax.contour(KX, KY, E[f, b], levels=[mu_flavs[f]], colors='w', linestyles=ls)
    ax.set_aspect('equal')
    ax.set_title(f'flavor {f}  ($\\Delta$ = {systems[f].Delta*1e3:.1f} meV)')
    ax.set_xlabel('$k_x$')
axs[0].set_ylabel('$k_y$')
fig.colorbar(im, ax=axs, label=r'Tr $\rho(\mathbf{k})$')

# ------------------- Bands along a row ------------------
iy = KX.shape[0] // 2                          # row closest to ky = 0
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, constrained_layout=True)
for f, ax in enumerate(axs.ravel()):
    for b in (0, 1):
        sc = ax.scatter(KX[iy], E[f, b, iy] * 1e3, c=n_n[f, b, iy],
                        cmap='coolwarm_r', vmin=0, vmax=1, s=8)
    ax.axhline(mu_flavs[f] * 1e3, color='k', ls='--', lw=1, label=r'$\mu$')
    # zoom on the thermal window, optional:
    ax.set_ylim((mu_flavs[f] - 30 * config.T_eff) * 1e3, (mu_flavs[f] + 30 * config.T_eff) * 1e3)
    ax.set_title(f'flavor {f}'); ax.set_ylabel('E [meV]'); ax.legend()
for ax in axs[-1]: ax.set_xlabel('$k_x$')
fig.colorbar(sc, ax=axs, label=r'occupation $f(E-\mu)$')
plt.show()