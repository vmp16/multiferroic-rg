import numpy as np
import matplotlib.pyplot as plt

from model.analysis import (
    get_kmesh,
    fermi_distrib,
    build_systems_with_displacement,
    precompute_flavor_bands,
    density_matrix_from_eig,
)

import model.config as config

# ======================================================
#                     PARAMETERS
# ======================================================

# ------------------ External Fields -------------------
D = 0.0                         # displacement field [eV]
n_target = -1e12                # carrier density per flavor [cm-2]

print(15*"=", f"DENSITY MATRIX FOR (n, D) = ({n_target:.2}, {D:.2})", 15*"=")

# ---------------------- K-Space -----------------------
N_SIDE = 1000                   # number of points on a mesh's side
N_POINTS = N_SIDE ** 2          # number of points in the k-mesh
K_LIM = 0.25                    # half-side of the mesh [1/a]

LAMBDA = 2 * K_LIM                                # k-length cutoff [1/a]
n_half = (LAMBDA / (2 * np.pi)) ** 2              # half-filling density [1/a^2]
n_eff = n_target * (config.a * 1e-8) ** 2         # carrier density [1/a^2]
N_occ = round(N_POINTS * (1 + n_eff / n_half))    # occupied states per flavor

KX, KY = get_kmesh(K_LIM, N_SIDE, centered=True)
assert np.isclose(KX[0, 1] - KX[0, 0], LAMBDA / N_SIDE)

print(f"\n   mesh  = {N_SIDE}x{N_SIDE},  dk = {LAMBDA / N_SIDE:.3}")
print(f"   N_occ = {N_occ}")

# ======================================================
#              ENERGY BANDS AND FERMI LEVELS
# ======================================================

print("\nBuilding the systems...")
systems, _ = build_systems_with_displacement(D, config)

print("\nGetting the energy bands...")
bands = precompute_flavor_bands(systems, KX, KY)     # list of (E+, E-) per flavor
E = np.array(bands)                                  # (4, 2, Ny, Nx)

print("\nGetting the Fermi levels...")
mu_flavs = np.empty(len(systems))
for f in range(len(systems)):
    e = np.sort(E[f].ravel())
    mu_flavs[f] = 0.5 * (e[N_occ - 1] + e[N_occ])

# ======================================================
#               BUILD DENSITY MATRIX
# ======================================================
print("\nBuilding the density matrix...")
rho = density_matrix_from_eig(systems, KX, KY, mu_flavs, config.T_eff)

print("\nEND. RESULTS:")
print(f"   rho shape = {rho.shape}")

# ======================================================
#                       CHECKS
# ======================================================
tol = 1e-10
herm = lambda A: A.conj().swapaxes(-1, -2)
mm   = lambda A: np.moveaxis(A, (1, 2), (-2, -1))     # (f,i,j,ky,kx) -> (f,ky,kx,i,j)

# Quantities needed only for the checks and the plots
eigenstates = np.array([
    [syst.get_eigenstate_components(KX, KY, b) for b in (0, 1)] for syst in systems
])                                                    # (f, b, i, ky, kx)
n_n = fermi_distrib(E, mu_flavs[:, None, None, None], config.T_eff)

# T = 0 reference at the same mu (sharp occupations)
n_0   = (E < mu_flavs[:, None, None, None]).astype(float)
rho_0 = np.einsum('fbkl,fbikl,fbjkl->fijkl', n_0, eigenstates, eigenstates.conj())

# H(k) = h0*1 + [[Delta, X], [X*, -Delta]], from arrays
h0 = np.array([np.broadcast_to(s.get_h0_at_k(KX, KY), KX.shape) for s in systems])
De = np.array([np.full(KX.shape, s.Delta) for s in systems])
X  = np.array([s.X_at_k(KX, KY) for s in systems])

H = np.zeros(rho.shape, dtype=complex)                # (4, 2, 2, Ny, Nx)
H[:, 0, 0], H[:, 1, 1] = h0 + De, h0 - De
H[:, 0, 1], H[:, 1, 0] = X, np.conj(X)

rho_m, rho0_m, H_m = mm(rho), mm(rho_0), mm(H)
tr  = np.trace(rho_m,  axis1=-2, axis2=-1).real       # (4, Ny, Nx)
tr0 = np.trace(rho0_m, axis1=-2, axis2=-1).real

# 0) Eigen-equation H|psi_b> = E_b|psi_b>  (eigenvectors AND band order)
Hpsi = np.einsum('fijkl,fbjkl->fbikl', H, eigenstates)
assert np.allclose(Hpsi, E[:, :, None] * eigenstates, atol=tol)

# 1) Finite T: Hermitian, eigenvalues of rho = occupations
assert np.allclose(rho_m, herm(rho_m), atol=tol)
lam = np.linalg.eigvalsh(rho_m)
assert lam.min() > -tol and lam.max() < 1 + tol
assert np.allclose(lam, np.sort(np.moveaxis(n_n, 1, -1), axis=-1), atol=1e-8)

# 2) [rho, H] = 0
comm = lambda A, B: A @ B - B @ A
assert np.allclose(comm(rho_m,  H_m), 0, atol=tol)
assert np.allclose(comm(rho0_m, H_m), 0, atol=tol)

# 3) T = 0: projector, Tr in {0,1,2}
assert np.allclose(rho0_m @ rho0_m, rho0_m, atol=tol)
assert np.allclose(tr0, np.round(tr0), atol=tol)
assert set(np.round(tr0).astype(int).ravel()) <= {0, 1, 2}

# 4) Counting, per flavor
cm2 = (config.a * 1e-8) ** 2
mean_T, mean_0 = tr.mean(axis=(1, 2)), tr0.mean(axis=(1, 2))
assert np.allclose(mean_0, N_occ / N_POINTS, atol=1e-12)
n_back_0 = (mean_0 - 1) * n_half / cm2
n_back_T = (mean_T - 1) * n_half / cm2
assert np.allclose(n_back_0, n_target, atol=n_half / cm2 / N_POINTS)
print("\nCOUNTING  (mean Tr rho vs 1 + n/n_half =", 1 + n_eff / n_half, ")")
print("   T=0 :", mean_0, "-> n =", n_back_0, "cm^-2")
print("   T>0 :", mean_T, "-> n =", n_back_T, "cm^-2")

# 5) Energy: sum_k Tr[rho H] = sum_(k,b) f_b E_b
E_tr = np.einsum('fijkl,fjikl->f', rho, H).real
assert np.allclose(E_tr, (n_n * E).sum(axis=(1, 2, 3)), rtol=1e-10)

# 6) SCF path: passing h0, Delta, X explicitly (bare values) gives the same rho
rho_arr = density_matrix_from_eig(systems, KX, KY, mu_flavs, config.T_eff, h0=h0, Delta=De, X=X)
assert np.allclose(rho_arr, rho, atol=tol)
bands_arr = [s.get_energy(KX, KY, h0=h0[f], Delta=De[f], X=X[f]) for f, s in enumerate(systems)]
assert np.allclose(np.array(bands_arr), E, atol=tol)

print("ALL CHECKS PASSED")

# ======================================================
#                       PLOTS
# ======================================================

# ----------------------- Tr rho(k) ----------------------
fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharex=True, sharey=True, constrained_layout=True)
for f, ax in enumerate(axs):
    im = ax.pcolormesh(KX, KY, tr[f], shading='auto', vmin=0, vmax=2, cmap='viridis')
    for b, ls in zip((0, 1), ('-', '--')):
        if E[f, b].min() < mu_flavs[f] < E[f, b].max():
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
    ax.set_ylim((mu_flavs[f] - 30 * config.T_eff) * 1e3, (mu_flavs[f] + 30 * config.T_eff) * 1e3)
    ax.set_title(f'flavor {f}'); ax.set_ylabel('E [meV]'); ax.legend()
for ax in axs[-1]: ax.set_xlabel('$k_x$')
fig.colorbar(sc, ax=axs, label=r'occupation $f(E-\mu)$')
plt.show()