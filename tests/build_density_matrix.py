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
N_SIDE = 100                    # number of points on a mesh's side
N_POINTS = N_SIDE ** 2          # number of points in the k-mesh
K_LIM = 0.5                     # half-side of the mesh [1/a]
dk = (2 * K_LIM) / N_POINTS     # spacing between k-points [1/a]

print("\nK-MESH PARAMETERS (dimensionless):")
print(f"   size  = {N_SIDE}x{N_SIDE} = {N_POINTS} points")
print(f"   k_lim = LAMBDA / 2 = {K_LIM}")
print(f"   dk    = {dk:.3}")

# ======================================================
#                   DENSITY CONSTANTS
# ======================================================

# NOTE: divide by a or a^2 [cm] at the end to get the unities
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
KX, KY = get_kmesh(K_LIM, N_POINTS)

# print(f"Check dk:", dk, KX[0,1]-KX[0,0])      OK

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
print("\nBuilding the matrix density...")
# ------------------ Occupation Funcion ------------------
mu = np.asarray(mu_flavs)[:, None, None, None]            # (4, 1, 1, 1)
E = np.array([[b0, b1] for b0, b1 in bands])         # (4, 2, Ny, Nx)
n_n = fermi_distrib(E, mu, config.T_eff)                    # mu scalar, or (4,1,1,1) per flavor
# n_n = (E < mu).astype(float)                  # step function for T=0 

# eigenstates[f, b, alpha, kx, ky]
#       -> flavor, bands, component, k-mesh
# eigenstates[f, b, i, kx, ky] * conj(eigenstates[f, b, j, kx, ky])
# 'fbikl, fbjkl -> fbijkl'  for a given band
# 'fbikl, fbjkl -> fijkl'   sum over the bands
#       =>  f = flavor,   (i, j) = 2x2 rho matrix,  (k, l) = k-mesh

rho = np.einsum('fbkl, fbikl, fbjkl -> fijkl', n_n, eigenstates, eigenstates.conj())

print("\nEND. RESULTS:")
print(f"   rho shape = {rho.shape}")