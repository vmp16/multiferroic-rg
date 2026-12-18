"""
Self-consistent Hartree-Fock using density_matrix_from_eig (analytic eigenstates).
Same interaction content, mixing and convergence criterion as solve_scf_hf (hf_scf.py),
but Sigma = F[rho] is built from the full rho (no reference subtracted).

n_target is the TOTAL carrier density, summed over the four flavors [cm^-2].
The SCF starts from per-flavor seed densities:  n_f -> N_occ,f -> mu_f -> rho -> Sigma.

Functions
---------
build_hf_eig_model
random_seed_densities
solve_scf_hf_eig
"""
import numpy as np

from .kspace import build_systems_with_displacement
from .thermo import density_matrix_from_eig, get_common_mu, find_global_mu, get_flavor_density_from_bands
from .hf import (
    build_coulomb_kernels_fft,
    get_fock_self_energy_fft,
    get_hartree_sigma_z,
    hf_energy,
)

__all__ = [
    "build_hf_eig_model",
    "random_seed_densities",
    "solve_scf_hf_eig",
]


def build_hf_eig_model(D, KX, KY, config, kernels=None):
    """
    Everything that stays fixed during the SCF for a given D and k-mesh.

    kernels : (ks_fft, kd_fft, L) or None. They depend only on the mesh: pass them to reuse across D.
    """
    systems, _ = build_systems_with_displacement(D, config)
    N_SIDE = KX.shape[0]
    dk = KX[0, 1] - KX[0, 0]

    if kernels is None:
        kernels = build_coulomb_kernels_fft(N_SIDE, dk, config.e2_over_eps, config.d_layers)

    return {
        "D": D, "systems": systems, "KX": KX, "KY": KY,
        "n_flavors": len(systems), "N_SIDE": N_SIDE, "dk": dk, "prefactor": dk**2 / (2 * np.pi) ** 2,
        "h0": np.array([np.broadcast_to(s.get_h0_at_k(KX, KY), KX.shape) for s in systems], dtype=float),
        "X": np.array([s.X_at_k(KX, KY) for s in systems], dtype=complex),
        "Delta": np.array([s.Delta for s in systems], dtype=float),
        "kernels": kernels,
        "T_eff": config.T_eff, "unit_cell_to_cm2": config.unit_cell_to_cm2,
        "e2_over_eps": config.e2_over_eps, "d_layers": config.d_layers,
    }


def random_seed_densities(n_target, n_flavors=4, amplitude=1.0, rng=None):
    """
    Symmetric point n_target/n_flavors plus random deviations of relative size ~amplitude.
    The deviations have zero mean, so sum(n_flavs) = n_target exactly.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_sym = n_target / n_flavors
    u = rng.uniform(-amplitude, amplitude, n_flavors)
    return n_sym + abs(n_sym) * (u - u.mean())


def solve_scf_hf_eig(model, n_target, *, n_flavs_init=None,
                     Sigma_init=None, SzH_init=0.0,
                     max_iter=300, tolerance=1e-6, mixing=0.4, verbose=True):
    """
    Parameters
    ----------
    model   : dict from build_hf_eig_model(D, KX, KY, config)
    n_target : float, total density [cm^-2]
    n_flavs_init : array (n_flavors,) or None
        Seed densities, summing to n_target. None: symmetric start.
    Sigma_init, SzH_init : warm start (converged values of a neighbouring point).
        If Sigma_init is given, n_flavs_init is ignored.

    Returns
    -------
    Same dict as solve_scf_hf, or None if the density cannot be bracketed.
    """
    # -------------- Extract Constant Params --------------
    n_f, N_SIDE = model["n_flavors"], model["N_SIDE"]
    T, conv, pref = model["T_eff"], model["unit_cell_to_cm2"], model["prefactor"]
    ks_fft, kd_fft, L = model["kernels"]
    dk = model["dk"]
    systems, KX, KY = model["systems"], model["KX"], model["KY"]

    def self_energy(rho):
        """Helper function to get put all self-energy terms together"""
        Sigma = np.array([get_fock_self_energy_fft(r, ks_fft, kd_fft, L, dk) for r in rho])
        SzH = get_hartree_sigma_z(rho, dk, model["e2_over_eps"], model["d_layers"])
        return Sigma, SzH

    # -------------- Initial Self-Energy --------------
    if Sigma_init is not None:
        Sigma, SzH = np.array(Sigma_init, dtype=complex), float(SzH_init)
    else:
        if n_flavs_init is None:
            n_flavs_init = np.full(n_f, n_target / n_f)
        if not np.isclose(np.sum(n_flavs_init), n_target):
            raise ValueError("n_flavs_init must sum to n_target")

        # Get the per-flavor µ_alpha
        N_k = N_SIDE ** 2
        n_half = N_k * pref * conv                  # half filling: one state per k [cm^-2]
        mu_init = np.empty(n_f)
        for f, s in enumerate(systems):
            e = np.sort(np.concatenate([E.ravel() for E in s.get_energy(KX, KY)]))
            N_occ = round(N_k * (1 + n_flavs_init[f] / n_half))
            mu_init[f] = 0.5 * (e[N_occ - 1] + e[N_occ])

        Sigma, SzH = self_energy(density_matrix_from_eig(systems, KX, KY, mu_init, T))

    # --------------- Start SCF Loop ---------------
    converged, history = False, []
    for it in range(max_iter):
        # ------ Effective Hamiltonian ------
        S0 = 0.5 * (Sigma[:, 0, 0] + Sigma[:, 1, 1]).real
        Sz = 0.5 * (Sigma[:, 0, 0] - Sigma[:, 1, 1]).real
        h0e = model["h0"] + S0
        De = model["Delta"][:, None, None] + Sz + SzH
        Xe = model["X"] + Sigma[:, 0, 1]
        bands = [s.get_energy(KX, KY, h0=h0e[f], Delta=De[f], X=Xe[f]) for f, s in enumerate(systems)]

        # ------ Get global µ ------
        try:
            mu = find_global_mu(bands, n_target, T, pref, conv)
        except ValueError as exc:
            if verbose:
                print(f"Iteration {it}: {exc}")
            return None

        # ------ Density matrices, new ∑ ------
        rhos = density_matrix_from_eig(systems, KX, KY, mu, T, h0=h0e, Delta=De, X=Xe)
        Sigma_new, SzH_new = self_energy(rhos)

        # ------ Residual & Convergence ------
        res = max(np.max(np.abs(Sigma_new - Sigma)), abs(SzH_new - SzH))
        history.append(res)
        if verbose:
            n_now = [get_flavor_density_from_bands(b, mu, T, pref, conv) for b in bands]
            print(f"Iter {it:03d} | mu = {mu*1e3:8.3f} meV | res = {res*1e3:.3e} meV | "
                  f"SzH = {SzH_new*1e3:7.3f} meV | n_flavs = "
                  + np.array2string(np.array(n_now), formatter={'float': '{:.3e}'.format}))
        if res < tolerance:
            converged = True
            break

        # ------ Mixing ------
        Sigma = (1.0 - mixing) * Sigma + mixing * Sigma_new
        SzH = (1.0 - mixing) * SzH + mixing * SzH_new

    # ----------- Update Flavor Densities -----------
    n_flavs = np.array([get_flavor_density_from_bands(b, mu, T, pref, conv) for b in bands])
    if verbose:
        print(f"---> {'Converged' if converged else 'NOT converged'} after {len(history)} iterations.")

    return {
        "n_flavs": n_flavs, "mu": mu, "Sigma": Sigma_new, "SzH": SzH_new,
        "energy": hf_energy(model, rhos, Sigma_new, SzH_new),
        "converged": converged, "n_iter": len(history), "history": np.array(history),
    }