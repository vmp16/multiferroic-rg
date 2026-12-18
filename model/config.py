import numpy as np
from pathlib import Path

# Define data and figures paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / 'figures'
DATA_DIR = PROJECT_ROOT / 'data'

# Number of layers
N = 5

# Lattice constants
a = 2.46                                           # Lattice constant [Å]
area_uc = (np.sqrt(3) / 2) * (a * 1e-8)**2         # unit cell area [cm^2]
# NOTE: before, I used 1/area_uc
unit_cell_to_cm2 = 1.0 / (a * 1e-8)**2
c = 3.35                                           # interlayer distance [Å]
d_layers = (N - 1) * c / a                         # distance between outermost layers, in units of a

# Hopping parameters for ABC Graphene, in eV
# Values from Huang's Suppl. Mat.
GAMMA0 = 3.16       # In-layer hopping
GAMMA1 = 0.380      # Nearest-layer vertical hopping
GAMMA2 = -0.015     # Next-nearest-layer hopping
GAMMA3 = -0.290     # Trigonal warping hopping
GAMMA4 = -0.141     # Second-order hopping

# Coulomb's Parameters
k_e = 14.4                                  # gaussian e^2 [eV·Å]
EPS_R = 10                                  # dielectric constant
e2_over_eps = k_e / (EPS_R * a)             # eV·a;  in Gaussian units e^2 -> k_e

# Numerical Parameters
N_PTS = 6000
K_LIM = 0.2

# Distribution function parameters
T_real = 2                      # K
kB = 8.617e-5                   # eV / K
T_eff = kB * T_real             # eV
mu_eff = 0.0                    # eV

# Spin-valley polarization parameters
# Valley indices
VALLEY_IDX = [1, -1]

# Gaps
DELTA1UP = 0.0
DELTA1DN = 0.0  # before used 0.01 = 10 meV
DELTA2UP = DELTA1DN
DELTA2DN = DELTA1UP
DELTAS = np.array([[DELTA1UP, DELTA1DN],
                   [DELTA2UP, DELTA2DN]])

# 17.46221686 -6.05748707 -6.05749938 17.46221686
# On-site energies [eV]
# E0_1UP = -17.46221686*1e-3
# E0_1DN = 6.05749938*1e-3
# E0_2UP = 6.05749938*1e-3
# E0_2DN = -17.46221686*1e-3

E0_1UP = 5.0*1e-3
E0_1DN = 0.0*1e-3
E0_2UP = E0_1DN
E0_2DN = -E0_1UP

E0_ARRAY = np.array([[E0_1UP, E0_1DN],
                     [E0_2UP, E0_2DN]])

# Interaction energy amplitudes
U = 30.0              # eV
J = 0.0 # - 0.3 * U       # eV

# Possible phases considering partial polarizations
PHASE_ORDER = [
    "1",            # 1 flavor active, alone
    "2",            # 2 active, equal
    "1-1",          # 2 active, both distinct
    "3",            # 3 active, all equal
    "2-1",          # 3 active, 2 equal + 1 distinct
    "1-1-1",        # 3 active, all distinct
    "4",            # 4 active, fully symmetric
    "3-1",          # 4 active, 3 equal + 1 distinct
    "2-2",          # 4 active, two pairs
    "2-1-1",        # 4 active, one pair + 2 distinct
    "1-1-1-1",      # 4 active, all distinct
]