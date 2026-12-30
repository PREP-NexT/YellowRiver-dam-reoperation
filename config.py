"""Defaults for the synthetic two-year example. Storage volumes are in 10^8 m3."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "examples" / "input"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

START_YEAR = 2025  # First simulation year. The monthly series starts in January.
YEAR_NUM = 2  # Number of consecutive years in the optimization model.
INTERVALS_PER_YEAR = 12  # Monthly time steps per year.
DAYS_PER_INTERVAL = 30  # Fixed duration of each model month (days).
FLOOD_SEASON_START = 6  # First flood-season month (July).
FLOOD_SEASON_END = 9  # Last flood-season month (October).

M_DISCRETE = 21  # Candidate water levels per regulating reservoir at each intermediate step (Eq.S41).
MAX_LEVEL_CHANGE_M = 100.0  # Strict upper bound on the absolute monthly water-level change (m).

MAX_INNER_ITER = 10  # Maximum DPSA sweeps per outer iteration (Eq.S45).
MIN_INNER_ITER = 3  # Minimum sweeps before testing inner convergence.
INNER_TOLERANCE = 0.0005  # Tolerance on the relative change in cumulative reward between sweeps (Eq.S45).

MAX_SED_ITER = 20  # Maximum outer iterations coupling optimization with sediment simulation (Eq.S46).
SED_TOLERANCE = 0.002  # Maximum absolute deposit volume error over all reservoirs and months (10^8 m3).
ALPHA_RELAXATION = 0.3  # Weight of the newly simulated sediment trajectory in the relaxed update (Eq.S47).

SINK_SED_REWARD_MULTIPLIER = 1.0  # Reward per tonne at the river outlet relative to each reservoir outlet.
MAX_TURBINE_CONC_DEFAULT = 30.0  # Maximum sediment concentration allowed for turbine operation (kg/m3, Eq.S14).
ECO_FLOW_BASE_DEFAULT = 100.0  # Minimum ecological flow for regulated releases (m3/s).
SED_WITHDRAWAL_FACTOR = 0.2  # Fraction of local sediment concentration assigned to water withdrawl (Eq.S36).
SCENARIOS = (0.0, 10.0)  # Sediment passage weights for the hydropower- and sediment-priority runs (kWh/t).
