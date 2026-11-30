# Shared paths and initial settings for the project
from pathlib import Path

# Related files absoulte locations
PROJECT_DIR = Path(__file__).resolve().parent
NET_FILE = PROJECT_DIR / "models" / "networks" / "intersection_fixed_trafficLight.net.xml"
ROUTES_DIR = PROJECT_DIR / "models" / "routes"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
# directory:
# key: balanced...
# value: route files location
SCENARIOS = {
    name: ROUTES_DIR / f"{name}.rou.xml"
    for name in ("balanced", "ns_heavy", "ew_heavy")
}

TRAFFIC_LIGHT_ID = "J1"
SIMULATION_STEP_SECONDS = 1
EPISODE_SECONDS = 3600

# Green durations for XML phases 0, 3, 6, 9, respectively:
# N/S protected left, N/S normal, E/W protected left, E/W normal.
# Each green is followed by the existing yellow and all-red phases.
TIMING_PLANS = {
    0: (10, 30, 10, 30),  # Balanced (fixed-time baseline)
    1: (10, 40, 10, 20),  # Favor north-south
    2: (10, 20, 10, 40),  # Favor east-west
}
YELLOW_SECONDS = 3
ALL_RED_SECONDS = 2
CYCLE_SECONDS = 100     # 80 seconds green + 3 * 4 yellow + 2 * 4 all-red
# Boundaries for each approach's average stopped vehicles over the last cycle.
QUEUE_THRESHOLDS = (1.5, 2.2)  # Low: <1.5; medium: 1.5–<2.2; high: >=2.2.

LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
# Multiply epsilon once after each completed episode, with EPSILON_MIN as floor.
# Keep epsilon constant during all decisions within an episode.
EPSILON_DECAY = 0.99
TRAINING_EPISODES = 200
TRAINING_SEED = 42
TRAINING_SUMO_SEED_START = 1000
TRAINING_CSV = RESULTS_DIR / "training.csv"
TRAINING_SETTINGS_FILE = RESULTS_DIR / "training_settings.json"
TRAINING_PLOTS_DIR = RESULTS_DIR / "training_plots"
Q_TABLE_FILE = PROJECT_DIR / "Q-tables" / "q_table.npy"
EVALUATION_CASES_FILE = PROJECT_DIR / "simulations" / "evaluation_cases.json"
EVALUATION_Q_TABLE_FILE = PROJECT_DIR / "Q-tables" / "q_table_200_episodes.npy"
EVALUATION_TRAINING_SETTINGS_FILE = RESULTS_DIR / "training_200_settings.json"
