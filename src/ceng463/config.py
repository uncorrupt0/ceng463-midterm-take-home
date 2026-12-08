"""Central configuration for the CENG 463 take-home study.

All constants used by notebooks and library code are defined here so that
every experiment can be traced to a single, versioned source of settings.
"""

from dataclasses import dataclass, field
from pathlib import Path

SEED: int = 42

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_SPLITS: Path = ROOT / "data" / "splits"
ARTIFACTS: Path = ROOT / "artifacts"
TABLES: Path = ARTIFACTS / "tables"
FIGURES: Path = ARTIFACTS / "figures"
MODELS: Path = ARTIFACTS / "models"
METRICS: Path = ARTIFACTS / "metrics"

TEST_FRACTION: float = 0.20  # of all rows
VALIDATION_FRACTION: float = 0.20  # of the development rows (training + validation)
N_FOLDS: int = 5
UNKNOWN_CODE: int = 20  # ordinal code for unseen categories; above every column's level count

SUPPORT2_URL: str = "https://archive.ics.uci.edu/static/public/880/data.csv"
SUPPORT2_FILE: str = "support2.csv"
AMES_URL: str = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_FILE: str = "AmesHousing.txt"


@dataclass(frozen=True)
class ColumnRoles:
    """Fixed assignment of predictors to measurement types.

    The assignment is a stateless rule: it depends on documentation of the
    variables, never on statistics of the data, so it can be applied before
    any split without leaking information.
    """

    numeric: tuple[str, ...]
    binary: tuple[str, ...]
    nominal: tuple[str, ...]
    ordinal: tuple[str, ...]
    ordinal_levels: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def categorical(self) -> tuple[str, ...]:
        """Nominal and ordinal columns, in this order."""
        return self.nominal + self.ordinal

    @property
    def predictors(self) -> tuple[str, ...]:
        """All predictors, grouped by type."""
        return self.numeric + self.binary + self.nominal + self.ordinal


MISSING_LEVEL: str = "missing"  # explicit level for unrecorded categorical values

SUPPORT2_TARGET: str = "hospdead"
SUPPORT2_ID: str = "id"
# Outcomes recorded after the prediction point; never used as predictors.
SUPPORT2_OTHER_OUTCOMES: tuple[str, ...] = ("death", "sfdm2", "slos", "d.time")
# Variables that accumulate until discharge or death, or that are fitted prognoses.
EXCLUDED_POST_BASELINE: tuple[str, ...] = (
    "charges",
    "totcst",
    "totmcst",
    "avtisst",
    "dnr",
    "dnrday",
    "surv2m",
    "surv6m",
    "prg2m",
    "prg6m",
)
SUPPORT2_DROPPED: tuple[str, ...] = (
    (SUPPORT2_ID, SUPPORT2_TARGET) + SUPPORT2_OTHER_OUTCOMES + EXCLUDED_POST_BASELINE
)

SUPPORT2_ROLES: ColumnRoles = ColumnRoles(
    numeric=(
        "age",
        "num.co",
        "edu",
        "scoma",
        "sps",
        "aps",
        "hday",
        "meanbp",
        "wblc",
        "hrt",
        "resp",
        "temp",
        "pafi",
        "alb",
        "bili",
        "crea",
        "sod",
        "ph",
        "glucose",
        "bun",
        "urine",
        "adlp",
        "adls",
        "adlsc",
    ),  # fmt: skip
    binary=("diabetes", "dementia"),
    nominal=("sex", "dzgroup", "dzclass", "race"),
    ordinal=("income", "ca"),
    ordinal_levels={
        "income": ("under $11k", "$11-$25k", "$25-$50k", ">$50k"),
        "ca": ("no", "yes", "metastatic"),
    },
)

# Laboratory measurements, used to count how many were not recorded for a patient.
SUPPORT2_LAB_COLUMNS: tuple[str, ...] = (
    "wblc",
    "pafi",
    "alb",
    "bili",
    "crea",
    "sod",
    "ph",
    "glucose",
    "bun",
    "urine",
)

# Why a predictor deserves attention in the data audit.
SUPPORT2_FLAGS: dict[str, str] = {
    "sps": "model-derived physiology score",
    "scoma": "model-derived coma score",
    "aps": "composite severity score",
    "adlsc": "imputed and calibrated ADL score",
    "dzclass": "coarsening of dzgroup",
    "race": "sensitive attribute",
    "sex": "sensitive attribute",
    "income": "sensitive attribute",
}

# Broad physiological limits chosen before inspecting the data, used only to count
# implausible recordings in the audit. No value is altered on their basis.
SUPPORT2_PLAUSIBLE_RANGE: dict[str, tuple[float, float]] = {
    "age": (18.0, 110.0),
    "edu": (0.0, 30.0),
    "meanbp": (20.0, 200.0),
    "hrt": (20.0, 250.0),
    "resp": (4.0, 80.0),
    "temp": (30.0, 43.0),
    "wblc": (0.1, 200.0),
    "alb": (0.5, 6.5),
    "bili": (0.1, 50.0),
    "crea": (0.1, 20.0),
    "sod": (100.0, 180.0),
    "ph": (6.8, 7.8),
    "glucose": (20.0, 1500.0),
    "bun": (1.0, 200.0),
    "pafi": (20.0, 900.0),
}

AMES_TARGET: str = "SalePrice"
AMES_STRATA_QUANTILES: int = 10  # deciles of the target, used only to stratify the split
AMES_ID_COLUMNS: tuple[str, ...] = ("Order", "PID")
# Columns in which the documentation uses the literal label NA for "feature absent"
# (no alley, no pool, no garage, ...). The label is mapped to an explicit level.
AMES_STRUCTURAL_NA: tuple[str, ...] = (
    "Alley",
    "Bsmt Qual",
    "Bsmt Cond",
    "Bsmt Exposure",
    "BsmtFin Type 1",
    "BsmtFin Type 2",
    "Fireplace Qu",
    "Garage Type",
    "Garage Finish",
    "Garage Qual",
    "Garage Cond",
    "Pool QC",
    "Fence",
    "Misc Feature",
)
AMES_ABSENT_LEVEL: str = "None"
AMES_CODED_CATEGORICAL: tuple[str, ...] = ("MS SubClass",)  # dwelling code stored as an integer
AMES_LARGE_AREA: int = 4000  # living area (sq ft) above which De Cock flags a sale as unusual
AMES_POLY_FEATURES: tuple[str, ...] = (
    "Gr Liv Area",
    "Total Bsmt SF",
    "Garage Area",
    "Year Built",
    "Lot Area",
)
CORRELATION_THRESHOLD: float = 0.75

# Classification study
THRESHOLD_GRID_START: float = 0.05
THRESHOLD_GRID_STOP: float = 0.95
THRESHOLD_GRID_STEP: float = 0.01
ERRORS_PER_GROUP: int = 3  # misclassified validation rows studied per selection rule

# Tree and ensemble study
SMALL_TREE_DEPTH: int = 3  # depth of the tree that is drawn and read
SMALL_TREE_MIN_LEAF: int = 40  # smallest leaf of the drawn tree, in training rows
PATH_MIN_ROWS: int = 50  # a decision path is only reported if its leaf holds this many rows
IMPORTANCE_TOP: int = 15  # predictors shown in the importance figure
PERMUTATION_REPEATS: int = 30
EARLY_STOP_ROUNDS: int = 15  # boosting stops after this many rounds without improvement
EARLY_STOP_FRACTION: float = 0.1  # share of each training fold held back for that decision
TIMING_WARMUP: int = 1  # discarded runs before timing
TIMING_FIT_REPEATS: int = 10
TIMING_PREDICT_REPEATS: int = 30
FOREST_TREES_FIXED: int = 300  # trees of the forest while its other parameters are tuned

# Selection design: fixed before any robustness, bootstrap or selection result is computed.
# Names are the model keys of the study.
CORE_CANDIDATES: tuple[str, ...] = (
    "logistic",
    "naive_bayes",
    "tree",
    "forest",
    "gradient_boosting",
)
# Joined to the core set if within one fold SD of the best cross-validated Macro-F1.
OPTIONAL_CANDIDATES: tuple[str, ...] = ("knn", "adaboost")
NOISE_SEVERITIES: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5)  # in training-set SDs
CORRUPTION_SEEDS: tuple[int, ...] = tuple(range(1000, 1010))
MCAR_RATES: tuple[float, ...] = (0.10, 0.25, 0.40)  # extra share of observed numeric cells
# Paired bootstrap over validation patients. The primary contrast is the two candidates with
# the highest cross-validated Macro-F1; the secondary one, the best ensemble against logistic
# regression, is descriptive and omitted if it repeats the primary pair.
BOOTSTRAP_RESAMPLES: int = 10_000
BOOTSTRAP_LEVEL: float = 0.95
CRITERIA: tuple[str, ...] = (
    "performance",
    "robustness",
    "interpretability",
    "cost",
    "complexity",
)
CRITERIA_WEIGHTS: dict[str, float] = {
    "performance": 0.40,
    "robustness": 0.25,
    "interpretability": 0.15,
    "cost": 0.10,
    "complexity": 0.10,
}
# Ordinal rubrics, assigned by the properties of each model family and not by any score.
INTERPRETABILITY_RUBRIC: dict[str, float] = {
    "logistic": 1.0,  # additive log-odds
    "tree": 0.9,  # readable rules
    "naive_bayes": 0.8,  # per-predictor likelihoods
    "knn": 0.5,  # case-based, no global model
    "forest": 0.3,
    "adaboost": 0.3,
    "gradient_boosting": 0.2,  # needs post-hoc explanation
}
COMPLEXITY_RUBRIC: dict[str, float] = {
    "tree": 1.0,
    "logistic": 0.9,
    "naive_bayes": 0.9,
    "knn": 0.8,
    "forest": 0.7,
    "adaboost": 0.6,
    "gradient_boosting": 0.6,
}
RETENTION_FLOOR: float = 0.5  # retention at or below this value earns zero robustness utility
FIT_SECONDS_ANCHORS: tuple[float, float] = (0.01, 100.0)  # full and zero cost utility
PREDICT_MS_ANCHORS: tuple[float, float] = (0.1, 1000.0)  # per 1,000 rows
TIE_MARGIN: float = 0.01  # a lead below this is decided by interpretability
SENSITIVITY_WEIGHT_RANGE: tuple[float, float, float] = (0.05, 0.70, 0.01)
DIRICHLET_DRAWS: int = 10_000
DIRICHLET_CONCENTRATION: float = 20.0  # local uncertainty around the chosen weights

# Leakage demonstration
LEAKAGE_K_FEATURES: int = 10
LEAKAGE_K_GRID: tuple[int, ...] = (10, 50, 100)
LEAKAGE_NOISE_COLUMNS: tuple[int, ...] = (0, 100, 500)
POST_BASELINE_READMITTED: tuple[str, ...] = ("charges", "totcst", "dnr", "dnrday")

# Stratified-versus-random sampling comparison
SAMPLING_SEEDS: int = 1000
