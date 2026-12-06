"""Model definitions for the departure-delay classifier (Q2).

Both models use the same input columns and the same train / validation / test
split; only the preprocessing differs, because each model family needs its
inputs in a different form:

* Logistic regression is linear, so categories are one-hot encoded and numbers
  standardized to put coefficients on a comparable scale.
* Gradient boosting builds decision trees, which split on any ordered number and
  handle categories natively. It needs no one-hot encoding and no scaling.

In both, high-cardinality columns (airports, routes, carrier-airport pairs) are
replaced by their training delay rate with a cross-fitted target encoder, so a
training flight's own label never feeds its own encoding.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import make_target_encoder

# Input column groups (all known two hours before scheduled departure).
SCHEDULE_ONEHOT = ["OP_UNIQUE_CARRIER", "DAY_OF_WEEK", "dep_hour", "arr_hour", "holiday_window"]
SCHEDULE_RATES = ["ORIGIN", "DEST", "route", "carrier_origin"]     # high-cardinality -> target encoding
SCHEDULE_NUMERIC = ["log_distance", "log_origin_hour_deps", "log_dest_hour_arrs"]
ROTATION_ONEHOT = ["leg_bucket", "turn_bucket", "prev_landed_by_cutoff"]
ROTATION_NUMERIC = ["prev_delay_at_cutoff"]
ALL_INPUTS = SCHEDULE_ONEHOT + SCHEDULE_RATES + SCHEDULE_NUMERIC + ROTATION_ONEHOT + ROTATION_NUMERIC

# Feature groups as (one-hot, target-encoded, numeric) for logistic regression.
SCHEDULE = (SCHEDULE_ONEHOT, SCHEDULE_RATES, SCHEDULE_NUMERIC)
WITH_ROTATION = (SCHEDULE_ONEHOT + ROTATION_ONEHOT, SCHEDULE_RATES, SCHEDULE_NUMERIC + ROTATION_NUMERIC)

# Columns that are outcomes of the flight itself, actual times, or rotation details
# that are only reliable after the fact. None may ever be a model input.
FORBIDDEN = [
    "DEP_DELAY", "DEP_DELAY_NEW", "DEP_DEL15", "ARR_DELAY", "ARR_DEL15", "CANCELLED",
    "CANCELLATION_CODE", "DIVERTED", "actual_dep", "leg_num", "n_legs", "chain_break",
    "sched_turn_min", "prev_arr_delay", "irregular_sequence", "MONTH",
    "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY", "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY",
]

# Text categories the trees treat as unordered groups. Every other non-rate input
# is already an ordered number (hour, weekday, 0/1 flag, minutes, log counts).
TREE_CATEGORICAL = ["OP_UNIQUE_CARRIER", "leg_bucket", "turn_bucket"]

# Hyperparameter grid for gradient boosting: 3 tree sizes x 2 learning rates = 6
# fits, each judged on the validation month only.
GB_GRID = [
    {"max_leaf_nodes": leaves, "learning_rate": rate}
    for leaves in [31, 63, 127]
    for rate in [0.05, 0.1]
]
GB_FIXED = {"max_iter": 300, "min_samples_leaf": 200, "early_stopping": False}


def make_logistic(onehot, rates, numeric, seed, C=1.0):
    """One-hot + target encoding + standardization, then L2 logistic regression."""
    preprocess = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), onehot),
        ("rate", make_pipeline(make_target_encoder(seed), StandardScaler()), rates),
        ("num", StandardScaler(), numeric),
    ])
    return make_pipeline(preprocess, LogisticRegression(C=C, max_iter=1000))


def tree_column_groups(inputs):
    """Split a list of input columns into (categorical, target-encoded, passthrough)."""
    categorical = [c for c in inputs if c in TREE_CATEGORICAL]
    rates = [c for c in inputs if c in SCHEDULE_RATES]
    passthrough = [c for c in inputs if c not in categorical + rates]
    return categorical, rates, passthrough


def make_tree_preprocess(inputs, seed):
    """Preprocessing for gradient boosting.

    Text categories become integer codes (categories never seen in training become
    missing, which the trees handle), high-cardinality columns are target encoded
    as for logistic regression, and everything else passes through unchanged.
    Output column order: categorical, then target-encoded, then passthrough.
    """
    categorical, rates, passthrough = tree_column_groups(inputs)
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan), categorical),
        ("rate", make_target_encoder(seed), rates),
        ("num", "passthrough", passthrough),
    ])


def make_gradient_boosting(n_categorical, seed, **params):
    """HistGradientBoostingClassifier with the first `n_categorical` input columns
    treated as categories. Validation-month tuning replaces early stopping, so the
    number of trees is fixed and no training rows are held out at random."""
    settings = {**GB_FIXED, **params}
    return HistGradientBoostingClassifier(
        categorical_features=list(range(n_categorical)),
        random_state=seed,
        **settings,
    )


# Plain-language names for the input columns, used in tables and charts.
FEATURE_LABELS = {
    "OP_UNIQUE_CARRIER": "carrier",
    "DAY_OF_WEEK": "day of week",
    "dep_hour": "scheduled departure hour",
    "arr_hour": "scheduled arrival hour",
    "holiday_window": "holiday window",
    "ORIGIN": "origin airport (delay rate)",
    "DEST": "destination airport (delay rate)",
    "route": "route (delay rate)",
    "carrier_origin": "carrier at origin (delay rate)",
    "log_distance": "distance",
    "log_origin_hour_deps": "origin departures that hour",
    "log_dest_hour_arrs": "destination arrivals that hour",
    "leg_bucket": "leg of the aircraft's day",
    "turn_bucket": "scheduled turnaround",
    "prev_landed_by_cutoff": "previous leg landed by cutoff",
    "prev_delay_at_cutoff": "previous leg's delay at cutoff",
}


# Inputs built from the recorded tail-number sequence, for the ablation checks.
LEG_AND_TURN = ["leg_bucket", "turn_bucket"]
TAIL_FEATURES = ["leg_bucket", "turn_bucket", "prev_landed_by_cutoff", "prev_delay_at_cutoff"]


def without(columns, drop):
    """Remove the columns in `drop`. Works on a plain list of inputs or on a
    (one-hot, target-encoded, numeric) tuple of lists."""
    if isinstance(columns, tuple):
        return tuple([c for c in group if c not in drop] for group in columns)
    return [c for c in columns if c not in drop]


def fit_logistic(rows, groups, seed, C=1.0):
    """Fit logistic regression on `rows` (needs a 0/1 column `y`).
    groups is a (one-hot, target-encoded, numeric) tuple. Returns (model, input columns)."""
    onehot, rates, numeric = groups
    cols = onehot + rates + numeric
    model = make_logistic(onehot, rates, numeric, seed, C=C)
    model.fit(rows[cols], rows["y"])
    return model, cols


def fit_gradient_boosting(rows, inputs, seed, **params):
    """Fit preprocessing + gradient boosting as one pipeline on `rows` (needs `y`).
    The pipeline takes the raw input columns, so it can be scored and permuted
    like any other model."""
    n_categorical = len(tree_column_groups(inputs)[0])
    model = make_pipeline(make_tree_preprocess(inputs, seed),
                          make_gradient_boosting(n_categorical, seed, **params))
    return model.fit(rows[inputs], rows["y"])
