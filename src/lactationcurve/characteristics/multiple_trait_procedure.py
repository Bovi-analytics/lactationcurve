"""Multiple-Trait Procedure (MTP) for cumulative 305-day yields.

Purpose
-------
The Multiple-Trait Procedure (MTP) predicts 305-day lactation yields for milk,
fat, protein and the somatic cell score (SCS) from intermittent test-day
records. For every lactation it estimates the parameters of a Wilmink lactation
curve for each of the four traits **jointly**, by combining

- the test-day records of the cow,
- a standard lactation curve of comparable cows (the prior), and
- the phenotypic (co)variances among the four traits on each test day.

Test-day records are weighted by their relative (co)variances, so a record with
a large residual variance counts less than a precise one. Because the
estimation is Bayesian (empirical Bayes / BLUP: the standard curve acts as the
prior), the method

- handles long and irregular intervals between test days,
- handles test days on which only milk (and SCS) was recorded, and
- can predict a 305-day yield from as little as **one** test-day record.

This module implements the MTP as described in ICAR Procedure 2, Section 2
(Computing Accumulated Lactation Yield) and originally published by
Schaeffer and Jamrozik (1996).

Method Summary
--------------
Adapted from the ICAR guideline (Schaeffer and Jamrozik, 1996).

The yield of each trait on day ``t`` of lactation is described by the Wilmink
function

    y(t) = A + B * t + C * exp(-0.05 * t)

so every cow has 3 parameters per trait, 12 in total. These are collected in
the vector ``c`` (order: milk A, B, C; fat A, B, C; protein A, B, C; SCS A, B,
C). Let ``c0`` be the vector of standard-curve parameters of cows with the same
production characteristics (breed, region, parity, age and season of
calving). For a cow with ``n`` test days the estimated parameters ``c_hat`` are
the solution of the mixed-model equations of Henderson (1984):

    (sum_k X_k' R_k^-1 X_k + G^-1) c_hat = sum_k X_k' R_k^-1 y_k + G^-1 c0

where, for test day ``k`` at day in milk ``t``:

- ``y_k = (milk, fat, protein, SCS)`` are the observed test-day values.
- ``X_k`` is the 4 x 12 incidence matrix with the row ``[1, t, exp(-0.05 t)]``
  for each trait on the block diagonal.
- ``R_k`` is the 4 x 4 residual (co)variance matrix on that test day. Each
  element is a quadratic regression on ``t``:
  ``r_ij(t) = b0_ij + b1_ij * t + b2_ij * t^2``.
- ``G^-1`` is the inverse of the 12 x 12 (co)variance matrix of the curve
  parameters between cows.

If a trait is not recorded on a test day, its rows and columns are ignored:
``R_k^-1`` is the regular inverse of the sub-matrix of observed traits, padded
with zeros for the missing traits.

The 305-day yield of a trait is the sum of the fitted curve over days 1..305.
For SCS the sum is divided by 305, which gives the average daily SCS.

Key Entry Points
----------------
- ``multiple_trait_method``: Apply the MTP per ``TestId`` of a dataframe.
- ``multiple_trait_method_single_lactation``: Predict one lactation.
- ``estimate_lactation_curve_parameters``: Return the 12 estimated Wilmink
  parameters (``c_hat``) of one lactation.

Helper functions (``wilmink_curve``, ``build_incidence_matrix``,
``build_residual_covariance``, ``invert_residual_covariance``) expose the
building blocks of the mixed-model equations.

Column Flexibility
------------------
The functions accept several case-insensitive column name aliases and can
create a default ``TestId`` if one is missing. The milk yield, days in milk and
test id columns follow the same aliases as the other 305-day methods
(see ``lactationcurve.preprocessing.standardize_lactation_columns``).
Recognized aliases for the extra traits:

- Fat yield (kg): `["fatyield", "fat", "fatkg", "dailyfatyield"]`
- Protein yield (kg): `["proteinyield", "protein", "proteinkg", "dailyproteinyield"]`
- Somatic cell score: `["scs", "somaticcellscore"]`

It is also possible to provide your own column names so the function can be
applied to dataframes with different column naming conventions. All three extra
traits are optional; a trait that is absent in the dataframe, or ``NaN`` on a
test day, is treated as not recorded.

Defaults
--------
- ``STANDARD_LC_PARAMETERS``: Standard-curve parameters ``c0`` of the ICAR
  example (Ontario Holstein, first lactation, 25 months old at calving in June).
- ``INVERSE_PARAMETER_COVARIANCE``: ``G^-1`` as published in the ICAR guideline.
- ``RESIDUAL_COEFFICIENTS``: Regression coefficients of the residual
  (co)variances ``R_k`` for Holsteins as published in the ICAR guideline.

Notes
-----
- The defaults are those of the worked example in the ICAR guideline. The
  guideline does not publish standard curves for other breeds, parities, ages or
  seasons of calving. For those groups provide your own ``standard_lc_parameters``,
  ``inverse_parameter_covariance`` and ``residual_coefficients``.
- Unlike the other 305-day methods in this package, the MTP works on the
  yield scale of the Wilmink function (the log-scale version of the original
  paper was replaced in the ICAR guideline). Yield is in kg per day for milk,
  fat and protein; SCS is unit-less.
- Records with ``DaysInMilk`` > 305 are excluded, because MTP predicts the
  305-day yield and needs no projection of the yield after the last test day.
  Duplicate test days within a lactation are resolved with ``keep="last"``.
- The estimate is the posterior mean of the curve parameters, given the records
  and the prior ``N(c0, G)``. With normal errors this mean has a closed form,
  which is why a linear system is solved (``numpy.linalg.solve``) instead of
  running an iterative or sampling-based fit. ``c0``, ``G`` and ``R_k`` are
  estimated from reference data and treated as known (empirical Bayes). Without
  the ``G^-1`` terms the equations would reduce to generalized least squares, in
  which the cow is not shrunk towards the standard curve.
- The order of the test days does not influence the result.
- A lactation without any valid record returns the yields of the standard curve
  (``c_hat = c0``).
- The estimated parameters can also be used to derive peak yield, day of peak
  yield, persistency and expected test-day yields (Schaeffer and Jamrozik, 1996).
- Not yet implemented: the (approximate) reliability of the predictions, which
  the guideline derives from the inverse of ``X'R^-1X + G^-1``.

References
----------
Schaeffer, L. R., and Jamrozik, J. (1996). Multiple-trait prediction of
lactation yields for dairy cows. Journal of Dairy Science, 79(11), 2044-2055.
https://www.sciencedirect.com/science/article/pii/S0022030296765785

ICAR (International Committee for Animal Recording). Guidelines, Procedure 2:
Computing Lactation Yield, Section 2: Cattle Milk Recording,
Multiple-Trait Procedure (MTP).
https://www.icar.org/Guidelines/02-Procedure-2-Computing-Lactation-Yield.pdf

Wilmink, J. B. M. (1987). Adjustment of test-day milk, fat and protein yield for
age, season and stage of lactation. Livestock Production Science, 16, 335-348.

Henderson, C. R. (1984). Applications of Linear Models in Animal Breeding.
University of Guelph, Guelph, ON, Canada.

Author: Meike van Leerdam,
Date: 17-12-2026
Last update: 17-Dec-2026
"""

from collections.abc import Mapping
from typing import cast

import numpy as np
import pandas as pd

from lactationcurve.preprocessing import standardize_lactation_columns
from lactationcurve.preprocessing.validate_and_standardize import (
    normalize_lactation_column_name,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Order of the traits in all vectors and matrices.
TRAITS: tuple[str, ...] = ("milk", "fat", "protein", "scs")

#: Number of Wilmink parameters (A, B, C) per trait.
N_PARAMETERS_PER_TRAIT = 3

#: Decay constant of the Wilmink function, ``exp(-0.05 * t)``.
WILMINK_DECAY = 0.05

#: Length of the lactation window for which the yield is predicted (days).
LACTATION_LENGTH = 305

#: Canonical names of the trait columns and the aliases that are recognized.
TRAIT_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "FatYield": (
        "FatYield",
        "Fat Yield",
        "Fat_Yield",
        "DailyFatYield",
        "Daily Fat Yield",
        "Fat",
        "FatKg",
        "Fat kg",
        "Fat (kg)",
    ),
    "ProteinYield": (
        "ProteinYield",
        "Protein Yield",
        "Protein_Yield",
        "DailyProteinYield",
        "Daily Protein Yield",
        "Protein",
        "ProteinKg",
        "Protein kg",
        "Protein (kg)",
    ),
    "SCS": (
        "SCS",
        "Somatic Cell Score",
        "SomaticCellScore",
        "Somatic_Cell_Score",
    ),
}

#: Output column for each trait, in the order of ``TRAITS``.
RESULT_COLUMNS: tuple[str, ...] = (
    "LactationMilkYield",
    "LactationFatYield",
    "LactationProteinYield",
    "LactationSCS",
)

# Standard-curve parameters c0 of the ICAR example: Ontario Holstein,
# 25 months old at calving, calving in June. Order: milk (A, B, C),
# fat (A, B, C), protein (A, B, C), SCS (A, B, C).
STANDARD_LC_PARAMETERS = np.array(
    [
        27.533957,
        -0.024306,
        -2.996587,
        0.874776,
        -0.000044,
        0.172253,
        0.801297,
        -0.000208,
        -0.109917,
        2.042824,
        0.001917,
        0.997263,
    ]
)

# Inverse G^-1 (12 x 12) of the (co)variance matrix of the curve parameters
# between cows, as published in the ICAR guideline. It is the same for all cows
# of the same breed. Only covariances between the same parameter of different
# traits are non-zero.
INVERSE_PARAMETER_COVARIANCE = np.array(
    [
        [0.1071767, 0.0, 0.0, -0.136926, 0.0, 0.0, -3.277253, 0.0, 0.0, 0.0159958, 0.0, 0.0],
        [0.0, 7715.8655, 0.0, 0.0, -17488.1, 0.0, 0.0, -216515.9, 0.0, 0.0, 2036.696, 0.0],
        [0.0, 0.0, 0.0081987, 0.0, 0.0, -0.01643, 0.0, 0.0, -0.2011, 0.0, 0.0, 0.002507],
        [-0.136926, 0.0, 0.0, 23.298605, 0.0, 0.0, -18.22036, 0.0, 0.0, 0.1014891, 0.0, 0.0],
        [0.0, -17488.1, 0.0, 0.0, 1758757.0, 0.0, 0.0, -1261220.0, 0.0, 0.0, 8337.366, 0.0],
        [0.0, 0.0, -0.01643, 0.0, 0.0, 1.235102, 0.0, 0.0, -0.585594, 0.0, 0.0, -0.00712],
        [-3.277253, 0.0, 0.0, -18.22036, 0.0, 0.0, 135.02387, 0.0, 0.0, -0.425106, 0.0, 0.0],
        [0.0, -216515.9, 0.0, 0.0, -1261220.0, 0.0, 0.0, 8761798.3, 0.0, 0.0, -29796.5, 0.0],
        [0.0, 0.0, -0.2011, 0.0, 0.0, -0.585594, 0.0, 0.0, 7.648804, 0.0, 0.0, -0.04183],
        [0.0159958, 0.0, 0.0, 0.1014891, 0.0, 0.0, -0.425106, 0.0, 0.0, 0.2667083, 0.0, 0.0],
        [0.0, 2036.696, 0.0, 0.0, 8337.366, 0.0, 0.0, -29796.5, 0.0, 0.0, 18672.44, 0.0],
        [0.0, 0.0, 0.002507, 0.0, 0.0, -0.00712, 0.0, 0.0, -0.04183, 0.0, 0.0, 0.021171],
    ]
)

# Regression coefficients (b0, b1, b2) of the residual (co)variances on the
# day in milk t: r_ij(t) = b0 + b1 * t + b2 * t^2. Keys are the trait pairs
# (M = milk, F = fat, P = protein, S = SCS). Holstein values, ICAR guideline.
RESIDUAL_COEFFICIENTS: dict[str, tuple[float, float, float]] = {
    "MM": (71.0752, -0.281201, 0.0004977),
    "MF": (2.4365, -0.013274, 0.0000302),
    "MP": (2.0504, -0.008286, 0.0000163),
    "MS": (-1.7993, 0.013209, -0.000056),
    "FF": (0.1312, -0.000725, 0.000001586),
    "FP": (0.0739, -0.000386, 0.000000926),
    "FS": (-0.0386, 0.000292, -0.000001796),
    "PP": (0.066, -0.000267, 0.0000005636),
    "PS": (-0.0404, 0.000369, -0.000001743),
    "SS": (3.0404, -0.000083, -0.000006105),
}

_TRAIT_INDEX = {"M": 0, "F": 1, "P": 2, "S": 3}


# ---------------------------------------------------------------------------
# Building blocks of the mixed-model equations
# ---------------------------------------------------------------------------


def wilmink_curve(parameters: np.ndarray, days_in_milk: np.ndarray | int | float) -> np.ndarray:
    """Evaluate the Wilmink curve ``A + B*t + C*exp(-0.05*t)`` for all four traits.

    Args:
        parameters: Vector of 12 curve parameters in the order milk (A, B, C),
            fat (A, B, C), protein (A, B, C) and SCS (A, B, C).
        days_in_milk: A day or an array of days in milk ``t``.

    Returns:
        Array of shape ``(4, n_days)`` with the daily values of milk, fat,
        protein and SCS (in that order) for each day in ``days_in_milk``.

    Raises:
        ValueError: If ``parameters`` does not have 12 elements.
    """
    parameters = np.asarray(parameters, dtype=float)
    if parameters.shape != (12,):
        raise ValueError(
            "parameters must be a vector of 12 values (3 Wilmink parameters x 4 traits)."
        )

    t = np.atleast_1d(np.asarray(days_in_milk, dtype=float))
    a, b, c = (parameters[i::N_PARAMETERS_PER_TRAIT][:, None] for i in range(3))
    return a + b * t[None, :] + c * np.exp(-WILMINK_DECAY * t)[None, :]


def build_incidence_matrix(days_in_milk: float) -> np.ndarray:
    """Construct the incidence matrix ``X_k`` of one test day.

    Each trait has a row ``[1, t, exp(-0.05 t)]`` in its own block of three
    columns, so ``X_k @ c`` returns the four curve values on day ``t``.

    Args:
        days_in_milk: Day in milk ``t`` of the test day.

    Returns:
        A ``(4, 12)`` NumPy array.
    """
    t = float(days_in_milk)
    row = np.array([1.0, t, np.exp(-WILMINK_DECAY * t)])
    incidence = np.zeros((len(TRAITS), len(TRAITS) * N_PARAMETERS_PER_TRAIT))
    for trait_idx in range(len(TRAITS)):
        start = trait_idx * N_PARAMETERS_PER_TRAIT
        incidence[trait_idx, start : start + N_PARAMETERS_PER_TRAIT] = row
    return incidence


def build_residual_covariance(
    days_in_milk: float,
    residual_coefficients: Mapping[str, tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Construct the residual (co)variance matrix ``R_k`` of one test day.

    Element ``ij`` is ``b0_ij + b1_ij * t + b2_ij * t^2``.

    Args:
        days_in_milk: Day in milk ``t`` of the test day.
        residual_coefficients: Mapping from trait pair (``"MM"``, ``"MF"``, ...,
            ``"SS"``) to the coefficients ``(b0, b1, b2)``. Defaults to
            ``RESIDUAL_COEFFICIENTS``.

    Returns:
        A symmetric ``(4, 4)`` NumPy array in the order milk, fat, protein, SCS.

    Raises:
        ValueError: If a trait pair is missing from ``residual_coefficients``.
    """
    coefficients = RESIDUAL_COEFFICIENTS if residual_coefficients is None else residual_coefficients
    t = float(days_in_milk)
    covariance = np.zeros((len(TRAITS), len(TRAITS)))
    for pair, (b0, b1, b2) in coefficients.items():
        i, j = _TRAIT_INDEX[pair[0]], _TRAIT_INDEX[pair[1]]
        covariance[i, j] = covariance[j, i] = b0 + b1 * t + b2 * t * t

    missing = [pair for pair in RESIDUAL_COEFFICIENTS if pair not in coefficients]
    if missing:
        raise ValueError(f"residual_coefficients lacks the trait pairs: {', '.join(missing)}.")
    return covariance


def invert_residual_covariance(residual_covariance: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Invert ``R_k`` for the traits that were recorded on a test day.

    The inverse is the regular inverse of the sub-matrix of the observed
    traits; the rows and columns of unobserved traits are zero (Schaeffer and
    Jamrozik, 1996). This is what lets the MTP accommodate test days where, for
    example, only milk and SCS were recorded.

    Args:
        residual_covariance: ``(4, 4)`` residual (co)variance matrix ``R_k``.
        observed: Boolean vector of length 4, ``True`` for recorded traits.

    Returns:
        A ``(4, 4)`` array: the zero-padded inverse of ``R_k``.

    Raises:
        ValueError: If the sub-matrix of the observed traits is not invertible.
    """
    observed = np.asarray(observed, dtype=bool)
    inverse = np.zeros_like(residual_covariance, dtype=float)
    if not observed.any():
        return inverse

    try:
        inverse[np.ix_(observed, observed)] = np.linalg.inv(
            residual_covariance[np.ix_(observed, observed)]
        )
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "The residual (co)variance matrix of the recorded traits is not invertible."
        ) from error
    return inverse


# ---------------------------------------------------------------------------
# Single lactation
# ---------------------------------------------------------------------------


def _validate_inputs(
    standard_lc_parameters: np.ndarray,
    inverse_parameter_covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert the standard-curve inputs to float arrays."""
    c0 = np.asarray(standard_lc_parameters, dtype=float)
    g_inverse = np.asarray(inverse_parameter_covariance, dtype=float)
    if c0.shape != (12,):
        raise ValueError("standard_lc_parameters must be a vector of 12 values.")
    if g_inverse.shape != (12, 12):
        raise ValueError("inverse_parameter_covariance must be a 12 x 12 matrix.")
    return c0, g_inverse


def _prepare_lactation(lactation: pd.DataFrame) -> pd.DataFrame:
    """Return a single lactation restricted to valid records on days 1..305.

    The result has the columns ``DaysInMilk``, ``MilkingYield``, ``FatYield``,
    ``ProteinYield`` and ``SCS`` (absent traits are filled with ``NaN``), is
    sorted by day and has one record per day (last record is kept).
    """
    prepared = lactation.copy()
    for column in ("MilkingYield", "FatYield", "ProteinYield", "SCS"):
        if column not in prepared.columns:
            prepared[column] = np.nan

    prepared = prepared.loc[
        prepared["DaysInMilk"].between(1, LACTATION_LENGTH) & np.isfinite(prepared["DaysInMilk"])
    ]
    prepared = prepared.drop_duplicates(subset=["DaysInMilk"], keep="last")
    return prepared.sort_values("DaysInMilk")


def estimate_lactation_curve_parameters(
    lactation: pd.DataFrame,
    standard_lc_parameters: np.ndarray = STANDARD_LC_PARAMETERS,
    inverse_parameter_covariance: np.ndarray = INVERSE_PARAMETER_COVARIANCE,
    residual_coefficients: Mapping[str, tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Estimate the 12 Wilmink parameters ``c_hat`` of one lactation.

    Solves the mixed-model equations

        (sum X'R^-1 X + G^-1) c_hat = sum X'R^-1 y + G^-1 c0

    over all test days of the lactation. The solution is the posterior mean of the
    curve parameters given the records and the prior ``N(c0, G)`` (empirical Bayes /
    BLUP), computed in closed form. Traits that are not recorded on a test day
    (``NaN``) are ignored on that day.

    Args:
        lactation: Records of one lactation with the columns ``DaysInMilk`` and
            ``MilkingYield`` and optionally ``FatYield``, ``ProteinYield`` and
            ``SCS``.
        standard_lc_parameters: Standard-curve parameters ``c0`` (12 values).
        inverse_parameter_covariance: ``G^-1`` (12 x 12).
        residual_coefficients: Coefficients of the residual (co)variance
            regressions. Defaults to ``RESIDUAL_COEFFICIENTS``.

    Returns:
        A NumPy vector of 12 parameters in the order milk (A, B, C), fat
        (A, B, C), protein (A, B, C), SCS (A, B, C). Without valid records this
        equals ``standard_lc_parameters``.

    Raises:
        ValueError: If the standard-curve inputs have the wrong shape or the
            equations cannot be solved.
    """
    c0, g_inverse = _validate_inputs(standard_lc_parameters, inverse_parameter_covariance)
    records = _prepare_lactation(lactation)

    left_hand_side = g_inverse.copy()
    right_hand_side = g_inverse @ c0

    trait_columns = ["MilkingYield", "FatYield", "ProteinYield", "SCS"]
    for day, *values in records[["DaysInMilk", *trait_columns]].itertuples(index=False):
        y = np.array(values, dtype=float)
        observed = np.isfinite(y)
        if not observed.any():
            continue

        incidence = build_incidence_matrix(day)
        r_inverse = invert_residual_covariance(
            build_residual_covariance(day, residual_coefficients), observed
        )
        y = np.where(observed, y, 0.0)

        left_hand_side += incidence.T @ r_inverse @ incidence
        right_hand_side += incidence.T @ r_inverse @ y

    try:
        return np.linalg.solve(left_hand_side, right_hand_side)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "The multiple-trait equations are singular and cannot be solved."
        ) from error


def multiple_trait_method_single_lactation(
    lactation: pd.DataFrame,
    standard_lc_parameters: np.ndarray = STANDARD_LC_PARAMETERS,
    inverse_parameter_covariance: np.ndarray = INVERSE_PARAMETER_COVARIANCE,
    residual_coefficients: Mapping[str, tuple[float, float, float]] | None = None,
) -> dict[str, float]:
    """Predict the 305-day yields of milk, fat, protein and SCS for one lactation.

    The Wilmink parameters are estimated with
    :func:`estimate_lactation_curve_parameters` and the curve is summed over
    days 1..305. SCS is returned as the average daily SCS (the sum divided by
    305), as prescribed by the ICAR guideline.

    By default this function uses the standard-curve inputs of the ICAR example
    (Holstein). It is also possible to provide your own ``c0``, ``G^-1`` and
    residual coefficients, for example for another breed or parity.

    Args:
        lactation: Records of one lactation with the columns ``DaysInMilk`` and
            ``MilkingYield`` and optionally ``FatYield``, ``ProteinYield`` and
            ``SCS`` (``NaN`` = not recorded).
        standard_lc_parameters: Standard-curve parameters ``c0`` (12 values).
        inverse_parameter_covariance: ``G^-1`` (12 x 12).
        residual_coefficients: Coefficients of the residual (co)variance
            regressions. Defaults to ``RESIDUAL_COEFFICIENTS``.

    Returns:
        Dictionary with the keys ``LactationMilkYield``, ``LactationFatYield``,
        ``LactationProteinYield`` (kg) and ``LactationSCS`` (average daily SCS).
    """
    parameters = estimate_lactation_curve_parameters(
        lactation,
        standard_lc_parameters,
        inverse_parameter_covariance,
        residual_coefficients,
    )
    days = np.arange(1, LACTATION_LENGTH + 1)
    daily_values = wilmink_curve(parameters, days)

    totals = daily_values.sum(axis=1)
    totals[TRAITS.index("scs")] /= LACTATION_LENGTH
    return {column: float(total) for column, total in zip(RESULT_COLUMNS, totals, strict=True)}


# ---------------------------------------------------------------------------
# Multiple lactations
# ---------------------------------------------------------------------------


def _rename_trait_columns(
    df: pd.DataFrame,
    fat_yield_col: str | None,
    protein_yield_col: str | None,
    scs_col: str | None,
) -> pd.DataFrame:
    """Map fat, protein and SCS columns to their canonical names.

    A column that is explicitly requested but not found raises a
    ``ValueError``; a trait without a matching column is simply left out.
    """
    requested = {"FatYield": fat_yield_col, "ProteinYield": protein_yield_col, "SCS": scs_col}
    columns_by_name = {normalize_lactation_column_name(col): col for col in reversed(df.columns)}

    rename: dict[str, str] = {}
    for canonical, explicit in requested.items():
        if explicit:
            match = columns_by_name.get(normalize_lactation_column_name(explicit))
            if match is None:
                raise ValueError(f"Column '{explicit}' was not found.")
        else:
            match = next(
                (
                    columns_by_name[normalize_lactation_column_name(alias)]
                    for alias in TRAIT_COLUMN_ALIASES[canonical]
                    if normalize_lactation_column_name(alias) in columns_by_name
                ),
                None,
            )
        if match is not None:
            rename[match] = canonical

    return df.rename(columns=rename)


def multiple_trait_method(
    df: pd.DataFrame,
    standard_lc_parameters: np.ndarray | None = None,
    inverse_parameter_covariance: np.ndarray | None = None,
    residual_coefficients: Mapping[str, tuple[float, float, float]] | None = None,
    days_in_milk_col: str | None = None,
    milking_yield_col: str | None = None,
    fat_yield_col: str | None = None,
    protein_yield_col: str | None = None,
    scs_col: str | None = None,
    test_id_col: str | None = None,
    default_test_id: int = 0,
    lactation_start_grace_period: int = 4,
) -> pd.DataFrame:
    """Apply the Multiple-Trait Procedure to one or more lactations.

    Column names are standardized with the same preprocessing as the other
    305-day methods: ``DaysInMilk``, ``MilkingYield`` and ``TestId`` follow
    :func:`lactationcurve.preprocessing.standardize_lactation_columns`; fat,
    protein and SCS are optional extra columns. Records after day 305 are
    excluded.

    Without the standard-curve inputs, the defaults of the ICAR example
    (Holstein) are used.

    Args:
        df: Input observations. If ``TestId`` is missing, all rows are treated
            as one lactation. Fat and protein in kg, SCS unit-less.
        standard_lc_parameters: Standard-curve parameters ``c0`` (12 values).
            Defaults to ``STANDARD_LC_PARAMETERS``.
        inverse_parameter_covariance: ``G^-1`` (12 x 12). Defaults to
            ``INVERSE_PARAMETER_COVARIANCE``.
        residual_coefficients: Coefficients of the residual (co)variance
            regressions. Defaults to ``RESIDUAL_COEFFICIENTS``.
        days_in_milk_col: Optional input column name for days in milk. If
            provided, it is mapped to ``DaysInMilk``.
        milking_yield_col: Optional input column name for milk yield. If
            provided, it is mapped to ``MilkingYield``.
        fat_yield_col: Optional input column name for fat yield (kg). If
            provided, it is mapped to ``FatYield``.
        protein_yield_col: Optional input column name for protein yield (kg).
            If provided, it is mapped to ``ProteinYield``.
        scs_col: Optional input column name for the somatic cell score. If
            provided, it is mapped to ``SCS``.
        test_id_col: Optional input column name for lactation/test identifier.
            If provided, it is mapped to ``TestId``.
        default_test_id: Fallback test id used when no test-id column is
            available.
        lactation_start_grace_period: Exclude records with DIM less than or
            equal to this value. Defaults to 4 days; set to 0 to keep all
            records from the start of lactation.

    Returns:
        Dataframe with the columns ``TestId``, ``LactationMilkYield``,
        ``LactationFatYield``, ``LactationProteinYield`` (all in kg) and
        ``LactationSCS`` (average daily SCS over 305 days).

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If a requested column is not found or the standard-curve
            inputs have the wrong shape.

    Examples:
        >>> import pandas as pd
        >>> records = pd.DataFrame(
        ...     {
        ...         "DaysInMilk": [15, 54, 188, 250],
        ...         "MilkingYield": [28.8, 29.2, 23.7, 20.8],
        ...         "FatYield": [None, 1.12, 0.97, None],
        ...         "ProteinYield": [None, 0.87, 0.78, None],
        ...         "SCS": [3.130, 2.463, 2.157, 2.619],
        ...     }
        ... )
        >>> result = multiple_trait_method(records)
        >>> round(result.loc[0, "LactationMilkYield"])
        7456
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    c0, g_inverse = _validate_inputs(
        STANDARD_LC_PARAMETERS if standard_lc_parameters is None else standard_lc_parameters,
        INVERSE_PARAMETER_COVARIANCE
        if inverse_parameter_covariance is None
        else inverse_parameter_covariance,
    )

    df = _rename_trait_columns(df, fat_yield_col, protein_yield_col, scs_col)
    df = standardize_lactation_columns(
        df,
        days_in_milk_col=days_in_milk_col,
        milking_yield_col=milking_yield_col,
        test_id_col=test_id_col,
        default_test_id=default_test_id,
        max_dim=LACTATION_LENGTH,
        use_yield_after_max_dim=False,
        lactation_start_grace_period=lactation_start_grace_period,
    )

    results = []
    for test_id, lactation in df.groupby("TestId"):
        prediction = multiple_trait_method_single_lactation(
            cast(pd.DataFrame, lactation),
            c0,
            g_inverse,
            residual_coefficients,
        )
        results.append({"TestId": test_id, **prediction})

    return pd.DataFrame(results, columns=["TestId", *RESULT_COLUMNS])


# demo function so I can see if this script runs as expected


def demo() -> None:
    """Run the worked example of the ICAR guideline (Table 5)."""
    example = pd.DataFrame(
        {
            "TestId": [1, 1, 1, 1],
            "DaysInMilk": [15, 54, 188, 250],
            "MilkingYield": [28.8, 29.2, 23.7, 20.8],
            "FatYield": [np.nan, 1.12, 0.97, np.nan],
            "ProteinYield": [np.nan, 0.87, 0.78, np.nan],
            "SCS": [3.130, 2.463, 2.157, 2.619],
        }
    )

    print("ICAR example (published: 7456 kg milk, 301 kg fat, 239 kg protein, SCS 2.477):")
    print(multiple_trait_method(example).round(3))


if __name__ == "__main__":
    demo()
