"""
ICAR Test Interval Method for accumulated lactation yield.

Purpose
-------
This module implements the ICAR Test Interval Method (Procedure 2,
Section 2) to compute cumulative milk yield from test-day records.

Method Summary
--------------
Calculate total milk yield over a lactation by summing three parts:
        - First test-day milk yield multiplied by the number of days between
            calving and the first test day.
        - Trapezoidal integration between consecutive test days (the average of
            two consecutive yields multiplied by the interval length).
        - Last test-day milk yield multiplied by the number of days from the last
            test day to the end of the calculation window. Or when available,
            the next test date after the calculation window should be used to
            calculate the average production in the remaining period,
            multiplied by the remaning number of days until the end
            of the calculation window.

Formula:

    MY = I0*M1
         + I1*(M1 + M2)/2
         + I2*(M2 + M3)/2
         + ...
         + I(n-1)*(M(n-1) + Mn)/2
         + In*Mn

Where:
- ``MY``: total milk yield over the lactation window.
- ``M1, M2, ..., Mn``: milk yield measured in the 24 hours of each test day.
- ``I1, I2, ..., I(n-1)``: interval lengths (days) between consecutive test days.
- ``I0``: days from lactation start (calving) to first test day.
- ``In``: days from last test day to the end of the calculation window (e.g., DIM 305).


Key Entry Points
----------------
- ``test_interval_method``: Computes cumulative lactation milk yield per
    ``TestId`` using start, interval, and end segments.


Column Flexibility
------------------
The function accepts several case-insensitive column name aliases and can
create a default ``TestId`` if one is missing. Recognized aliases:

- Days in Milk: `["daysinmilk", "dim", "testday"]`
- Milk Yield: `["milkingyield", "testdaymilkyield", "milkyield", "yield"]`
- Test Id: `["animalid", "testid", "id"]`

It is also possible to provide your own column names so the function
can be applied to dataframes with different column naming conventions.

Returns a DataFrame with columns: ``["TestId", "LactationMilkYield"]``.

Notes
-----
- Units: DIM (days in milk) is measured in days,
    and milk yield can be in kg or lb. The
    output stays in the same unit as the input.
- Records with ``DIM > max_dim`` are excluded before computation.
- This method's main strength is its ease of use and simplicity.
- Its main disadvantage is that it does not account for the shape of the
    lactation curve, which can lead to underestimation of total yield,
    especially for lactations with few test days or irregular patterns.
    Outliers in test-day records can also have a large influence on the final
    result.
- When a full lactation is known (i.e., test days up to DIM 305),
this method will give a higher cumulative milk yield then the sum off all test days,
because of the way the start and end contributions are calculated.
- This method gives the same result as the Fleischmann method,
which is formulated differently but mathematically equivalent.
- Measurements in the first few days after calving are not representative
of the lactation and should be excluded from the calculation.
The default is 4 days following the ICAR guidelines.

Reference
---------
Sargent, F. D., V. H. Lyton, and 0. G. Wall, J r . 1968. Test interval method of
calculating Dairy Herd Improvement Association records. J. Dairy Sci. 51:170.

Author: Meike van Leerdam
Date: 07-31-2025
Last update: 22-May-2026
"""

import pandas as pd

from lactationcurve.preprocessing import standardize_lactation_columns


def test_interval_method(
    df: pd.DataFrame,
    days_in_milk_col: str | None = None,
    milking_yield_col: str | None = None,
    test_id_col: str | None = None,
    default_test_id: int = 0,
    max_dim: int = 305,
    use_yield_after_max_dim: bool = True,
    lactation_start_grace_period: int = 4,
) -> pd.DataFrame:
    """Compute total lactation milk yield using the ICAR Test Interval Method.

    The method applies:
    - First test day milk yield from calving to the first test day,
    - Trapezoidal integration between consecutive test days,
    - Last test day milk yield from the last test day to DIM = max_dim (default = 305).

    Args:
        df (pd.DataFrame): Input DataFrame with at least DaysInMilk and
            MilkingYield columns, plus an optional TestId column. Column names
            can be provided explicitly or matched via known aliases.
        days_in_milk_col (str | None): Optional column name override for
            DaysInMilk.
        milking_yield_col (str | None): Optional column name override for
            MilkingYield.
        test_id_col (str | None): Optional column name override for TestId.
        default_test_id (int): Value used to create a default TestId column if
            one is missing.
        max_dim (int): Lactation length used to calculate cumulative
            production. The default is 305 days.
            When ``use_yield_after_max_dim`` is True, the first yield after
            ``max_dim`` is retained to calculate production through the cutoff.
        use_yield_after_max_dim (bool): If True, the yield after max_dim is used to
            calculate an average production in the remaining period. If False,
            yields after max_dim are not used.
        lactation_start_grace_period (int): Number of days after calving that
            are not considered for cumulative yield becuase the colostrum is
            not representative for the lactation.
            The default is 4 days folowing the ICAR guidelines.

    Returns:
        pd.DataFrame: Two-column DataFrame with
            - "TestId": identifier per lactation,
            - "LactationMilkYield": computed total milk yield over the
              specified window.

    Raises:
        ValueError: If required columns (DaysInMilk or MilkingYield) cannot be found.

    Notes:
        - Records with DIM < lactation_start_grace_period are excluded before computation.
        - At least two data points per TestId are required for trapezoidal integration;
          otherwise the lactation is skipped.
    """

    # Standardize columns and optionally keep the first yield after max_dim.
    df = standardize_lactation_columns(
        df,
        days_in_milk_col=days_in_milk_col,
        milking_yield_col=milking_yield_col,
        test_id_col=test_id_col,
        default_test_id=default_test_id,
        max_dim=max_dim,
        use_yield_after_max_dim=use_yield_after_max_dim,
        lactation_start_grace_period=lactation_start_grace_period,
    )

    result = []

    # Iterate over each lactation
    for lactation in df["TestId"].unique():
        lactation_df = pd.DataFrame(df[df["TestId"] == lactation])

        # Sort by DaysInMilk ascending
        lactation_df.sort_values(by="DaysInMilk", ascending=True, inplace=True)

        if len(lactation_df) < 2:
            print(f"Skipping TestId {lactation}: not enough data points for interpolation.")
            continue

        # Split the records into those inside the window and (optionally) the first
        # record after the window. The record after the window is ONLY used for the
        # end contribution; it must not take part in the trapezoidal sum, otherwise
        # the period up to max_dim is counted twice.
        within = lactation_df[lactation_df["DaysInMilk"] <= max_dim].copy()
        after = lactation_df[lactation_df["DaysInMilk"] > max_dim].head(1)

        if within.empty:
            print(f"Skipping TestId {lactation}: no test days within {max_dim} days.")
            continue

        last = within.iloc[-1]

        # End contribution
        if use_yield_after_max_dim and not after.empty:
            # Average of the last test inside the window and the first test after it,
            # multiplied by the days remaining until the end of the window.
            avg_production_remaining = (last["MilkingYield"] + after.iloc[0]["MilkingYield"]) / 2
            remaining_days = max_dim - last["DaysInMilk"]
            MYend = avg_production_remaining * remaining_days
        else:
            # No usable record after the window: carry the last yield forward.
            MYend = (max_dim - last["DaysInMilk"]) * last["MilkingYield"]

        # Start contribution
        start = within.iloc[0]
        MY0 = start["DaysInMilk"] * start["MilkingYield"]

        # Intermediate trapezoidal contributions (inside the window only)
        within["width"] = within["DaysInMilk"].diff().shift(-1)
        within["avg_yield"] = (within["MilkingYield"] + within["MilkingYield"].shift(-1)) / 2
        within["trapezoid_area"] = within["width"] * within["avg_yield"]

        total_intermediate = within["trapezoid_area"].sum()

        total_yield = MY0 + total_intermediate + MYend
        result.append((lactation, total_yield))

    return pd.DataFrame(result, columns=pd.Index(["TestId", "LactationMilkYield"]))


# to prevent pytest from trying to collect this function as a test
test_interval_method.__test__ = False
