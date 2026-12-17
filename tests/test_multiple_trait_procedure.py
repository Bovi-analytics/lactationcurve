"""Test suite for the Multiple-Trait Procedure (MTP) and 305-day yield estimation.

This module validates the building blocks and the end-to-end prediction of the
multiple-trait procedure in
``lactationcurve.characteristics.multiple_trait_procedure``. The reference values
come from the worked example of the ICAR guideline (Procedure 2, Section 2,
Table 5) and the accompanying Excel implementation, based on
Schaeffer and Jamrozik (1996).

Test Categories:
    - TestUtilityFunctions: Wilmink curve, incidence and residual matrices.
    - TestPredictionFunctions: single-lactation estimation and prediction.
    - TestMultipleTraitMethod: dataframe workflow, preprocessing and output.
    - TestErrorHandling: input validation.

Usage:
    Run all tests::

        pytest tests/test_multiple_trait_procedure.py -v

    Run specific marker::

        pytest tests/test_multiple_trait_procedure.py -m utility -v
        pytest tests/test_multiple_trait_procedure.py -m integration -v

Author:
    Meike van Leerdam and claude
"""

import numpy as np
import pandas as pd
import pytest

from lactationcurve.characteristics import multiple_trait_procedure as mtp_module
from lactationcurve.characteristics.multiple_trait_procedure import (
    INVERSE_PARAMETER_COVARIANCE,
    RESIDUAL_COEFFICIENTS,
    RESULT_COLUMNS,
    STANDARD_LC_PARAMETERS,
    build_incidence_matrix,
    build_residual_covariance,
    estimate_lactation_curve_parameters,
    invert_residual_covariance,
    multiple_trait_method,
    multiple_trait_method_single_lactation,
    wilmink_curve,
)

# Estimated parameters (c_hat) of the ICAR example cow, as published in the
# ICAR guideline implementation. Order: milk, fat, protein, SCS (A, B, C each).
PUBLISHED_C_HAT = np.array(
    [
        28.875659,
        -0.028768,
        -0.454583,
        0.9842104,
        -0.000124,
        0.3339813,
        0.8375506,
        -0.00034,
        -0.038198,
        2.084599,
        0.0017539,
        1.9446955,
    ]
)


@pytest.fixture
def icar_example_df() -> pd.DataFrame:
    """Return the four test days of the ICAR example (Table 5).

    Test days 1 and 4 only have milk and SCS recorded.
    """
    return pd.DataFrame(
        {
            "TestId": [1, 1, 1, 1],
            "DaysInMilk": [15, 54, 188, 250],
            "MilkingYield": [28.8, 29.2, 23.7, 20.8],
            "FatYield": [np.nan, 1.12, 0.97, np.nan],
            "ProteinYield": [np.nan, 0.87, 0.78, np.nan],
            "SCS": [3.130, 2.463, 2.157, 2.619],
        }
    )


@pytest.fixture
def identity_residuals() -> dict[str, tuple[float, float, float]]:
    """Return residual coefficients that give R_k = identity on every test day."""
    coefficients = {pair: (0.0, 0.0, 0.0) for pair in RESIDUAL_COEFFICIENTS}
    for pair in ("MM", "FF", "PP", "SS"):
        coefficients[pair] = (1.0, 0.0, 0.0)
    return coefficients


@pytest.fixture
def flat_prior() -> np.ndarray:
    """Return a practically non-informative prior (tiny G^-1)."""
    return 1e-10 * np.eye(12)


@pytest.mark.utility
class TestUtilityFunctions:
    """Test helper behavior used by the multiple-trait procedure."""

    def test_wilmink_curve_matches_hand_calculation(self):
        """Wilmink curve is A + B*t + C*exp(-0.05 t) for each trait."""
        parameters = np.arange(1.0, 13.0)  # milk A=1, B=2, C=3, fat A=4, ...

        values = wilmink_curve(parameters, np.array([10.0, 20.0]))

        assert values.shape == (4, 2)
        assert values[0, 0] == pytest.approx(1 + 2 * 10 + 3 * np.exp(-0.5))
        assert values[3, 1] == pytest.approx(10 + 11 * 20 + 12 * np.exp(-1.0))

    def test_wilmink_curve_accepts_scalar_day(self):
        """A single day returns one column."""
        assert wilmink_curve(STANDARD_LC_PARAMETERS, 15).shape == (4, 1)

    def test_wilmink_curve_standard_parameters_give_plausible_milk_yield(self):
        """The ICAR standard curve gives ~25 kg milk at peak and falls afterwards."""
        milk = wilmink_curve(STANDARD_LC_PARAMETERS, np.arange(1, 306))[0]

        assert milk.max() == pytest.approx(26.2, abs=0.2)
        assert milk[-1] < milk.max()
        assert milk.sum() == pytest.approx(7200, rel=0.01)

    def test_build_incidence_matrix_has_block_diagonal_structure(self):
        """X_k holds [1, t, exp(-0.05 t)] for each trait on the block diagonal."""
        incidence = build_incidence_matrix(15)

        assert incidence.shape == (4, 12)
        for trait in range(4):
            block = incidence[trait, 3 * trait : 3 * trait + 3]
            np.testing.assert_allclose(block, [1.0, 15.0, 0.4723666], rtol=1e-6)
            assert np.count_nonzero(incidence[trait]) == 3

    def test_build_incidence_matrix_reproduces_curve_values(self):
        """X_k @ c gives the curve values of the four traits on that day."""
        incidence = build_incidence_matrix(54)

        np.testing.assert_allclose(
            incidence @ STANDARD_LC_PARAMETERS,
            wilmink_curve(STANDARD_LC_PARAMETERS, 54)[:, 0],
        )

    def test_build_residual_covariance_is_symmetric_and_positive_definite(self):
        """R_k must be a valid covariance matrix for all days 5..305."""
        for day in (5, 15, 54, 188, 250, 305):
            covariance = build_residual_covariance(day)

            np.testing.assert_allclose(covariance, covariance.T)
            assert np.all(np.linalg.eigvalsh(covariance) > 0)

    def test_build_residual_covariance_matches_published_regression(self):
        """Element MM on day 15 follows 71.0752 - 0.281201 t + 0.0004977 t^2."""
        covariance = build_residual_covariance(15)

        assert covariance[0, 0] == pytest.approx(
            71.0752 - 0.281201 * 15 + 0.0004977 * 15**2, rel=1e-12
        )
        assert covariance[3, 3] == pytest.approx(3.0377814, rel=1e-6)

    def test_inverse_residual_covariance_matches_published_test_day_1(self):
        """Test day 1 (milk + SCS recorded) matches R^-1_1 of the ICAR example."""
        observed = np.array([True, False, False, True])

        inverse = invert_residual_covariance(build_residual_covariance(15), observed)

        assert inverse[0, 0] == pytest.approx(0.0151259, rel=1e-4)
        assert inverse[0, 3] == pytest.approx(0.0080354, rel=1e-4)
        assert inverse[3, 3] == pytest.approx(0.3334553, rel=1e-4)

    def test_inverse_residual_covariance_matches_published_test_day_2(self):
        """Test day 2 (all traits recorded) matches R^-1_2 of the ICAR example."""
        inverse = invert_residual_covariance(build_residual_covariance(54), np.ones(4, dtype=bool))

        # The guideline rounds the regression coefficients, so allow a small tolerance.
        assert inverse[0, 0] == pytest.approx(0.1685584, rel=2e-3)
        assert inverse[1, 1] == pytest.approx(26.830915, rel=2e-3)
        assert inverse[2, 2] == pytest.approx(187.18579, rel=2e-3)
        assert inverse[3, 3] == pytest.approx(0.3365425, rel=2e-3)
        assert inverse[1, 2] == pytest.approx(-17.40281, rel=2e-3)
        np.testing.assert_allclose(inverse, inverse.T)

    def test_inverse_residual_covariance_zero_pads_missing_traits(self):
        """Rows and columns of unrecorded traits stay zero."""
        observed = np.array([True, False, False, True])

        inverse = invert_residual_covariance(build_residual_covariance(100), observed)

        assert np.all(inverse[1] == 0)
        assert np.all(inverse[2] == 0)
        assert np.all(inverse[:, 1] == 0)
        assert np.all(inverse[:, 2] == 0)
        submatrix = build_residual_covariance(100)[np.ix_(observed, observed)]
        np.testing.assert_allclose(
            inverse[np.ix_(observed, observed)] @ submatrix, np.eye(2), atol=1e-12
        )

    def test_inverse_residual_covariance_without_observations_is_zero(self):
        """A test day without any trait contributes nothing."""
        inverse = invert_residual_covariance(build_residual_covariance(100), np.zeros(4, bool))

        assert np.all(inverse == 0)

    def test_default_inverse_parameter_covariance_is_symmetric(self):
        """G^-1 is a symmetric 12 x 12 matrix."""
        assert INVERSE_PARAMETER_COVARIANCE.shape == (12, 12)
        np.testing.assert_allclose(INVERSE_PARAMETER_COVARIANCE, INVERSE_PARAMETER_COVARIANCE.T)


class TestPredictionFunctions:
    """Test parameter estimation and prediction for single lactations."""

    @pytest.mark.basic
    def test_single_lactation_reproduces_icar_example(self, icar_example_df):
        """The ICAR example gives 7456 kg milk, 301 kg fat, 239 kg protein, SCS 2.477."""
        result = multiple_trait_method_single_lactation(icar_example_df)

        assert list(result) == list(RESULT_COLUMNS)
        assert round(result["LactationMilkYield"]) == 7456
        assert round(result["LactationFatYield"]) == 301
        assert round(result["LactationProteinYield"]) == 239
        assert round(result["LactationSCS"], 3) == 2.477

    @pytest.mark.basic
    def test_estimated_parameters_match_published_solution(self, icar_example_df):
        """The solution vector c_hat equals the published solution of the example."""
        c_hat = estimate_lactation_curve_parameters(icar_example_df)

        np.testing.assert_allclose(c_hat, PUBLISHED_C_HAT, rtol=3e-3)

    def test_order_of_test_days_does_not_matter(self, icar_example_df):
        """Test days do not have to be sorted."""
        shuffled = icar_example_df.iloc[[2, 0, 3, 1]]

        np.testing.assert_allclose(
            estimate_lactation_curve_parameters(shuffled),
            estimate_lactation_curve_parameters(icar_example_df),
        )

    def test_no_records_returns_standard_curve(self):
        """Without records c_hat = c0 and the totals follow from the standard curve."""
        empty = pd.DataFrame({"DaysInMilk": [], "MilkingYield": []})

        c_hat = estimate_lactation_curve_parameters(empty)
        result = multiple_trait_method_single_lactation(empty)

        np.testing.assert_allclose(c_hat, STANDARD_LC_PARAMETERS)
        expected = wilmink_curve(STANDARD_LC_PARAMETERS, np.arange(1, 306)).sum(axis=1)
        assert result["LactationMilkYield"] == pytest.approx(expected[0])
        assert result["LactationSCS"] == pytest.approx(expected[3] / 305)

    def test_records_outside_lactation_window_are_ignored(self, icar_example_df):
        """Records on day 0 or after day 305 do not change the estimate."""
        extra = pd.DataFrame(
            {
                "DaysInMilk": [0, 306, 400],
                "MilkingYield": [99.0, 1.0, 2.0],
                "FatYield": [9.0, 0.1, 0.2],
                "ProteinYield": [9.0, 0.1, 0.2],
                "SCS": [9.0, 1.0, 1.0],
            }
        )
        combined = pd.concat([icar_example_df.drop(columns="TestId"), extra])

        np.testing.assert_allclose(
            estimate_lactation_curve_parameters(combined),
            estimate_lactation_curve_parameters(icar_example_df),
        )

    def test_duplicate_days_keep_last_record(self, icar_example_df):
        """When a test day is recorded twice the last record is used."""
        duplicated = pd.concat(
            [icar_example_df.iloc[[0]].assign(MilkingYield=40.0), icar_example_df],
            ignore_index=True,
        )

        np.testing.assert_allclose(
            estimate_lactation_curve_parameters(duplicated),
            estimate_lactation_curve_parameters(icar_example_df),
        )

    def test_single_test_day_gives_finite_prediction(self):
        """MTP can predict from one record, using the standard curve as prior."""
        lactation = pd.DataFrame({"DaysInMilk": [60], "MilkingYield": [35.0]})

        result = multiple_trait_method_single_lactation(lactation)

        standard = wilmink_curve(STANDARD_LC_PARAMETERS, np.arange(1, 306)).sum(axis=1)[0]
        assert np.isfinite(result["LactationMilkYield"])
        # The cow is well above the standard curve, so the prediction rises
        assert result["LactationMilkYield"] > standard

    def test_milk_only_record_informs_fat_through_covariance(self):
        """A high milk yield shifts the fat and protein prediction via R_k and G^-1."""
        low = pd.DataFrame({"DaysInMilk": [60], "MilkingYield": [20.0]})
        high = pd.DataFrame({"DaysInMilk": [60], "MilkingYield": [40.0]})

        result_low = multiple_trait_method_single_lactation(low)
        result_high = multiple_trait_method_single_lactation(high)

        assert result_high["LactationFatYield"] != pytest.approx(result_low["LactationFatYield"])
        assert result_high["LactationMilkYield"] > result_low["LactationMilkYield"]

    def test_strong_prior_keeps_estimate_at_standard_curve(self, icar_example_df):
        """A huge G^-1 (no between-cow variation) forces c_hat towards c0."""
        c_hat = estimate_lactation_curve_parameters(
            icar_example_df,
            inverse_parameter_covariance=1e12 * np.eye(12),
        )

        np.testing.assert_allclose(c_hat, STANDARD_LC_PARAMETERS, rtol=1e-4)

    def test_flat_prior_recovers_known_curve(self, identity_residuals, flat_prior):
        """Without prior information exact Wilmink data returns the generating curve."""
        true_parameters = np.array(
            [30.0, -0.02, -4.0, 1.1, 0.0, 0.2, 0.9, -0.0003, -0.1, 2.2, 0.002, 1.5]
        )
        days = np.array([10, 40, 80, 150, 220, 290])
        curves = wilmink_curve(true_parameters, days)
        lactation = pd.DataFrame(
            {
                "DaysInMilk": days,
                "MilkingYield": curves[0],
                "FatYield": curves[1],
                "ProteinYield": curves[2],
                "SCS": curves[3],
            }
        )

        c_hat = estimate_lactation_curve_parameters(
            lactation,
            inverse_parameter_covariance=flat_prior,
            residual_coefficients=identity_residuals,
        )
        result = multiple_trait_method_single_lactation(
            lactation,
            inverse_parameter_covariance=flat_prior,
            residual_coefficients=identity_residuals,
        )

        np.testing.assert_allclose(c_hat, true_parameters, rtol=1e-5, atol=1e-6)
        expected_totals = wilmink_curve(true_parameters, np.arange(1, 306)).sum(axis=1)
        assert result["LactationMilkYield"] == pytest.approx(expected_totals[0], rel=1e-5)
        assert result["LactationSCS"] == pytest.approx(expected_totals[3] / 305, rel=1e-5)

    def test_custom_standard_curve_is_used(self, icar_example_df):
        """A different c0 gives a different prediction."""
        default = multiple_trait_method_single_lactation(icar_example_df)
        shifted = multiple_trait_method_single_lactation(
            icar_example_df,
            standard_lc_parameters=STANDARD_LC_PARAMETERS + 1.0,
        )

        assert shifted["LactationMilkYield"] != pytest.approx(default["LactationMilkYield"])


@pytest.mark.integration
class TestMultipleTraitMethod:
    """Test the dataframe-based workflow."""

    @pytest.mark.output_validation
    def test_output_structure_for_multiple_lactations(self, icar_example_df):
        """One row per TestId with the five documented columns."""
        second = icar_example_df.assign(TestId=2, MilkingYield=icar_example_df["MilkingYield"] + 5)
        df = pd.concat([icar_example_df, second], ignore_index=True)

        result = multiple_trait_method(df)

        assert list(result.columns) == ["TestId", *RESULT_COLUMNS]
        assert result["TestId"].tolist() == [1, 2]
        assert result.loc[1, "LactationMilkYield"] > result.loc[0, "LactationMilkYield"]

    def test_reproduces_icar_example(self, icar_example_df):
        """The dataframe workflow gives the published ICAR example result."""
        result = multiple_trait_method(icar_example_df)

        assert round(result.loc[0, "LactationMilkYield"]) == 7456
        assert round(result.loc[0, "LactationFatYield"]) == 301
        assert round(result.loc[0, "LactationProteinYield"]) == 239
        assert round(result.loc[0, "LactationSCS"], 3) == 2.477

    def test_accepts_alternative_column_names(self, icar_example_df):
        """Common human-readable headers are standardized automatically."""
        df = icar_example_df.rename(
            columns={
                "TestId": "Cow ID",
                "DaysInMilk": "Days in Milk",
                "MilkingYield": "Milk Yield (kg)",
                "FatYield": "Fat (kg)",
                "ProteinYield": "Protein (kg)",
                "SCS": "Somatic Cell Score",
            }
        )

        result = multiple_trait_method(df)

        assert result["TestId"].tolist() == [1]
        assert round(result.loc[0, "LactationMilkYield"]) == 7456
        assert round(result.loc[0, "LactationFatYield"]) == 301

    def test_accepts_custom_column_names(self, icar_example_df):
        """Explicit column names override the alias search."""
        df = icar_example_df.rename(
            columns={
                "TestId": "lactation",
                "DaysInMilk": "d",
                "MilkingYield": "m",
                "FatYield": "f",
                "ProteinYield": "p",
                "SCS": "s",
            }
        )

        result = multiple_trait_method(
            df,
            days_in_milk_col="d",
            milking_yield_col="m",
            fat_yield_col="f",
            protein_yield_col="p",
            scs_col="s",
            test_id_col="lactation",
        )

        assert round(result.loc[0, "LactationMilkYield"]) == 7456
        assert round(result.loc[0, "LactationProteinYield"]) == 239

    def test_default_test_id_is_created(self, icar_example_df):
        """Without a TestId column all rows form one lactation with the default id."""
        result = multiple_trait_method(icar_example_df.drop(columns="TestId"), default_test_id=7)

        assert result["TestId"].tolist() == [7]
        assert round(result.loc[0, "LactationMilkYield"]) == 7456

    def test_traits_beyond_milk_are_optional(self, icar_example_df):
        """A dataframe with milk only still returns all four predictions."""
        milk_only = icar_example_df[["TestId", "DaysInMilk", "MilkingYield"]]

        result = multiple_trait_method(milk_only)

        assert list(result.columns) == ["TestId", *RESULT_COLUMNS]
        assert result.notna().all().all()

    def test_lactation_start_grace_period_excludes_early_records(self, icar_example_df):
        """Records on or before the grace period are excluded, like in the other methods."""
        early = pd.DataFrame(
            {
                "TestId": [1],
                "DaysInMilk": [3],
                "MilkingYield": [50.0],
                "FatYield": [2.0],
                "ProteinYield": [1.5],
                "SCS": [5.0],
            }
        )
        df = pd.concat([early, icar_example_df], ignore_index=True)

        default = multiple_trait_method(df)
        no_grace = multiple_trait_method(df, lactation_start_grace_period=0)

        assert round(default.loc[0, "LactationMilkYield"]) == 7456
        assert no_grace.loc[0, "LactationMilkYield"] != pytest.approx(
            default.loc[0, "LactationMilkYield"]
        )

    def test_records_after_305_days_are_excluded(self, icar_example_df):
        """The 305-day prediction does not change with records after day 305."""
        late = pd.DataFrame(
            {
                "TestId": [1],
                "DaysInMilk": [330],
                "MilkingYield": [5.0],
                "FatYield": [0.2],
                "ProteinYield": [0.2],
                "SCS": [4.0],
            }
        )

        result = multiple_trait_method(pd.concat([icar_example_df, late], ignore_index=True))

        assert round(result.loc[0, "LactationMilkYield"]) == 7456

    def test_input_dataframe_is_not_modified(self, icar_example_df):
        """The function works on a copy of the input."""
        before = icar_example_df.copy()

        multiple_trait_method(icar_example_df)

        pd.testing.assert_frame_equal(icar_example_df, before)

    def test_empty_dataframe_returns_empty_result_with_columns(self):
        """No records returns an empty frame with the expected columns."""
        empty = pd.DataFrame({"TestId": [], "DaysInMilk": [], "MilkingYield": []})

        result = multiple_trait_method(empty)

        assert result.empty
        assert list(result.columns) == ["TestId", *RESULT_COLUMNS]

    def test_module_defaults_are_used_when_inputs_are_omitted(self, icar_example_df):
        """Passing the defaults explicitly gives the same result as omitting them."""
        explicit = multiple_trait_method(
            icar_example_df,
            standard_lc_parameters=mtp_module.STANDARD_LC_PARAMETERS,
            inverse_parameter_covariance=mtp_module.INVERSE_PARAMETER_COVARIANCE,
            residual_coefficients=mtp_module.RESIDUAL_COEFFICIENTS,
        )

        pd.testing.assert_frame_equal(explicit, multiple_trait_method(icar_example_df))


@pytest.mark.errorhandling
class TestErrorHandling:
    """Test input validation."""

    def test_non_dataframe_raises_type_error(self):
        """The dataframe workflow requires a pandas DataFrame."""
        with pytest.raises(TypeError, match="DataFrame"):
            multiple_trait_method([1, 2, 3])  # type: ignore[arg-type]

    def test_missing_required_columns_raise_value_error(self):
        """Days in milk and milk yield are required."""
        with pytest.raises(ValueError, match="No lactation column found"):
            multiple_trait_method(pd.DataFrame({"foo": [1], "bar": [2]}))

    def test_unknown_requested_trait_column_raises_value_error(self, icar_example_df):
        """An explicitly requested column that does not exist is an error."""
        with pytest.raises(ValueError, match="'missing_fat' was not found"):
            multiple_trait_method(icar_example_df, fat_yield_col="missing_fat")

    def test_wrong_shape_of_standard_parameters_raises_value_error(self, icar_example_df):
        """c0 must have 12 values."""
        with pytest.raises(ValueError, match="12 values"):
            multiple_trait_method(icar_example_df, standard_lc_parameters=np.ones(9))

    def test_wrong_shape_of_inverse_covariance_raises_value_error(self, icar_example_df):
        """G^-1 must be 12 x 12."""
        with pytest.raises(ValueError, match="12 x 12"):
            multiple_trait_method(icar_example_df, inverse_parameter_covariance=np.eye(9))

    def test_incomplete_residual_coefficients_raise_value_error(self, icar_example_df):
        """All ten trait pairs are needed to build R_k."""
        incomplete = {pair: coef for pair, coef in RESIDUAL_COEFFICIENTS.items() if pair != "SS"}

        with pytest.raises(ValueError, match="SS"):
            multiple_trait_method(icar_example_df, residual_coefficients=incomplete)

    def test_wilmink_curve_wrong_parameter_length_raises_value_error(self):
        """The curve needs 12 parameters."""
        with pytest.raises(ValueError, match="12 values"):
            wilmink_curve(np.ones(3), 10)

    def test_singular_residual_covariance_raises_value_error(self):
        """A singular R_k for the recorded traits cannot be inverted."""
        with pytest.raises(ValueError, match="not invertible"):
            invert_residual_covariance(np.zeros((4, 4)), np.ones(4, dtype=bool))
