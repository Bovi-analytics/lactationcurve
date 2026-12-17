"""Test suite for best-prediction utilities and 305-day yield estimation.

This module validates core helpers and end-to-end prediction behavior for the
best-prediction implementation in ``lactationcurve.characteristics.best_predict``.

Test Categories:
    - TestUtilityFunctions: matrix-building, preprocessing, covariance helpers.
    - TestPredictionFunctions: single-lactation and multi-lactation prediction.
    - TestIntegration: real-file smoke and leave-one-id-out fit checks.

Usage:
    Run all tests::

        pytest tests/lactationcurve/test_best_predict.py -v

    Run specific marker::

        pytest tests/lactationcurve/test_best_predict.py -m utility -v
        pytest tests/lactationcurve/test_best_predict.py -m integration -v

Author:
    Meike van Leerdam and copilot
"""

from typing import cast

import numpy as np
import pandas as pd
import pytest

from lactationcurve.characteristics import best_predict as best_predict_module
from lactationcurve.characteristics.best_predict import (
    COV_MATRIX,
    STANDARD_CURVE,
    best_predict_method,
    best_predict_method_single_lactation,
    build_covariance_matrix,
    center_lactation_data,
    fit_standard_lc,
    pivot_milk_recordings_to_matrix,
    preprocess_measured_data,
)
from lactationcurve.preprocessing import standardize_lactation_columns


@pytest.fixture
def standard_curve() -> np.ndarray:
    """Return a simple flat standard curve used in deterministic unit tests."""
    return np.full(305, 10.0)


@pytest.fixture
def identity_covariance() -> np.ndarray:
    """Return identity covariance matrix used in deterministic unit tests."""
    return np.eye(305)


@pytest.fixture
def constant_yield_df() -> pd.DataFrame:
    """Return two complete 10 kg/day reference lactations with notebook headers."""
    return pd.DataFrame(
        {
            "TestId": np.repeat([1, 2], 305),
            "days_in_milk": np.tile(np.arange(1, 306), 2),
            "milk_yield": 10.0,
        }
    )


@pytest.mark.utility
class TestUtilityFunctions:
    """Test helper behavior used by best prediction."""

    def test_pivot_milk_recordings_to_matrix_enforces_fixed_305_grid(self):
        """Pivoted matrix should always use two dimensions and 305 columns."""
        df = pd.DataFrame(
            {
                "TestId": [1, 1, 2],
                "DaysInMilk": [1, 3, 1],
                "MilkingYield": [10.0, 12.0, 8.0],
            }
        )

        matrix = pivot_milk_recordings_to_matrix(df)

        assert matrix.shape == (2, 305)
        assert matrix[0, 0] == 10.0
        assert np.isnan(matrix[0, 1])
        assert matrix[0, 2] == 12.0
        assert matrix[1, 0] == 8.0

    def test_preprocess_measured_data_returns_305_series_for_valid_days(self, standard_curve):
        """Preprocess should return day-indexed 305-length deviation vector."""
        lactation = pd.DataFrame(
            {
                "DaysInMilk": [1, 10],
                "MilkingYield": [11.0, 8.0],
            }
        )

        corrected = preprocess_measured_data(lactation, standard_curve)

        assert len(corrected) == 305
        assert corrected.index.min() == 1
        assert corrected.index.max() == 305
        assert corrected.loc[1] == 1.0
        assert corrected.loc[10] == -2.0
        assert float(corrected.sum()) == -1.0

    def test_preprocess_measured_data_raises_for_out_of_range_days(self, standard_curve):
        """DIM above 305 should fail because indexing exceeds standard curve."""
        lactation = pd.DataFrame(
            {
                "DaysInMilk": [1, 306],
                "MilkingYield": [11.0, 20.0],
            }
        )

        with pytest.raises(IndexError):
            preprocess_measured_data(lactation, standard_curve)

    def test_build_covariance_matrix_matches_ar1_structure(self):
        """AR(1) covariance helper should match known small matrix values."""
        cov = build_covariance_matrix(rho=0.5, size=4)

        expected = np.array(
            [
                [1.0, 0.5, 0.25, 0.125],
                [0.5, 1.0, 0.5, 0.25],
                [0.25, 0.5, 1.0, 0.5],
                [0.125, 0.25, 0.5, 1.0],
            ]
        )

        assert np.allclose(cov, expected)
        assert np.allclose(cov, cov.T)
        assert np.allclose(np.diag(cov), np.ones(4))

    @pytest.mark.parametrize(
        ("day_mean_method", "expected"),
        [
            ("standard_lc", [[2.0, np.nan], [-2.0, 2.0]]),
            ("data", [[2.0, np.nan], [-2.0, 0.0]]),
        ],
    )
    def test_center_lactation_data_preserves_missing_values(self, day_mean_method, expected):
        """Both centering strategies retain missing records."""
        milk_matrix = np.array([[12.0, np.nan], [8.0, 14.0]])
        standard_curve = np.array([10.0, 12.0])

        centered = center_lactation_data(milk_matrix, standard_curve, day_mean_method)

        np.testing.assert_allclose(centered, expected, equal_nan=True)

    def test_standardize_lactation_columns_keeps_first_yield_after_max_dim(self):
        """Standardization should retain the first post-cutoff yield by default."""
        df = pd.DataFrame(
            {
                "animalid": [7, 7, 7],
                "dim": [1, 305, 306],
                "milk_yield": [10.0, 11.0, 12.0],
            }
        )

        standardized = standardize_lactation_columns(df)

        assert list(standardized.columns) == ["TestId", "DaysInMilk", "MilkingYield"]
        assert len(standardized) == 3
        assert standardized["TestId"].tolist() == [7, 7, 7]
        assert standardized["DaysInMilk"].tolist() == [1, 305, 306]
        assert standardized["MilkingYield"].tolist() == [10.0, 11.0, 12.0]

    def test_standardize_lactation_columns_keeps_next_post_cutoff_per_id(self):
        """The next chronological yield is retained independently for each lactation."""
        df = pd.DataFrame(
            {
                "TestId": [1, 1, 1, 1, 2, 2, 2],
                "DaysInMilk": [310, 280, 307, 307, 330, 300, 320],
                "MilkingYield": [31.0, 28.0, 30.7, 30.8, 33.0, 30.0, 32.0],
            }
        )

        standardized = standardize_lactation_columns(df, max_dim=305)

        assert standardized["TestId"].tolist() == [1, 1, 2, 2]
        assert standardized["DaysInMilk"].tolist() == [280, 307, 300, 320]
        assert standardized["MilkingYield"].tolist() == [28.0, 30.7, 30.0, 32.0]

    def test_standardize_lactation_columns_strict_cutoff_when_disabled(self):
        """Disabling post-cutoff yields preserves the strict DIM cutoff."""
        df = pd.DataFrame(
            {
                "TestId": [1, 1, 1],
                "DaysInMilk": [280, 305, 306],
                "MilkingYield": [28.0, 30.5, 30.6],
            }
        )

        standardized = standardize_lactation_columns(df, max_dim=305, use_yield_after_max_dim=False)

        assert standardized["DaysInMilk"].tolist() == [280, 305]

    def test_standardize_lactation_columns_accepts_human_readable_headers(self):
        """Standardization should tolerate common uploaded milk-recording headers."""
        df = pd.DataFrame(
            {
                "Cow ID": ["cow1", "cow1"],
                "Days in Milk": [10, 20],
                "Milk Yield (kg)": [25.5, 28.0],
            }
        )

        standardized = standardize_lactation_columns(df)

        assert list(standardized.columns) == ["TestId", "DaysInMilk", "MilkingYield"]
        assert standardized["TestId"].tolist() == ["cow1", "cow1"]
        assert standardized["DaysInMilk"].tolist() == [10, 20]
        assert standardized["MilkingYield"].tolist() == [25.5, 28.0]


class TestPredictionFunctions:
    """Test prediction behavior for single and multiple lactations."""

    def test_best_predict_method_single_lactation_uses_cumulative_sum_adjustment(
        self, standard_curve, identity_covariance
    ):
        """One positive residual with identity covariance should shift total by 1."""
        lactation = pd.DataFrame(
            {
                "DaysInMilk": [1],
                "MilkingYield": [11.0],
            }
        )

        predicted = best_predict_method_single_lactation(
            lactation,
            standard_curve,
            identity_covariance,
        )

        assert predicted == 3051.0

    def test_best_predict_method_single_lactation_empty_returns_standard_curve_sum(
        self, standard_curve, identity_covariance
    ):
        """If no valid DIM in 1..305 exists, prediction should equal baseline sum."""
        lactation = pd.DataFrame(
            {
                "DaysInMilk": [0, 400],
                "MilkingYield": [11.0, 12.0],
            }
        )

        predicted = best_predict_method_single_lactation(
            lactation,
            standard_curve,
            identity_covariance,
        )

        assert predicted == pytest.approx(float(np.sum(standard_curve)))

    def test_best_predict_method_single_lactation_duplicate_days_keep_last(
        self, standard_curve, identity_covariance
    ):
        """Duplicate DIM records should use the last value before prediction."""
        lactation = pd.DataFrame(
            {
                "DaysInMilk": [1, 1],
                "MilkingYield": [9.0, 11.0],
            }
        )

        predicted = best_predict_method_single_lactation(
            lactation,
            standard_curve,
            identity_covariance,
        )

        assert predicted == 3051.0

    def test_best_predict_method_does_not_mutate_input_dataframe_without_testid(
        self, standard_curve, identity_covariance
    ):
        """Main API should not mutate caller dataframe when creating TestId."""
        df = pd.DataFrame(
            {
                "DaysInMilk": [1, 2],
                "MilkingYield": [11.0, 12.0],
            }
        )
        original_columns = list(df.columns)

        result = best_predict_method(
            df,
            standard_lc=standard_curve,
            covariance_matrix=identity_covariance,
            lactation_start_grace_period=0,
        )

        assert list(df.columns) == original_columns
        assert list(result.columns) == ["TestId", "LactationMilkYield"]
        assert len(result) == 1

    def test_best_predict_method_accepts_alias_column_names(
        self, standard_curve, identity_covariance
    ):
        """Main API should standardize aliased input columns before prediction."""
        df = pd.DataFrame(
            {
                "animalid": [5, 5],
                "dim": [1, 2],
                "milk_yield": [11.0, 12.0],
                "ignored": ["x", "y"],
            }
        )

        result = best_predict_method(
            df,
            standard_lc=standard_curve,
            covariance_matrix=identity_covariance,
            lactation_start_grace_period=0,
        )

        assert list(result.columns) == ["TestId", "LactationMilkYield"]
        assert result["TestId"].tolist() == [5]
        assert result["LactationMilkYield"].iloc[0] == 3053.0

    def test_best_predict_method_uses_defaults_when_no_curve_or_covariance_passed(self):
        """Omitting the fit flag agrees with False and the explicit package defaults."""
        df = pd.DataFrame(
            {
                "DaysInMilk": [10, 20],
                "MilkingYield": [11.0, 12.0],
            }
        )

        result = best_predict_method(df)
        explicit_false = best_predict_method(df, fit_standard_lc_from_data=False)
        explicit_defaults = best_predict_method(
            df, standard_lc=STANDARD_CURVE, covariance_matrix=COV_MATRIX
        )

        assert list(result.columns) == ["TestId", "LactationMilkYield"]
        assert result["TestId"].tolist() == [0]
        assert np.isfinite(result["LactationMilkYield"]).all()
        pd.testing.assert_frame_equal(result, explicit_false)
        pd.testing.assert_frame_equal(result, explicit_defaults)

    def test_best_predict_method_applies_grace_period_by_default(self):
        """The default excludes DIM <= 4, while zero keeps those records."""
        df = pd.DataFrame(
            {
                "DaysInMilk": [1, 4, 5],
                "MilkingYield": [100.0, 90.0, 15.0],
            }
        )
        standard_curve = np.full(305, 10.0)
        covariance = np.eye(305)

        default_grace = best_predict_method(
            df, standard_lc=standard_curve, covariance_matrix=covariance
        )
        no_grace = best_predict_method(
            df,
            standard_lc=standard_curve,
            covariance_matrix=covariance,
            lactation_start_grace_period=0,
        )

        assert default_grace["LactationMilkYield"].iloc[0] == pytest.approx(3055.0)
        assert no_grace["LactationMilkYield"].iloc[0] == pytest.approx(3225.0)

    def test_best_predict_method_fit_from_reference_requires_reference_df(self):
        """Requesting a fit with no reference should report the missing argument."""
        df = pd.DataFrame({"DaysInMilk": [1, 2], "MilkingYield": [11.0, 12.0]})

        with pytest.raises(
            ValueError,
            match=r"^Provide reference_df to fit your own standard lactation curve\.$",
        ):
            best_predict_method(df, fit_standard_lc_from_data=True, reference_df=None)

    @pytest.mark.parametrize("fit_standard_lc_from_data", [False, True])
    def test_best_predict_method_rejects_string_reference_df(self, fit_standard_lc_from_data):
        """Reference data must be a pandas DataFrame."""
        df = pd.DataFrame({"DaysInMilk": [1, 2], "MilkingYield": [11.0, 12.0]})

        with pytest.raises(TypeError, match=r"^reference_df must be a pandas DataFrame\.$"):
            best_predict_method(
                df,
                fit_standard_lc_from_data=fit_standard_lc_from_data,
                reference_df=cast(pd.DataFrame, "cowsarefun"),
            )

    def test_best_predict_method_complete_target_returns_observed_sum(self, constant_yield_df):
        """A complete target includes DIM 305 and reproduces the observed total."""
        df = pd.DataFrame(
            {
                "TestId": 7,
                "days_in_milk": np.arange(1, 306),
                "milk_yield": STANDARD_CURVE,
            }
        )

        result = best_predict_method(
            df,
            days_in_milk_col="days_in_milk",
            milking_yield_col="milk_yield",
            test_id_col="TestId",
            fit_standard_lc_from_data=True,
            reference_df=constant_yield_df,
            lactation_start_grace_period=0,
        )

        assert result["TestId"].tolist() == [7]
        assert result["LactationMilkYield"].iloc[0] == pytest.approx(10466.480522, rel=0, abs=1e-3)

    @pytest.mark.parametrize("fit_standard_lc_from_data", [False, True])
    def test_best_predict_method_fits_reference_curve_and_projects_sparse_deviations(
        self,
        monkeypatch,
        constant_yield_df,
        standard_curve,
        identity_covariance,
        fit_standard_lc_from_data,
    ):
        """Route the fitted inputs into prediction and check the projected yields."""
        df = pd.DataFrame(
            {
                "TestId": [7, 7, 8],
                "days_in_milk": [5, 30, 305],
                "milk_yield": [14.0, 8.0, 13.0],
            }
        )
        identity_covariance[4, 304] = identity_covariance[304, 4] = 0.5
        expected_reference_df = standardize_lactation_columns(
            constant_yield_df,
            days_in_milk_col="days_in_milk",
            milking_yield_col="milk_yield",
            test_id_col="TestId",
            lactation_start_grace_period=4,
        )
        assert expected_reference_df["DaysInMilk"].min() == 5
        assert expected_reference_df["DaysInMilk"].max() == 305
        fit_calls = []

        def fit_curve(reference_df):
            fit_calls.append("curve")
            pd.testing.assert_frame_equal(reference_df, expected_reference_df)
            return standard_curve

        def fit_covariance(reference_df, standard_lc):
            fit_calls.append("covariance")
            pd.testing.assert_frame_equal(reference_df, expected_reference_df)
            np.testing.assert_array_equal(standard_lc, standard_curve)
            return {"B_hat": identity_covariance}

        monkeypatch.setattr(best_predict_module, "fit_standard_lc", fit_curve)
        monkeypatch.setattr(best_predict_module, "fit_autocorrelation_matrix", fit_covariance)

        result = best_predict_method(
            df,
            days_in_milk_col="days_in_milk",
            milking_yield_col="milk_yield",
            test_id_col="TestId",
            fit_standard_lc_from_data=fit_standard_lc_from_data,
            reference_df=constant_yield_df,
        )

        assert fit_calls == ["curve", "covariance"]
        assert result["TestId"].tolist() == [7, 8]
        # Baseline 3050 kg plus observed deviations and half the correlated deviation.
        assert result["LactationMilkYield"].tolist() == pytest.approx(
            [3054.0, 3054.5], rel=0, abs=1e-9
        )

    def test_best_predict_method_uses_supplied_covariance_with_reference(
        self, constant_yield_df, identity_covariance
    ):
        """Fit the baseline from the reference and use the caller's covariance."""
        df = pd.DataFrame({"TestId": [7, 7], "days_in_milk": [5, 305], "milk_yield": [14.0, 8.0]})
        identity_covariance[4, 1] = identity_covariance[1, 4] = 0.25

        result = best_predict_method(
            df,
            days_in_milk_col="days_in_milk",
            milking_yield_col="milk_yield",
            covariance_matrix=identity_covariance,
            reference_df=constant_yield_df,
        )

        fitted_curve = fit_standard_lc(
            standardize_lactation_columns(
                constant_yield_df,
                days_in_milk_col="days_in_milk",
                milking_yield_col="milk_yield",
                lactation_start_grace_period=4,
            )
        )
        day_5_deviation = 14.0 - fitted_curve[4]
        day_305_deviation = 8.0 - fitted_curve[-1]
        # Day 2 receives a quarter of the deviation observed on day 5.
        expected = fitted_curve.sum() + 1.25 * day_5_deviation + day_305_deviation
        assert result["LactationMilkYield"].iloc[0] == pytest.approx(expected, rel=0, abs=1e-8)


class TestIntegration:
    """Integration tests using real fixture files and package-provided matrices."""

    def test_best_predict_method_real_file_smoke_test(self, test_data_dir):
        """Real-file prediction with provided covariance should be finite and stable."""
        full_lac_single = pd.read_csv(test_data_dir / "l2_anim2_herd654.csv")
        full_lac_single = full_lac_single.rename(columns={"TestDayMilkYield": "MilkingYield"})

        result = best_predict_method(full_lac_single)

        assert not result.empty
        assert "LactationMilkYield" in result.columns
        assert np.isfinite(result["LactationMilkYield"]).all()
        assert result["LactationMilkYield"].iloc[0] == pytest.approx(10803.67105754)

    def test_best_predict_method_fitted_covariance_returns_target_lactation(
        self, reference_lactations: pd.DataFrame
    ):
        """Fit-from-reference mode should fit covariance without replacing target data."""
        test_day_df = reference_lactations
        training_data = test_day_df.loc[test_day_df["TestId"] != 1].copy()
        target_data = test_day_df.loc[test_day_df["TestId"] == 1].copy()

        result_cov = best_predict_method(
            target_data,
            days_in_milk_col="DaysInMilk",
            milking_yield_col="MilkingYield",
            fit_standard_lc_from_data=True,
            reference_df=training_data,
        )

        assert result_cov["TestId"].tolist() == [1]
        assert np.isfinite(float(result_cov["LactationMilkYield"].iloc[0]))
