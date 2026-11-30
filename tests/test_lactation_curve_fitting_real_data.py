"""Numerical and API regression tests for the lactation curve fitting module."""

import csv
import io
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests
from numpy.testing import assert_allclose, assert_array_equal

from lactationcurve.fitting import lactation_curve_fitting as fitting

DATA_PATH = Path(__file__).parent / "test_data" / "l2_anim2_herd654.csv"
USA_URL = "https://milkbot.com/fitLactation"
EU_URL = (
    "https://europe-west1-numeric-analogy-337601.cloudfunctions.net/milkBot-fitter/fitLactation"
)
API_PARAMS = {"scale": 53.0, "ramp": 22.0, "offset": -0.8, "decay": 0.003}
FITTED_MODELS = {
    "wood": ((18, 0.31, 0.0048), 0.01),
    "wilmink": ((45, -0.07, -19, -0.05), 1e-5),
    "ali_schaeffer": ((45, -12, -3, 3, -1), 1e-5),
    "fischer": ((47, 0.085, 0.13), 1e-5),
    "milkbot": ((56, 25, -2, 0.003), 0.35),
}
# Last observed DIM, requested lactation length, expected number of predictions.
PREDICTION_HORIZON_CASES = (
    (179, None, 305),
    (430, None, 430),
    (179, "MaX", 179),
    (305, "max", 305),
    (430, "MAX", 430),
    (430, 240, 240),
    (430, 305, 305),
    (430, 400, 400),
    (179, 250, 250),
    (179, 400, 400),
    (350, 400, 400),
)
CHEN_PRIORS = {
    1: {
        "scale": (34.11, 7),
        "ramp": (29.96, 3),
        "decay": (0.001835, 0.000738),
        "offset": (-0.5, 0.02),
    },
    2: {
        "scale": (44.26, 9.57),
        "ramp": (22.52, 3),
        "decay": (0.002745, 0.000979),
        "offset": (-0.78, 0.07),
    },
    3: {
        "scale": (48.41, 10.66),
        "ramp": (22.54, 8.724),
        "decay": (0.002997, 0.000972),
        "offset": (0.0, 0.03),
    },
}


def load_real_lactation():
    """Read measured days and yields without changing or filtering them."""
    with DATA_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    dim = np.array([int(row["DaysInMilk"]) for row in rows])
    milk = np.array([float(row["TestDayMilkYield"]) for row in rows])
    return dim, milk


def root_mean_square_error(observed, predicted):
    return np.sqrt(np.mean(np.square(observed - predicted)))


def expected_milkbot_yield(dim):
    return [
        API_PARAMS["scale"]
        * (1 - math.exp((API_PARAMS["offset"] - day) / API_PARAMS["ramp"]) / 2)
        * math.exp(-API_PARAMS["decay"] * day)
        for day in dim
    ]


class ModelEquationTests(unittest.TestCase):
    def test_model_equations_for_scalar_and_vector_dim(self):
        exp = math.exp
        log = math.log
        cases = (
            (fitting.wood_model, (20, 0.25, 0.004), lambda t: 20 * t**0.25 * exp(-0.004 * t)),
            (
                fitting.wilmink_model,
                (50, -0.07, -20, -0.025),
                lambda t: 50 - 0.07 * t - 20 * exp(-0.025 * t),
            ),
            (
                fitting.ali_schaeffer_model,
                (45, -10, -3, 4, -1.8),
                lambda t: (
                    45
                    - 10 * t / 305
                    - 3 * (t / 305) ** 2
                    + 4 * log(305 / t)
                    - 1.8 * log(305 / t) ** 2
                ),
            ),
            (
                fitting.fischer_model,
                (48, 0.09, 0.13),
                lambda t: 48 - 0.09 * t - 48 * exp(-0.13 * t),
            ),
            (
                fitting.milkbot_model,
                (53, 22, -0.8, 0.003),
                lambda t: expected_milkbot_yield([t])[0],
            ),
            (fitting.brody_model, (45, 0.003), lambda t: 45 * exp(-0.003 * t)),
            (
                fitting.sikka_model,
                (30, 0.012, 0.0001),
                lambda t: 30 * exp(0.012 * t - 0.0001 * t**2),
            ),
            (
                fitting.nelder_model,
                (0.1, 0.02, 0.00008),
                lambda t: t / (0.1 + 0.02 * t + 0.00008 * t**2),
            ),
            (fitting.dhanoa_model, (18, 55, 0.005), lambda t: 18 * t**0.275 * exp(-0.005 * t)),
            (
                fitting.emmans_model,
                (50, 0.06, 0.004, 0.4),
                lambda t: 50 * exp(-exp(0.4 - 0.06 * t) - 0.004 * t),
            ),
            (
                fitting.hayashi_model,
                (0.15, 50, 200, 0.7),
                lambda t: 50 * (exp(-t / 200) - exp(-t / 30)),
            ),
            (
                fitting.rook_model,
                (52, 15, 6, 0.003),
                lambda t: 52 * (6 + t) / (21 + t) * exp(-0.003 * t),
            ),
            (
                fitting.dijkstra_model,
                (23, 0.08, 0.07, 0.003),
                lambda t: 23 * exp(-0.08 * math.expm1(-0.07 * t) / 0.07 - 0.003 * t),
            ),
            (
                fitting.prasad_model,
                (48, -0.04, -0.0001, -14),
                lambda t: 48 - 0.04 * t - 0.0001 * t**2 - 14 / t,
            ),
        )
        dim = np.array([1, 34, 127, 305])
        for model, params, expected in cases:
            with self.subTest(model=model.__name__):
                assert_allclose(model(dim, *params), [expected(day) for day in dim], rtol=1e-12)
                self.assertAlmostEqual(float(model(34, *params)), expected(34), places=11)

    def test_wilmink_accepts_list_and_uses_default_k(self):
        assert_allclose(
            fitting.wilmink_model([1, 40, 305], 45, -0.07, -19),
            [45 - 0.07 * day - 19 * math.exp(-0.05 * day) for day in (1, 40, 305)],
        )

    def test_objectives_and_signed_residuals(self):
        dim = np.array([12, 61, 218])
        residuals = np.array([-3.0, 0.0, 2.0])
        wood_params = (18, 0.31, 0.0048)
        wood_yield = fitting.wood_model(dim, *wood_params)
        milkbot_params = (53, 22, -0.8, 0.003)
        milkbot_yield = fitting.milkbot_model(dim, *milkbot_params)
        self.assertAlmostEqual(fitting.wood_objective(wood_params, dim, wood_yield + residuals), 13)
        self.assertAlmostEqual(
            fitting.milkbot_objective(milkbot_params, dim, milkbot_yield + residuals), 13
        )
        assert_allclose(
            fitting.residuals_milkbot(milkbot_params, dim, milkbot_yield + residuals), residuals
        )


class FrequentistFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dim, cls.milk = load_real_lactation()

    def test_recovers_noise_free_curves(self):
        dim = np.arange(1, 306, 3)
        prediction_days = np.arange(1, 306)
        for model, (params, tolerance) in FITTED_MODELS.items():
            with self.subTest(model=model):
                equation = getattr(fitting, f"{model}_model")
                milk = equation(dim, *params)
                result = fitting.get_lc_parameters(dim, milk, model=model)
                self.assertIsInstance(result, tuple)
                self.assertEqual(len(result), len(params))
                self.assertTrue(np.isfinite(result).all())
                if model == "wilmink":
                    self.assertEqual(result[-1], -0.05)
                predicted = fitting.fit_lactation_curve(dim, milk, model=model)
                self.assertEqual(predicted.shape, (305,))
                assert_allclose(predicted, equation(prediction_days, *result), rtol=1e-10)
                assert_allclose(
                    predicted, equation(prediction_days, *params), atol=tolerance, rtol=0
                )

    def test_fits_full_430_day_observed_lactation(self):
        self.assertEqual(len(self.dim), 430)
        assert_array_equal(self.dim, np.arange(1, 431))
        for model in FITTED_MODELS:
            with self.subTest(model=model):
                predicted = fitting.fit_lactation_curve(self.dim, self.milk, model=model)
                self.assertEqual(predicted.shape, (430,))
                self.assertTrue(np.isfinite(predicted).all())
                self.assertGreater(float(predicted.min()), 0)
                self.assertLess(root_mean_square_error(self.milk, predicted), 4.5)

    def test_weekly_fits_predict_held_out_real_observations(self):
        train = self.dim % 7 == 1
        for model in FITTED_MODELS:
            with self.subTest(model=model):
                predicted = fitting.fit_lactation_curve(
                    self.dim[train], self.milk[train], model=model
                )
                holdout = (~train) & (self.dim <= self.dim[train].max())
                observed = self.milk[holdout]
                rmse = root_mean_square_error(observed, predicted[self.dim[holdout] - 1])
                baseline_rmse = root_mean_square_error(observed, self.milk[train].mean())
                self.assertLess(rmse, 0.5 * baseline_rmse)

    def test_shortening_lactation_discards_late_records(self):
        cutoff = 240
        within = self.dim <= cutoff
        late_outlier_milk = np.where(within, self.milk, 10_000)
        days = np.arange(1, cutoff + 1)
        for model in FITTED_MODELS:
            with self.subTest(model=model):
                predicted = fitting.fit_lactation_curve(
                    self.dim, late_outlier_milk, model=model, lactation_length=cutoff
                )
                expected = fitting.get_lc_parameters(
                    self.dim[within], self.milk[within], model=model
                )
                truncated = fitting.get_lc_parameters(
                    self.dim, late_outlier_milk, model=model, lactation_length=cutoff
                )
                equation = getattr(fitting, f"{model}_model")
                assert_allclose(truncated, expected, rtol=1e-10)
                self.assertEqual(predicted.shape, (cutoff,))
                assert_allclose(predicted, equation(days, *expected), rtol=1e-10)

    def test_prediction_horizon_for_each_frequentist_model(self):
        for model in FITTED_MODELS:
            equation = getattr(fitting, f"{model}_model")
            for last_record, requested, horizon in PREDICTION_HORIZON_CASES:
                with self.subTest(model=model, last_record=last_record, lactation_length=requested):
                    observed = self.dim <= last_record
                    predicted = fitting.fit_lactation_curve(
                        self.dim[observed],
                        self.milk[observed],
                        model=model,
                        lactation_length=requested,
                    )
                    self.assertEqual(predicted.shape, (horizon,))
                    fitted_records = self.dim <= min(last_record, horizon)
                    params = fitting.get_lc_parameters(
                        self.dim[fitted_records], self.milk[fitted_records], model=model
                    )
                    days = np.arange(1, horizon + 1)
                    assert_allclose(predicted, equation(days, *params), rtol=1e-10)

    def test_milkbot_least_squares_recovers_parameters_and_fits_real_data(self):
        dim = np.arange(1, 306, 5)
        expected = (54.0, 28.0, -2.0, 0.003)
        milk = fitting.milkbot_model(dim, *expected)
        assert_allclose(fitting.get_lc_parameters_least_squares(dim, milk), expected, rtol=1e-6)
        actual_params = fitting.get_lc_parameters_least_squares(self.dim, self.milk)
        self.assertIsInstance(actual_params, tuple)
        self.assertEqual(len(actual_params), 4)
        real_fit = fitting.milkbot_model(self.dim, *actual_params)
        self.assertLess(root_mean_square_error(self.milk, real_fit), 4.0)

    def test_parameter_fitters_handle_max_and_least_squares_truncation(self):
        for fit_parameters in (
            fitting.get_lc_parameters_least_squares,
            fitting.get_lc_parameters,
        ):
            with self.subTest(fitter=fit_parameters.__name__):
                assert_array_equal(
                    fit_parameters(self.dim, self.milk, model="milkbot", lactation_length="MAX"),
                    fit_parameters(self.dim, self.milk, model="milkbot"),
                )
        within = self.dim <= 240
        assert_array_equal(
            fitting.get_lc_parameters_least_squares(self.dim, self.milk, lactation_length=240),
            fitting.get_lc_parameters_least_squares(self.dim[within], self.milk[within]),
        )

    def test_public_fit_normalizes_options_and_drops_nonfinite_pairs(self):
        expected = fitting.fit_lactation_curve(self.dim, self.milk)
        mixed_dim = np.r_[self.dim, [np.nan, 700, np.inf, 701]]
        mixed_milk = np.r_[self.milk, [40.0, np.inf, 50.0, np.nan]]
        actual = fitting.fit_lactation_curve(
            mixed_dim.tolist(), mixed_milk.tolist(), model=" WOOD ", fitting="Frequentist"
        )
        assert_array_equal(actual, expected)

    def test_public_fit_rejects_invalid_inputs(self):
        valid_dim = [1, 20, 50, 90]
        valid_milk = [25, 36, 40, 34]
        cases = (
            (valid_dim, [25], {}, "same length"),
            ([1, np.nan], [25, 40], {}, "At least two"),
            (valid_dim, valid_milk, {"fitting": "unsupported"}, "Fitting method"),
            (valid_dim, valid_milk, {"lactation_length": "short"}, "lactation_length"),
            (valid_dim, valid_milk, {"milk_unit": "grams"}, "milk_unit"),
        )
        for dim, milk, options, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                fitting.fit_lactation_curve(dim, milk, **options)

    def test_unknown_frequentist_model(self):
        with self.assertRaisesRegex(Exception, "^Unknown model$"):
            fitting.fit_lactation_curve(self.dim, self.milk, model="unknown")
        with self.assertRaisesRegex(ValueError, "^Unknown model: unknown$"):
            fitting.get_lc_parameters(self.dim, self.milk, model="unknown")

    def test_public_fit_reports_missing_parameters_for_each_model(self):
        labels = {
            "wood": "Wood",
            "wilmink": "Wilmink",
            "ali_schaeffer": "Ali & Schaeffer",
            "fischer": "Fischer",
            "milkbot": "MilkBot",
        }
        with patch.object(fitting, "get_lc_parameters", return_value=None):
            for model, label in labels.items():
                with (
                    self.subTest(model=model),
                    self.assertRaisesRegex(
                        AssertionError, f"Failed to fit {label} model parameters"
                    ),
                ):
                    fitting.fit_lactation_curve(self.dim, self.milk, model=model)


class BayesianFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dim, cls.milk = load_real_lactation()

    def test_public_bayesian_fit_uses_api_coefficients_and_prediction_horizon(self):
        for last_record, requested, horizon in PREDICTION_HORIZON_CASES:
            with self.subTest(lactation_length=requested, last_record=last_record):
                observed = self.dim <= last_record
                response = Mock()
                response.json.return_value = {"fittedParams": API_PARAMS}
                with patch.object(fitting.requests, "post", return_value=response) as post:
                    predicted = fitting.fit_lactation_curve(
                        self.dim[observed],
                        self.milk[observed],
                        model=" MILKBOT ",
                        fitting="Bayesian",
                        key="fake-key",
                        lactation_length=requested,
                    )
                self.assertEqual(predicted.shape, (horizon,))
                assert_allclose(
                    predicted, expected_milkbot_yield(range(1, horizon + 1)), rtol=1e-12
                )
                post.assert_called_once()
                self.assertEqual(post.call_args.args, (USA_URL,))
                payload = post.call_args.kwargs["json"]
                points = payload["lactation"]["points"]
                fitted_records = self.dim <= min(last_record, horizon)
                expected_points = [
                    {"dim": int(day), "milk": float(milk)}
                    for day, milk in zip(self.dim[fitted_records], self.milk[fitted_records])
                ]
                self.assertEqual(points, expected_points)
                self.assertNotIn("priors", payload)
                response.raise_for_status.assert_called_once_with()

    def test_api_request_sorts_pairs_and_sets_region_options_and_custom_priors(self):
        priors = fitting.build_prior(51, 6, 25, 3, 0.003, 0.001, -0.7, 0.03, se_milk=3)
        response = Mock()
        response.json.return_value = {"params": API_PARAMS}
        with patch.object(fitting.requests, "post", return_value=response) as post:
            result = fitting.bayesian_fit_milkbot_single_lactation(
                [90, 5, 31, np.nan],
                [40, 25, 42, 999],
                key="fake-key",
                parity="2",
                breed="j",
                continent="eu",
                custom_priors=priors,
                milk_unit="lb",
            )
        post.assert_called_once_with(
            EU_URL,
            headers={"Content-Type": "application/json", "X-API-KEY": "fake-key"},
            json={
                "lactation": {
                    "lacKey": "single_lactation_fit",
                    "breed": "J",
                    "parity": 2,
                    "points": [
                        {"dim": 5, "milk": 25.0},
                        {"dim": 31, "milk": 42.0},
                        {"dim": 90, "milk": 40.0},
                    ],
                },
                "options": {
                    "returnInputData": False,
                    "returnPath": False,
                    "returnDiscriminatorPath": False,
                    "preferredMilkUnit": "lb",
                },
                "priors": priors,
            },
        )
        self.assertIsNot(post.call_args.kwargs["json"]["priors"], priors)
        self.assertEqual(result, {**API_PARAMS, "nPoints": 3})

    def test_api_request_attaches_chen_priors(self):
        response = Mock()
        response.json.return_value = {"fittedParams": API_PARAMS}
        with patch.object(fitting.requests, "post", return_value=response) as post:
            fitting.bayesian_fit_milkbot_single_lactation(
                [1, 40, 80],
                [25, 42, 37],
                key="fake-key",
                parity=2,
                custom_priors="chen",
            )
        self.assertEqual(
            post.call_args.kwargs["json"]["priors"],
            {
                **{name: {"mean": mean, "sd": sd} for name, (mean, sd) in CHEN_PRIORS[2].items()},
                "milkUnit": "kg",
                "seMilk": 4,
            },
        )

    def test_bayesian_fit_rejects_missing_api_key_unsupported_model_and_metadata(self):
        options = {"fitting": "bayesian", "model": "milkbot", "key": "fake-key"}
        cases = (
            ({"key": None}, Exception, "Key needed"),
            ({"model": "wood"}, Exception, "only implemented for milkbot"),
            ({"parity": None}, AssertionError, "parity is required"),
            ({"breed": None}, AssertionError, "breed is required"),
            ({"continent": None}, AssertionError, "continent is required"),
        )
        with patch.object(fitting.requests, "post") as post:
            for overrides, error, message in cases:
                with self.subTest(overrides=overrides), self.assertRaisesRegex(error, message):
                    fitting.fit_lactation_curve(self.dim, self.milk, **(options | overrides))
            post.assert_not_called()

    def test_chen_priors_require_parity(self):
        with patch.object(fitting.requests, "post") as post:
            with self.assertRaisesRegex(AssertionError, "parity is required for Chen priors"):
                fitting.bayesian_fit_milkbot_single_lactation(
                    [1, 40],
                    [25, 42],
                    key="fake-key",
                    parity=None,
                    custom_priors="CHEN",
                )
            post.assert_not_called()

    def test_http_error_is_raised_before_response_is_parsed(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("503 unavailable")
        with patch.object(fitting.requests, "post", return_value=response):
            with self.assertRaisesRegex(requests.HTTPError, "503 unavailable"):
                fitting.bayesian_fit_milkbot_single_lactation([1, 40], [25, 42], key="fake-key")
        response.json.assert_not_called()

    def test_unexpected_milkbot_response_raises(self):
        response = Mock()
        response.json.return_value = {"message": "missing parameters"}
        with patch.object(fitting.requests, "post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "Unexpected MilkBot response format"):
                fitting.bayesian_fit_milkbot_single_lactation([1, 40], [25, 42], key="fake-key")

    def test_get_milkbot_version_prints_response(self):
        response = Mock()
        response.json.return_value = {"version": "test-version"}
        stdout = io.StringIO()
        with (
            patch.object(fitting.requests, "get", return_value=response) as get,
            redirect_stdout(stdout),
        ):
            fitting.get_milkbot_version()
        get.assert_called_once_with(url="https://milkbot.com/version")
        self.assertEqual(stdout.getvalue(), "{'version': 'test-version'}\n")


class PriorTests(unittest.TestCase):
    def test_prior_builder_preserves_distinct_parameter_values_and_default_noise(self):
        expected = {
            "scale": {"mean": 50, "sd": 8},
            "ramp": {"mean": 24, "sd": 5},
            "decay": {"mean": 0.003, "sd": 0.001},
            "offset": {"mean": -0.8, "sd": 0.04},
            "seMilk": 4,
        }
        self.assertEqual(fitting.build_prior(50, 8, 24, 5, 0.003, 0.001, -0.8, 0.04), expected)
        self.assertEqual(
            fitting.build_prior(50, 8, 24, 5, 0.003, 0.001, -0.8, 0.04, se_milk=2.5),
            expected | {"seMilk": 2.5},
        )

    def test_chen_priors_for_all_parity_groups(self):
        for parity, group in ((1, 1), (2, 2), (3, 3), (7, 3)):
            with self.subTest(parity=parity):
                expected = {
                    name: {"mean": mean, "sd": sd}
                    for name, (mean, sd) in CHEN_PRIORS[group].items()
                }
                self.assertEqual(
                    fitting.get_chen_priors(parity), expected | {"seMilk": 4, "milkUnit": "kg"}
                )
