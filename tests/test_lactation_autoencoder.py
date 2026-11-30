"""Tests for the lactation autoencoder (lactationcurve.fitting.lactation_autoencoder).

The reference outputs in test_data/autoencoder/ were recorded from the original
implementation in the bovi monorepo (see generate_golden.py there). Model inputs
must match exactly; predictions within float32 rounding across CPUs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lactationcurve.fitting import (
    autoencoder_event_codes,
    autoencoder_herd_stat_names,
    autoencoder_herd_stats,
    prepare_autoencoder_inputs,
)
from lactationcurve.fitting import lactation_autoencoder as ae

pytestmark = pytest.mark.autoencoder

GOLDEN_DIR = Path(__file__).parent / "test_data" / "autoencoder"
CASES = json.loads((GOLDEN_DIR / "cases.json").read_text())
GOLDEN = np.load(GOLDEN_DIR / "golden.npz")
CASE_IDS = [c["name"] for c in CASES]
KNOWN_HERD = 2942694
PRED_RTOL = 1e-5
PRED_ATOL = 1e-4  # kg/day; CPUs round float32 differently (up to ~3e-5 seen)


def _kwargs(body: dict) -> dict:
    """Translate an original API request body into the package's arguments."""
    kwargs = dict(body)
    if "milk" in kwargs:
        kwargs["daily_milk"] = kwargs.pop("milk")
    if "imputation_method" in kwargs:
        kwargs["imputation"] = kwargs.pop("imputation_method")
    return kwargs


def _records(case: dict) -> list[dict]:
    if case["endpoint"] == "/predict":
        return [_kwargs(case["body"])]
    # The original batch endpoint applied the batch-level method to items that
    # kept the default (forward_fill).
    batch_method = case["body"].get("imputation_method", "forward_fill")
    records = []
    for item in case["body"]["items"]:
        kwargs = _kwargs(item)
        if kwargs.get("imputation", "forward_fill") == "forward_fill":
            kwargs["imputation"] = batch_method
        records.append(kwargs)
    return records


# ---------------------------------------------------------------------------
# Same results as the original implementation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_inputs_match_original(case):
    inputs = [prepare_autoencoder_inputs(**r) for r in _records(case)]
    name = case["name"]
    np.testing.assert_array_equal(
        np.stack([i.milk for i in inputs])[..., None], GOLDEN[f"{name}/milk"]
    )
    np.testing.assert_array_equal(np.stack([i.events for i in inputs]), GOLDEN[f"{name}/events"])
    np.testing.assert_array_equal(np.stack([i.parity for i in inputs]), GOLDEN[f"{name}/parity"])
    np.testing.assert_array_equal(
        np.stack([i.herd_stats for i in inputs]), GOLDEN[f"{name}/herd_stats"]
    )


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("tensorflow")
    return ae.load_lactation_autoencoder()


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_predictions_match_original(model, case):
    predictions = np.stack([model.predict(**r) for r in _records(case)])
    np.testing.assert_allclose(
        predictions, GOLDEN[f"{case['name']}/predictions"], rtol=PRED_RTOL, atol=PRED_ATOL
    )


def test_batch_matches_single_predictions(model):
    records = [r for case in CASES for r in _records(case)]
    expected = np.concatenate([GOLDEN[f"{c['name']}/predictions"] for c in CASES])
    np.testing.assert_allclose(
        model.predict_batch(records), expected, rtol=PRED_RTOL, atol=PRED_ATOL
    )


# ---------------------------------------------------------------------------
# Public API, as a user would call it
# ---------------------------------------------------------------------------


def test_predict_from_test_day_records(model):
    from lactationcurve.fitting import predict_lactation_autoencoder

    curve = predict_lactation_autoencoder([10, 40, 70, 100], [30.0, 38.0, 35.0, 32.0], parity=2)
    assert curve.shape == (304,)
    assert curve.dtype == np.float32
    # Same input as the "periodic_records" reference case.
    np.testing.assert_allclose(
        curve, GOLDEN["periodic_records/predictions"][0], rtol=PRED_RTOL, atol=PRED_ATOL
    )


def test_predict_from_daily_milk_and_numpy_input(model):
    from lactationcurve.fitting import predict_lactation_autoencoder

    curve = predict_lactation_autoencoder(daily_milk=np.array([25.0, np.nan, 27.0]))
    assert curve.shape == (304,)
    assert np.isfinite(curve).all()
    curve = predict_lactation_autoencoder(np.array([10, 40]), np.array([30.0, 38.0]))
    assert curve.shape == (304,)


def test_importable_from_package_root():
    import lactationcurve

    assert callable(lactationcurve.fitting.predict_lactation_autoencoder)


def test_import_does_not_load_tensorflow():
    code = "import lactationcurve.fitting, sys; print('tensorflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_clear_error_without_tensorflow(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)  # makes `import tensorflow` fail
    with pytest.raises(ImportError, match=r"lactationcurve\[autoencoder\]"):
        ae.LactationAutoencoder()


# ---------------------------------------------------------------------------
# Preprocessing details
# ---------------------------------------------------------------------------


class TestImputation:
    def test_forward_fill_keeps_leading_gap(self):
        out = ae._impute([None, 1.0, None, 3.0, None], "forward_fill")
        np.testing.assert_array_equal(out, [np.nan, 1.0, 1.0, 3.0, 3.0])

    def test_backward_fill_keeps_trailing_gap(self):
        out = ae._impute([None, 1.0, None, 3.0, None], "backward_fill")
        np.testing.assert_array_equal(out, [1.0, 1.0, 3.0, 3.0, np.nan])

    def test_linear_interpolates_and_extends_edges(self):
        out = ae._impute([None, 1.0, None, 3.0, None], "linear")
        np.testing.assert_array_equal(out, [1.0, 1.0, 2.0, 3.0, 3.0])

    def test_all_missing_is_left_alone(self):
        assert np.isnan(ae._impute([None, None], "linear")).all()


class TestLookups:
    def test_event_codes_case_insensitive_and_unknown(self):
        codes = autoencoder_event_codes()
        out = ae._encode_events(["Calving", "PAD", "somethingelse", None])
        assert out.tolist() == [codes["calving"], codes["pad"], codes["unknown"], codes["unknown"]]

    def test_default_events_are_calving_then_padding(self):
        out = ae._encode_events(None)
        assert len(out) == 304
        assert out[0] == autoencoder_event_codes()["calving"]

    def test_herd_stats_fallback(self):
        assert len(autoencoder_herd_stat_names()) == 10
        parity_only = autoencoder_herd_stats(None, 2)
        np.testing.assert_array_equal(autoencoder_herd_stats(999999999, 2), parity_only)
        np.testing.assert_array_equal(
            autoencoder_herd_stats(999999999, 99), autoencoder_herd_stats(None, None)
        )
        assert not np.array_equal(autoencoder_herd_stats(KNOWN_HERD, 2), parity_only)


class TestPrepareInputs:
    def test_shapes_and_dtypes(self):
        inputs = prepare_autoencoder_inputs([10, 20], [25.0, 30.0], parity=2)
        assert inputs.milk.shape == (304,) and inputs.milk.dtype == np.float32
        assert inputs.events.shape == (304,) and inputs.events.dtype == np.int32
        assert inputs.parity.tolist() == [2.0]
        assert inputs.herd_stats.shape == (10,)

    def test_test_day_gaps_are_not_filled(self):
        inputs = prepare_autoencoder_inputs([10, 20], [40.0, 40.0], imputation="linear")
        assert inputs.milk[9] == 0.5 and inputs.milk[14] == 0.0

    def test_test_days_outside_range_are_ignored(self):
        inputs = prepare_autoencoder_inputs([0, 1, 304, 305], [9.0, 40.0, 40.0, 9.0])
        assert inputs.milk.sum() == pytest.approx(1.0)

    def test_daily_milk_scaled_padded_and_truncated(self):
        assert prepare_autoencoder_inputs(daily_milk=[40.0, None]).milk[:3].tolist() == [
            0.5,
            0.5,
            0.0,
        ]
        assert prepare_autoencoder_inputs(daily_milk=[8.0] * 400).milk.shape == (304,)

    def test_given_herd_stats_used_as_is(self):
        stats = [0.1 * i for i in range(10)]
        inputs = prepare_autoencoder_inputs([10], [25.0], herd_id=KNOWN_HERD, herd_stats=stats)
        np.testing.assert_array_equal(inputs.herd_stats, np.float32(stats))

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({}, "either"),
            ({"dim": [1], "milkrecordings": [1.0], "daily_milk": [1.0]}, "either"),
            ({"dim": [1]}, "both dim"),
            ({"dim": [1, 2], "milkrecordings": [1.0]}, "same length"),
            ({"dim": [0, 305], "milkrecordings": [1.0, 2.0]}, "between 1 and 304"),
            ({"dim": [5, 5], "milkrecordings": [1.0, 2.0]}, "unique"),
            ({"dim": [5], "milkrecordings": [-1.0]}, "non-negative"),
            ({"daily_milk": []}, "at least one"),
            ({"daily_milk": [float("inf")]}, "non-negative"),
            ({"daily_milk": [1.0], "parity": 0}, "parity"),
            ({"daily_milk": [1.0], "herd_stats": [0.5] * 5}, "10 values"),
            ({"daily_milk": [1.0, None], "imputation": "mean"}, "imputation"),
        ],
    )
    def test_invalid_input(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            prepare_autoencoder_inputs(**kwargs)
