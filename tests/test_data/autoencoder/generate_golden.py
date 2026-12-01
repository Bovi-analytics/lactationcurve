"""Generate the golden reference outputs for tests/test_lactation_autoencoder.py.

This script is not part of the package or the test suite. It documents how
`golden.npz` / `cases.json` were produced. It has two steps.

Step 1, ``original`` (run once, in the bovi monorepo): calls the original
FastAPI endpoint handlers of the app (apps/backend/models/lactation-autoencoder
in the bovi monorepo, commit f57deec) end-to-end and, for every case, records:

- the HTTP response predictions (304 floats, kg)
- the exact tensors fed to the TensorFlow model (milk, parity, events, herd_stats)

    cd <bovi>/apps/backend/models/lactation-autoencoder
    <bovi>/.venv/bin/python <this file> original <output dir>

Step 2, ``zero-fill`` (run in this repo): the original app filled missing
days in ``daily_milk`` with forward fill, backward fill or linear
interpolation. lactationcurve now fills missing days with 0 instead, so the
cases with missing milk (and the old fill-method cases, whose
``imputation_method`` is now ignored) need new references. For those cases
this step:

- rebuilds the milk tensor from the raw case input with plain numpy (missing
  days become 0, divided by 80 kg, padded or cut to 304 days), and checks that
  every observed day still matches the original tensor exactly;
- keeps the original events, parity and herd_stats tensors, which do not
  depend on the fill method;
- runs the bundled SavedModel directly on those tensors to record the new
  predictions.

It does not use lactationcurve's own preprocessing, so the tests still check
that code against an independent reference. Cases without missing milk keep
their step 1 references unchanged.

    uv run python tests/test_data/autoencoder/generate_golden.py zero-fill
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_MILK = np.float32(80.0)
N_DAYS = 304

ASSET_JSON = Path(
    "../../../../data/models/lactation_autoencoder/versions/v15/inputs/inference/json/animal_001.json"
)


def _gappy_milk() -> list[float | None]:
    """Daily milk with leading, interior and trailing gaps."""
    rng = np.random.default_rng(42)
    days = np.arange(1, 281)
    curve = 20 + 25 * (days / 50) ** 0.3 * np.exp(-days / 300) + rng.normal(0, 1.5, days.size)
    milk: list[float | None] = [round(float(v), 2) for v in curve]
    for i in [0, 1, 2, *range(30, 37), *range(100, 140), 200, 201, *range(250, 280)]:
        milk[i] = None
    return milk


def build_cases() -> list[dict]:
    animal = json.loads(ASSET_JSON.read_text())
    gappy = _gappy_milk()
    minimal: list[float | None] = [None] * 304
    for i in range(18):
        minimal[i] = 15.0 + i * 1.5

    single = [
        ("animal_001", {k: animal[k] for k in ("milk", "events", "parity", "herd_id")}),
        ("minimal_trailing_nulls", {"milk": minimal}),
        ("gappy_forward_fill", {"milk": gappy, "parity": 2, "herd_id": 2942694}),
        ("gappy_backward_fill", {"milk": gappy, "parity": 2, "imputation_method": "backward_fill"}),
        ("gappy_linear", {"milk": gappy, "parity": 3, "imputation_method": "linear"}),
        (
            "all_params_linear",
            {
                "milk": [25.0] * 200,
                "events": ["calving"] + ["pad"] * 199,
                "parity": 2,
                "herd_id": 2942694,
                "imputation_method": "linear",
            },
        ),
        (
            "periodic_records",
            {"dim": [10, 40, 70, 100], "milkrecordings": [30.0, 38.0, 35.0, 32.0], "parity": 2},
        ),
        (
            "periodic_records_unsorted_out_of_range",
            {"dim": [305, 150, 5, 0, 60], "milkrecordings": [9.0, 31.5, 22.0, 9.0, 41.2]},
        ),
        ("custom_herd_stats_flat", {"milk": [25.0] * 100, "herd_stats": [0.5] * 10}),
        (
            "custom_herd_stats_varied",
            {"milk": gappy, "parity": 4, "herd_stats": [i / 10 for i in range(10)]},
        ),
        ("unknown_herd", {"milk": gappy, "parity": 3, "herd_id": 999999999}),
        ("known_herd_high_parity", {"milk": gappy, "parity": 12, "herd_id": 2942694}),
        ("no_herd_parity_1", {"milk": gappy, "parity": 1}),
        (
            "events_mixed_case_and_unknown",
            {
                "milk": gappy,
                "events": ["Calving", "PAD", "BREEDING", "somethingweird", "PregnancyPositive"]
                + ["pad"] * 295,
                "parity": 2,
            },
        ),
        ("short_milk", {"milk": [25.0] * 50}),
        ("long_milk_truncated", {"milk": [20.0 + (i % 7) for i in range(320)], "parity": 2}),
        ("all_null_but_last", {"milk": [None] * 120 + [33.3]}),
    ]
    cases = [{"name": n, "endpoint": "/predict", "body": b} for n, b in single]
    cases.append(
        {
            "name": "batch_mixed_imputation",
            "endpoint": "/predict/batch",
            "body": {
                "imputation_method": "linear",
                "items": [
                    {"milk": gappy, "parity": 1},
                    {"milk": gappy, "parity": 2, "imputation_method": "backward_fill"},
                    {"dim": [10, 40, 70], "milkrecordings": [30.0, 38.0, 35.0], "parity": 3},
                ],
            },
        }
    )
    return cases


def generate_original(out_dir: Path) -> None:
    """Step 1: record references from the original monorepo implementation."""
    sys.path.insert(0, str(Path.cwd()))
    from lactation_autoencoder.predictors.predictor import LactationPredictor
    from main import predict, predict_batch
    from schemas import AutoencoderBatchRequest, AutoencoderPredictRequest

    captured: list[dict[str, np.ndarray]] = []
    original = LactationPredictor._prepare_inputs

    def capture(self, data):  # type: ignore[no-untyped-def]
        inputs = original(self, data)
        captured.append({k: v.numpy() for k, v in inputs.items()})
        return inputs

    LactationPredictor._prepare_inputs = capture  # type: ignore[method-assign]

    cases = build_cases()
    arrays: dict[str, np.ndarray] = {}
    for case in cases:
        captured.clear()
        # Round-trip through JSON, like an HTTP request/response would.
        payload = json.loads(json.dumps(case["body"]))
        if case["endpoint"] == "/predict/batch":
            response = predict_batch(AutoencoderBatchRequest.model_validate(payload))
        else:
            response = predict(AutoencoderPredictRequest.model_validate(payload))
        body = json.loads(response.model_dump_json())
        results = body["results"] if "results" in body else [body]
        assert len(captured) == len(results)
        name = case["name"]
        arrays[f"{name}/predictions"] = np.array([r["predictions"] for r in results])
        for key, label in [
            ("input_11", "milk"),
            ("input_12", "parity"),
            ("input_13", "events"),
            ("input_15", "herd_stats"),
        ]:
            arrays[f"{name}/{label}"] = np.concatenate([c[key] for c in captured])
        print(f"{name:42s} mean={arrays[f'{name}/predictions'].mean():7.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "golden.npz", **arrays)
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {out_dir}")


def _items(case: dict) -> list[dict]:
    return case["body"]["items"] if case["endpoint"] == "/predict/batch" else [case["body"]]


def _has_missing_milk(item: dict) -> bool:
    return any(v is None or not np.isfinite(v) for v in item.get("milk", []))


def _zero_filled_milk(milk: list[float | None]) -> np.ndarray:
    """Milk tensor (304, 1) with missing days as 0, built without lactationcurve."""
    values = np.array([0.0 if v is None else v for v in milk], dtype=np.float64)
    values[~np.isfinite(values)] = 0.0
    scaled = values.astype(np.float32) / MAX_MILK
    out = np.zeros(N_DAYS, dtype=np.float32)
    n = min(N_DAYS, len(scaled))
    out[:n] = scaled[:n]
    return out[:, None]


def generate_zero_fill(golden_dir: Path) -> None:
    """Step 2: new references for the cases with missing daily milk."""
    import tensorflow as tf

    cases = json.loads((golden_dir / "cases.json").read_text())
    arrays = dict(np.load(golden_dir / "golden.npz"))
    model_dir = HERE.parents[2] / "src" / "lactationcurve" / "fitting" / "data" / "autoencoder"
    signature = tf.saved_model.load(str(model_dir / "model")).signatures["serving_default"]

    for case in cases:
        items = _items(case)
        if not any(_has_missing_milk(item) for item in items):
            continue
        name = case["name"]
        milk = arrays[f"{name}/milk"].copy()
        for row, item in enumerate(items):
            if "milk" not in item:
                continue  # test-day records: no filling involved, keep the original
            new = _zero_filled_milk(item["milk"])
            observed = new[:, 0] != 0
            # Observed days must be unchanged; only the filled days differ.
            np.testing.assert_array_equal(new[observed], milk[row][observed])
            milk[row] = new
        output = signature(
            input_11=tf.constant(milk),
            input_12=tf.constant(arrays[f"{name}/parity"]),
            input_13=tf.constant(arrays[f"{name}/events"].astype(np.float32)),
            input_15=tf.constant(arrays[f"{name}/herd_stats"]),
        )
        scaled = next(iter(output.values())).numpy().reshape(len(items), -1)
        arrays[f"{name}/milk"] = milk
        arrays[f"{name}/predictions"] = (scaled * MAX_MILK).astype(np.float32).astype(np.float64)
        print(f"{name:42s} mean={arrays[f'{name}/predictions'].mean():7.3f}")

    np.savez_compressed(golden_dir / "golden.npz", **arrays)
    print(f"updated {golden_dir / 'golden.npz'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "original":
        generate_original(Path(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "zero-fill":
        generate_zero_fill(Path(sys.argv[2]) if len(sys.argv) > 2 else HERE)
    else:
        sys.exit("usage: generate_golden.py original <output dir> | zero-fill [golden dir]")
