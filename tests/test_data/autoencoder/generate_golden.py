"""Generate golden reference outputs from the ORIGINAL bovi monorepo implementation.

This script is not part of the package or the test suite. It documents how
`golden.npz` / `cases.json` were produced, so the autoencoder in
lactationcurve.fitting can be checked against the original behaviour
(tests/test_lactation_autoencoder.py).

It calls the original FastAPI endpoint handlers of the app
(apps/backend/models/lactation-autoencoder in the bovi monorepo, commit f57deec)
end-to-end and, for every case, records:

- the HTTP response predictions (304 floats, kg)
- the exact tensors fed to the TensorFlow model (milk, parity, events, herd_stats)

Usage (from a bovi monorepo checkout with the v15 assets under
data/models/lactation_autoencoder/versions/v15/):

    cd <bovi>/apps/backend/models/lactation-autoencoder
    <bovi>/.venv/bin/python <this file> <output dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))

from lactation_autoencoder.predictors.predictor import LactationPredictor  # noqa: E402
from main import predict, predict_batch  # noqa: E402
from schemas import AutoencoderBatchRequest, AutoencoderPredictRequest  # noqa: E402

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


def main(out_dir: Path) -> None:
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


if __name__ == "__main__":
    main(Path(sys.argv[1]))
