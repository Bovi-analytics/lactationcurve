"""Smoke test run by the release workflow against the built wheel.

Checks that the bundled data files made it into the wheel and that the main
entry points run through the public API (the autoencoder only when the
"autoencoder" extra is installed).
"""

import sys
from importlib import resources

import lactationcurve
from lactationcurve.fitting import fit_lactation_curve

print(f"lactationcurve {lactationcurve.__version__} on Python {sys.version.split()[0]}")

data = resources.files("lactationcurve") / "characteristics" / "data"
for name in [
    "corr_matrix.pkl",
    "covariance_matrix_best_predict.npy",
    "standard_lc_grid.npy",
    "standard_lc_wood.npy",
    "std_per_grid_day.npy",
]:
    assert (data / name).is_file(), f"{name} missing from the wheel"

autoencoder = resources.files("lactationcurve") / "fitting" / "data" / "autoencoder"
for name in [
    "events.json",
    "herd_stats.json",
    "model/saved_model.pb",
    "model/variables/variables.index",
]:
    assert (autoencoder / name).is_file(), f"autoencoder {name} missing from the wheel"

curve = fit_lactation_curve(
    [10, 40, 70, 100, 150, 200, 250, 300], [30, 38, 36, 33, 29, 25, 21, 18], model="wood"
)
assert len(curve) == 305, len(curve)

# With the "autoencoder" extra installed, also run the autoencoder.
try:
    import tensorflow  # noqa: F401
except ImportError:
    print("tensorflow not installed: skipping the autoencoder prediction")
else:
    from lactationcurve.fitting import predict_lactation_autoencoder

    curve = predict_lactation_autoencoder([10, 40, 70, 100], [30.0, 38.0, 35.0, 32.0], parity=2)
    assert curve.shape == (304,), curve.shape
    # Reference value from tests/test_data/autoencoder ("periodic_records" case)
    assert abs(float(curve.mean()) - 28.664) < 0.01, curve.mean()
    print("autoencoder ok")
print("ok")
