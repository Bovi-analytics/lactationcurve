"""Convert the original v15 autoencoder assets into the files bundled with lactationcurve.

The original implementation shipped six pickle files next to the TensorFlow
SavedModel. This script turns them into two JSON files so the package does not
need to unpickle anything at runtime:

- ``events.json``: event name -> integer index (lower-case names)
- ``herd_stats.json``: herd statistics as ordered lists of 10 floats for every
  fallback level (herd + parity, herd, parity, global)

It also copies the SavedModel (``weights/autoencoder``) into the package.

Usage:
    python scripts/convert_autoencoder_assets.py <path to .../lactation_autoencoder/versions/v15>
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

PACKAGE_ASSETS = Path(__file__).resolve().parents[1] / "src/lactationcurve/fitting/data/autoencoder"


def _load_pkl(path: Path) -> object:
    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pickle.load(f, encoding="latin1")


def _to_list(stats: object, names: list[str]) -> list[float]:
    """Order stats like the original `_convert_stats_to_array` did."""
    if isinstance(stats, np.ndarray):
        if len(stats) != len(names):
            raise ValueError(f"unexpected stats length {len(stats)}")
        return [float(v) for v in stats]
    if isinstance(stats, dict):
        return [float(stats.get(name, 0.0)) for name in names]
    raise TypeError(f"unexpected stats type {type(stats)}")


def main(source: Path) -> None:
    pkl = source / "inputs/inference/pkl"
    idx_to_name = _load_pkl(pkl / "idx_to_herd_par_dict.pkl")
    assert isinstance(idx_to_name, dict)
    names = [idx_to_name[i] for i in range(len(idx_to_name))]

    per_herd_parity = _load_pkl(pkl / "herd_stats_per_parity_dict.pkl")
    per_herd = _load_pkl(pkl / "herd_stats_means_per_herd.pkl")
    per_parity = _load_pkl(pkl / "herd_stat_means_per_parity.pkl")
    global_means = _load_pkl(pkl / "herd_stat_means_global.pkl")
    assert isinstance(per_herd_parity, dict)
    assert isinstance(per_herd, dict)
    assert isinstance(per_parity, dict)

    herd_stats = {
        "stat_names": [name.removeprefix("herdAverage-") for name in names],
        "global": _to_list(global_means, names),
        "per_parity": {str(p): _to_list(s, names) for p, s in sorted(per_parity.items())},
        "per_herd": {str(h): _to_list(s, names) for h, s in sorted(per_herd.items())},
        "per_herd_parity": {
            str(h): {str(p): _to_list(s, names) for p, s in sorted(parities.items())}
            for h, parities in sorted(per_herd_parity.items())
        },
    }
    events = _load_pkl(pkl / "event_to_idx_dict.pkl")
    assert isinstance(events, dict)

    PACKAGE_ASSETS.mkdir(parents=True, exist_ok=True)
    (PACKAGE_ASSETS / "herd_stats.json").write_text(json.dumps(herd_stats) + "\n")
    (PACKAGE_ASSETS / "events.json").write_text(
        json.dumps(dict(sorted(events.items(), key=lambda kv: kv[1])), indent=1) + "\n"
    )

    model_dir = PACKAGE_ASSETS / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    shutil.copytree(
        source / "weights/autoencoder", model_dir, ignore=shutil.ignore_patterns(".DS_Store")
    )
    print(f"wrote assets to {PACKAGE_ASSETS}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
