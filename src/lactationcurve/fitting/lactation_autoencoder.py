"""
Predict full lactation curves with a pretrained autoencoder.

The lactation autoencoder reconstructs daily milk yield for days in milk 1-304
from the records observed so far, the cow's events (calving, breeding, ...),
her parity and statistics of her herd. The trained model (version 15) ships
with the package.

The model needs TensorFlow, which is an optional dependency:

    pip install "lactationcurve[autoencoder]"

Example:
    >>> from lactationcurve.fitting import fit_lactation_autoencoder
    >>> curve = fit_lactation_autoencoder(
    ...     dim=[10, 40, 70, 100], milkrecordings=[30.0, 38.0, 35.0, 32.0], parity=2
    ... )
    >>> curve.shape
    (304,)

How the input is prepared (same as the original implementation):

1. **Herd statistics:** taken from ``herd_stats`` if given, otherwise looked up
   by ``herd_id`` and ``parity``, falling back from specific to general:
   herd + parity, herd, parity, overall average.
2. **Events:** lower-cased and mapped to integer codes; unknown events get the
   ``"unknown"`` code. Without events, the lactation is assumed to start with
   a calving.
3. **Test-day records** (``dim`` + ``milkrecordings``) are placed on a 304-day
   axis of zeros. Days without a recording stay 0; they are not interpolated.
   Records outside days 1-304 are ignored.
4. **Daily milk** (``daily_milk``): missing days (``None``/NaN) are replaced
   with 0.
5. Milk is divided by 80 kg and padded with zeros or cut to 304 days.

TensorFlow is only imported when the model is first used, so importing
``lactationcurve`` stays fast.

------------------------------------------------------------------------------------------------
Notes:
- The autoencoder is a form of deep learning that compresses a sequence of milk yields
and events to a very small summary of the lactation. By doing this it makes sure that
only the most important information is retained, which is in this case the underlying shape
of the lactation curve.
The model also has a decoder which converts the compressed representation back to a full
lactation curve.
- Because the model makes a summary of the lactation,
missing milk yields are not very problematic as it can still make a good summary when a
value is missing.
That is what this autoencoder is designed for, to make a good prediction of the full lactation curve
when parts of the lactation are missing but the overall shape is still recognizable.
This also means that the model is not very good anymore when data gets very sparse as
then the underlying shape might be hard to see.
- Deep learning models are by nature not very interpretable, so it is hard to say exactly why
the model makes the predictions it does.
- Deep learning models are also not very good at extrapolation, so the model might not be very
good at predicting lactations that are very different from the training data. This applies to
lactations of different animal species, different breeds, different management systems, etc.
The data it was trained on is from Holstein cows in Belgium and the Netherlands.
- The lactation autoencoder was designed with a standard lactation length of 304 days.
This means the output is always 304 days long,
even though the lactation might be longer or shorter
and the standard lactation length is 305 days.
This is especially important to keep in mind when calculating the 305-day production,
by summing the predicted milk yield values as you then come one day short.
- The model uses default herd statistics for the herd and parity if no herd statistics are provided.
The model fit will improve if you provide herd statistics that are
specific to the herd and parity of the cow.
Also inputting events will improve the model fit,
as the model can then consider the events that happened in the lactation.
- The unique thing of this model is
that it is not restricted to a specific lactation curve function or shape.
This means it is more flexible and can fit a wider range of lactation curves,
and account for events such as breeding, disease etc.

------------------------------------------------------------------------------------------------------
Reference:
- Liseune A., Salamone M., Van den Poel D., Van Ranst B., Hostens M., (2020)
"Leveraging latent representations for milk yield prediction and interpolation using deep learning"
Computers and Electronics in Agriculture, Volume 175
[10.1016/j.compag.2020.105600](https://www.sciencedirect.com/science/article/pii/S0168169920308486)

"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

N_DAYS = 304
"""Number of days the autoencoder predicts (days in milk 1-304)."""

MAX_MILK = 80.0
"""Milk yields (kg/day) are divided by this value before going into the model."""

N_HERD_STATS = 10

_INSTALL_HINT = (
    "The lactation autoencoder needs TensorFlow. Install it with:\n"
    '    pip install "lactationcurve[autoencoder]"'
)


@dataclass(frozen=True)
class AutoencoderInputs:
    """The four arrays passed to the model for one lactation."""

    milk: npt.NDArray[np.float32]
    """Shape (304,), daily milk divided by 80 kg."""
    events: npt.NDArray[np.int32]
    """Shape (304,), integer event codes."""
    parity: npt.NDArray[np.float32]
    """Shape (1,)."""
    herd_stats: npt.NDArray[np.float32]
    """Shape (10,), already scaled to 0-1."""


# ---------------------------------------------------------------------------
# Bundled lookup tables
# ---------------------------------------------------------------------------


def _data_dir():
    return resources.files("lactationcurve").joinpath("fitting", "data", "autoencoder")


@cache
def autoencoder_event_codes() -> dict[str, int]:
    """Mapping from (lower-case) event name to the integer code used by the model."""
    return json.loads(_data_dir().joinpath("events.json").read_text())


@cache
def _herd_stats_table() -> dict:
    return json.loads(_data_dir().joinpath("herd_stats.json").read_text())


def autoencoder_herd_stat_names() -> list[str]:
    """Names of the 10 herd statistics, in model input order."""
    return list(_herd_stats_table()["stat_names"])


def autoencoder_herd_stats(
    herd_id: int | None = None, parity: int | None = None
) -> npt.NDArray[np.float32]:
    """Look up the default herd statistics used by the autoencoder.

    Falls back from specific to general: herd + parity, herd (all parities),
    parity (all herds), overall average.

    Args:
        herd_id: Herd identifier, or None.
        parity: Lactation number, or None.

    Returns:
        Array of the 10 herd statistics (scaled to 0-1), in the order of
        `autoencoder_herd_stat_names`.
    """
    table = _herd_stats_table()
    herd = None if herd_id is None else str(int(herd_id))
    par = None if parity is None else str(int(parity))

    stats = None
    if herd is not None and par is not None:
        stats = table["per_herd_parity"].get(herd, {}).get(par)
    if stats is None and herd is not None:
        stats = table["per_herd"].get(herd)
    if stats is None and par is not None:
        stats = table["per_parity"].get(par)
    if stats is None:
        stats = table["global"]
    return np.asarray(stats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Preprocessing steps
# ---------------------------------------------------------------------------


def _encode_events(events: Sequence[str | None] | None) -> npt.NDArray[np.int32]:
    codes = autoencoder_event_codes()
    if events is None:
        events = ["calving"] + ["pad"] * (N_DAYS - 1)
    unknown = codes.get("unknown", len(codes))
    return np.array(
        [unknown if e is None else codes.get(str(e).lower(), unknown) for e in events],
        dtype=np.int32,
    )


def _impute(milk: Sequence[float | None]) -> npt.NDArray[np.float64]:
    """Replace missing values (None/NaN/inf) in a daily milk series with zero."""
    arr = np.array([np.nan if v is None else float(v) for v in milk], dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _test_days_to_daily(dim: Sequence[int], milkrecordings: Sequence[float]) -> list[float]:
    if len(dim) != len(milkrecordings):
        raise ValueError(
            "dim and milkrecordings must have the same length, "
            f"got {len(dim)} and {len(milkrecordings)}"
        )
    if any(not math.isfinite(m) or m < 0 for m in milkrecordings):
        raise ValueError("milkrecordings values must be finite, non-negative numbers.")
    pairs = [
        (int(d), float(m)) for d, m in zip(dim, milkrecordings, strict=True) if 1 <= d <= N_DAYS
    ]
    if not pairs:
        raise ValueError(f"At least one dim value must be between 1 and {N_DAYS}.")
    days = [d for d, _ in pairs]
    if len(set(days)) != len(days):
        raise ValueError("dim values must be unique.")

    daily = [0.0] * N_DAYS
    for day, value in pairs:
        daily[day - 1] = value
    return daily


def _fit_length(arr: npt.NDArray) -> npt.NDArray:
    if len(arr) >= N_DAYS:
        return arr[:N_DAYS]
    return np.pad(arr, (0, N_DAYS - len(arr)), constant_values=0)


def prepare_autoencoder_inputs(
    dim: Sequence[int] | None = None,
    milkrecordings: Sequence[float] | None = None,
    *,
    daily_milk: Sequence[float | None] | None = None,
    events: Sequence[str | None] | None = None,
    parity: int = 1,
    herd_id: int | None = None,
    herd_stats: Sequence[float] | None = None,
) -> AutoencoderInputs:
    """Build the model inputs for one lactation (no TensorFlow needed).

    Takes the same arguments as `fit_lactation_autoencoder`. Useful to see
    exactly what goes into the model.

    Returns:
        AutoencoderInputs with the milk, events, parity and herd_stats arrays.

    Raises:
        ValueError: If the input is invalid (see `fit_lactation_autoencoder`).
    """
    has_test_days = dim is not None or milkrecordings is not None
    if (daily_milk is not None) == has_test_days:
        raise ValueError("Provide either dim + milkrecordings or daily_milk.")
    if isinstance(parity, bool) or int(parity) != parity or parity < 1:
        raise ValueError(f"parity must be a positive integer, got {parity!r}")

    if herd_stats is not None:
        stats = np.asarray(herd_stats, dtype=np.float32)
        if stats.shape != (N_HERD_STATS,):
            raise ValueError(f"herd_stats must contain {N_HERD_STATS} values, got {stats.shape}")
    else:
        stats = autoencoder_herd_stats(herd_id, parity)

    if daily_milk is not None:
        if len(daily_milk) == 0:
            raise ValueError("daily_milk must contain at least one value.")
        if any(v is not None and (math.isinf(v) or v < 0) for v in daily_milk):
            raise ValueError(
                "daily_milk values must be non-negative numbers, or None/NaN if missing."
            )
        filled = _impute(daily_milk)
    else:
        if dim is None or milkrecordings is None:
            raise ValueError("Test-day input requires both dim and milkrecordings.")
        filled = np.asarray(_test_days_to_daily(dim, milkrecordings), dtype=np.float64)

    scaled = np.nan_to_num(filled.astype(np.float32), nan=0.0) / np.float32(MAX_MILK)

    return AutoencoderInputs(
        milk=_fit_length(scaled).astype(np.float32),
        events=_fit_length(_encode_events(events)).astype(np.int32),
        parity=np.array([float(parity)], dtype=np.float32),
        herd_stats=stats,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return tf


class LactationAutoencoder:
    """The pretrained lactation autoencoder (model version 15).

    Loading takes a few seconds (mostly TensorFlow start-up); create one
    instance and reuse it, or use `fit_lactation_autoencoder`, which does
    that for you.

    Example:
        >>> model = LactationAutoencoder()
        >>> curves = model.predict_batch([
        ...     {"dim": [10, 40, 70], "milkrecordings": [30.0, 38.0, 35.0], "parity": 1},
        ...     {"daily_milk": [25.0] * 100, "parity": 3},
        ... ])
        >>> curves.shape
        (2, 304)
    """

    def __init__(self, model_dir: str | Path | None = None) -> None:
        """Load the model.

        Args:
            model_dir: Directory of a TensorFlow SavedModel; defaults to the
                bundled model.

        Raises:
            ImportError: If TensorFlow is not installed.
        """
        tf = _import_tensorflow()
        path = Path(model_dir) if model_dir is not None else Path(str(_data_dir() / "model"))
        self._saved_model = tf.saved_model.load(str(path))
        self._signature = self._saved_model.signatures["serving_default"]

    def predict(
        self,
        dim: Sequence[int] | None = None,
        milkrecordings: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> npt.NDArray[np.float32]:
        """Predict the 304-day lactation curve for one lactation.

        Takes the same arguments as `fit_lactation_autoencoder`.
        """
        return self.predict_inputs([prepare_autoencoder_inputs(dim, milkrecordings, **kwargs)])[0]

    def predict_batch(self, records: Sequence[Mapping[str, Any]]) -> npt.NDArray[np.float32]:
        """Predict several lactations in one model call.

        Args:
            records: One dict of `fit_lactation_autoencoder` arguments per
                lactation.

        Returns:
            Array of shape (len(records), 304) with predicted milk yield (kg/day).
        """
        return self.predict_inputs([prepare_autoencoder_inputs(**record) for record in records])

    def predict_inputs(self, inputs: Sequence[AutoencoderInputs]) -> npt.NDArray[np.float32]:
        """Run the model on prepared inputs. Returns shape (n, 304) in kg/day."""
        tf = _import_tensorflow()
        if not inputs:
            raise ValueError("inputs must not be empty.")
        output = self._signature(
            input_11=tf.constant(np.stack([i.milk for i in inputs])[..., None]),
            input_12=tf.constant(np.stack([i.parity for i in inputs])),
            input_13=tf.constant(np.stack([i.events for i in inputs]).astype(np.float32)),
            input_15=tf.constant(np.stack([i.herd_stats for i in inputs])),
        )
        scaled = next(iter(output.values())).numpy().reshape(len(inputs), -1)
        return (scaled * MAX_MILK).astype(np.float32)


_shared_model: LactationAutoencoder | None = None
_shared_lock = threading.Lock()


def load_lactation_autoencoder() -> LactationAutoencoder:
    """Return a shared model instance, loading it on first use.

    Safe to call from a background thread at application start-up to hide
    the TensorFlow loading time.
    """
    global _shared_model
    if _shared_model is None:
        with _shared_lock:
            if _shared_model is None:
                _shared_model = LactationAutoencoder()
    return _shared_model


def fit_lactation_autoencoder(
    dim: Sequence[int] | None = None,
    milkrecordings: Sequence[float] | None = None,
    *,
    daily_milk: Sequence[float | None] | None = None,
    events: Sequence[str | None] | None = None,
    parity: int = 1,
    herd_id: int | None = None,
    herd_stats: Sequence[float] | None = None,
) -> npt.NDArray[np.float32]:
    """Fit a full lactation curve (days in milk 1-304) with the autoencoder.

    Give either test-day records (``dim`` + ``milkrecordings``) or a daily
    series (``daily_milk``).

    Args:
        dim: Days in milk of the test-day records. Records outside 1-304 are ignored.
        milkrecordings: Milk yield (kg) on those days.
        daily_milk: Alternative to test-day records: daily milk yield (kg) starting
            at day 1, with None or NaN for missing days.
        events: Daily event names, e.g. ``["calving", "pad", "pad", "breeding", ...]``
            (case-insensitive; see `autoencoder_event_codes` for the known events).
            Default: a calving on day 1.
        parity: Lactation number (default 1).
        herd_id: Herd identifier used to look up default herd statistics.
        herd_stats: 10 herd statistics scaled to 0-1 (order:
            `autoencoder_herd_stat_names`). Overrides the lookup by ``herd_id``.

    Returns:
        Array of 304 predicted daily milk yields (kg) for days in milk 1-304.

    Raises:
        ImportError: If TensorFlow is not installed.
        ValueError: If the input is invalid, e.g. both or neither input type given,
            no test day within 1-304, duplicate days, negative yields, or
            ``herd_stats`` not of length 10.
    """
    return load_lactation_autoencoder().predict(
        dim,
        milkrecordings,
        daily_milk=daily_milk,
        events=events,
        parity=parity,
        herd_id=herd_id,
        herd_stats=herd_stats,
    )
