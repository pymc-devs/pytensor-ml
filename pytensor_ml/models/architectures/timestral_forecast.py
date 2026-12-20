import json
import math

from pathlib import Path

import numpy as np
import pytensor
import pytensor.tensor as pt

from pytensor.graph.basic import Variable
from pytensor.tensor.variable import TensorVariable

from pytensor_ml.checkpoint import import_safetensors
from pytensor_ml.models.architectures.timestral import (
    _LAYER_KIND_AXES,
    _ROLE_KNOWN_COVARIATE,
    _ROLE_TARGET,
    _causal_patch_statistics,
    _check_config,
    _clamp_infinities,
    _Timestral,
)
from pytensor_ml.models.loading.keys import KeyMap
from pytensor_ml.state import EmptyInitializer, initial_values_from

_ROLE_PAST_COVARIATE = 1


def timestral_forecast(
    directory: str | Path,
    *,
    prediction_length: int,
    past_covariates: bool | int = False,
    known_covariates: bool | int = False,
    context_shape: tuple[int | None, int | None, int | None] | None = None,
    symmetric_averaging: bool = True,
    clip_nonnegative: bool = True,
    max_context: int | None = None,
    block_patches: int | None = None,
    quantile_cap: float = 1e4,
    extreme_value_threshold: float = 1e30,
) -> tuple[list[Variable], TensorVariable]:
    """
    Load a Timestral checkpoint as the graph of its whole forecasting pipeline.

    The graph pads and packs the series, decodes the horizon block by block with each block's
    median fed back as context, moves every block into the frame it was trained in, and applies
    the test-time options. The defaults are those of Mistral's ``TimestralForecaster``. The number
    of blocks is fixed by ``prediction_length`` when the graph is built, and every other shape is
    free unless ``context_shape`` fixes it. A NaN or infinite input value is a missing one.

    Parameters
    ----------
    directory : str or pathlib.Path
        A directory holding the ``config.json`` and ``model.safetensors`` of a Timestral checkpoint.
    prediction_length : int
        Horizon in time steps.
    past_covariates : bool or int, optional
        Add an input of covariates known over the context only. An integer also fixes the number
        of covariates. Default is False.
    known_covariates : bool or int, optional
        Add an input of covariates known over the context and the horizon. An integer also fixes
        the number of covariates. Default is False. Covariates of either kind are numeric, and
        :func:`encode_categorical_covariates` makes a categorical one numeric.
    context_shape : tuple of int or None, optional
        Static ``(series, variates, steps)`` shape of ``context``, where None leaves an axis free.
        The covariate inputs take their series and steps from it. A backend that needs concrete
        shapes, such as MLX, needs every axis of every input fixed. Default leaves every axis
        free.
    symmetric_averaging : bool, optional
        Average the forecast with the reflected forecast of the negated inputs. Default is True.
    clip_nonnegative : bool, optional
        Clip at zero the forecast of every variate whose observed context is non-negative. Default
        is True.
    max_context : int, optional
        Number of most recent steps the model reads. Default is the checkpoint's trained context
        length.
    block_patches : int, optional
        Patches decoded per block, at most the checkpoint's block size, which is the default.
    quantile_cap : float, optional
        Clip each forecast to the range of its observed context widened by this many scales of the
        last context patch. Zero disables the clip. Default is 1e4.
    extreme_value_threshold : float, optional
        A fed-back median at or past this magnitude is replaced by zero. Default is 1e30.

    Returns
    -------
    inputs : list of Variable
        ``context`` of shape ``(series, variates, steps)``, then ``past_covariates`` of shape
        ``(series, covariates, steps)`` and ``known_covariates`` of shape
        ``(series, covariates, steps + prediction_length)`` when they were asked for.
    quantiles : TensorVariable
        Forecast of shape ``(series, variates, prediction_length, n_quantiles)``, non-decreasing
        along the last axis.

    Examples
    --------
    Forecast 96 steps of two random walks:

    .. code-block:: python

        import numpy as np
        import pytensor

        from pytensor_ml.models.architectures.timestral_forecast import timestral_forecast

        inputs, quantiles = timestral_forecast("checkpoints/Timestral-5M", prediction_length=96)
        forecast = pytensor.function(inputs, quantiles)

        context = np.random.default_rng(0).standard_normal((2, 1, 2000)).cumsum(-1)
        forecast(context).shape  # (2, 1, 96, 21)
    """
    for name, value in (
        ("prediction_length", prediction_length),
        ("max_context", max_context),
        ("block_patches", block_patches),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1, and it is {value}.")

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    _check_config(config)
    _check_options(
        config,
        covariates=bool(past_covariates or known_covariates),
        known_covariates=bool(known_covariates),
        symmetric_averaging=symmetric_averaging,
    )

    keys = KeyMap()
    # Every parameter is bound to a checkpoint key and loaded below, so drawing them first is work
    # thrown away.
    with initial_values_from(EmptyInitializer()):
        model = _Timestral(config, keys)

    n_series, n_variates, n_steps = (None, None, None) if context_shape is None else context_shape
    known_steps = None if n_steps is None else n_steps + prediction_length

    context = pt.tensor("context", shape=(n_series, n_variates, n_steps))
    past = (
        pt.tensor("past_covariates", shape=(n_series, _covariate_count(past_covariates), n_steps))
        if past_covariates
        else None
    )
    known = (
        pt.tensor(
            "known_covariates", shape=(n_series, _covariate_count(known_covariates), known_steps)
        )
        if known_covariates
        else None
    )

    quantiles = _forecast(
        model,
        context,
        past,
        known,
        prediction_length=prediction_length,
        symmetric_averaging=symmetric_averaging,
        clip_nonnegative=clip_nonnegative,
        max_context=config["context_length"] if max_context is None else max_context,
        block_patches=min(
            model.block_size if block_patches is None else block_patches, model.block_size
        ),
        quantile_cap=quantile_cap,
        extreme_value_threshold=extreme_value_threshold,
    )
    quantiles.name = "quantiles"

    safetensors = import_safetensors()
    with safetensors.safe_open(directory / "model.safetensors", framework="numpy") as weights:
        keys.load(weights.get_tensor, weights.keys())

    return [variable for variable in (context, past, known) if variable is not None], quantiles


def encode_categorical_covariates(
    context: np.ndarray, codes: np.ndarray, *, max_context: int, smooth: float = 1.0
) -> np.ndarray:
    r"""
    Target-encode categorical covariates into the numeric covariates Timestral reads.

    In each series, category :math:`c` becomes

    .. math::

        \frac{s \, \bar{y} + \sum_{t : c_t = c} y_t}{s + |\{t : c_t = c\}|},

    where :math:`y` is the forward-filled target over the steps the model reads, :math:`\bar{y}`
    is its mean, and :math:`s` is ``smooth``. Missing codes form a category of their own, and a
    category the context never shows becomes the series mean.

    Parameters
    ----------
    context : numpy.ndarray
        Target of each series, of shape ``(series, steps)``, with NaN marking a missing value.
    codes : numpy.ndarray
        Category codes of shape ``(series, covariates, length)``, with NaN marking a missing one.
        ``length`` is ``steps`` for a past covariate and ``steps + prediction_length`` for a known
        one.
    max_context : int
        Number of most recent steps the model reads, as passed to :func:`timestral_forecast`.
    smooth : float, optional
        Weight of the series mean in each category mean. Default is 1.0.

    Returns
    -------
    encoded : numpy.ndarray
        Encoded covariates, shaped like ``codes``, to pass as past or known covariates.

    Examples
    --------
    Encode a weekday code known 96 steps past the end of two series:

    .. code-block:: python

        import numpy as np

        from pytensor_ml.models.architectures.timestral_forecast import (
            encode_categorical_covariates,
        )

        context = np.random.default_rng(0).standard_normal((2, 1, 2000)).cumsum(-1)
        weekday = np.tile(np.arange(2096) % 7, (2, 1, 1))

        known = encode_categorical_covariates(context[:, 0], weekday, max_context=2000)
        known.shape  # (2, 1, 2096)
    """
    codes = np.asarray(codes, dtype="float64")
    if np.isinf(codes).any():
        raise ValueError("Category codes must be finite or NaN, and codes holds an infinite value.")

    context = np.asarray(context, dtype="float64")
    n_steps = context.shape[-1]
    observed = np.isfinite(context)

    # The target is forward-filled from its first observation on. Earlier steps and steps the model
    # does not read stay out of the category means.
    last_observed = np.maximum.accumulate(np.where(observed, np.arange(n_steps), 0), axis=-1)
    filled = np.take_along_axis(np.where(observed, context, 0.0), last_observed, axis=-1)
    started = np.maximum.accumulate(observed, axis=-1)
    target = np.where(started & (np.arange(n_steps) >= n_steps - max_context), filled, np.nan)

    encoded = np.empty(codes.shape, dtype=pytensor.config.floatX)
    for series, covariate in np.ndindex(*codes.shape[:2]):
        row = codes[series, covariate]
        encoded[series, covariate] = _target_encode(target[series], row, smooth)
        # A missing code before the target starts is padding, not the missing category.
        padding = np.isnan(target[series]) & np.isnan(row[:n_steps])
        encoded[series, covariate, :n_steps][padding] = np.nan
    return encoded


def _target_encode(target: np.ndarray, codes: np.ndarray, smooth: float) -> np.ndarray:
    """Encode one row of codes against one target, whose NaN entries stay out of the means."""
    observed = np.isfinite(target)
    values = np.where(observed, target, 0.0)
    series_mean = values.sum() / max(observed.sum(), 1)

    past_codes = codes[: len(target)]
    categories = np.unique(past_codes[np.isfinite(past_codes)])
    missing, unseen = len(categories), len(categories) + 1

    seen = np.isin(codes, categories)
    slots = np.where(np.isnan(codes), missing, unseen)
    slots[seen] = np.searchsorted(categories, codes[seen])

    past_slots = slots[: len(target)]
    sums = np.bincount(past_slots, weights=values, minlength=unseen)
    counts = np.bincount(past_slots, weights=observed.astype("float64"), minlength=unseen)
    lookup = np.append((smooth * series_mean + sums) / (smooth + counts), series_mean)
    return lookup[slots]


def _covariate_count(covariates: bool | int) -> int | None:
    return None if isinstance(covariates, bool) else covariates


def _check_options(
    config: dict, *, covariates: bool, known_covariates: bool, symmetric_averaging: bool
) -> None:
    if covariates and not config["covariate_enabled"]:
        raise ValueError("This Timestral checkpoint was not trained with covariates.")

    if known_covariates and not _routes_known_future(config["block_schedule"]):
        raise ValueError(
            f"This Timestral checkpoint's block_schedule, {config['block_schedule']}, cannot carry "
            f"a known covariate's future to the targets."
        )

    levels = config["quantile_knots"]
    if symmetric_averaging and not np.allclose(
        np.add(levels, levels[::-1]), 1.0, rtol=0.0, atol=1e-9
    ):
        raise ValueError(
            f"Symmetric averaging reflects the quantile levels about 0.5, and quantile_knots, "
            f"{levels}, is not symmetric. Pass symmetric_averaging=False."
        )


def _routes_known_future(block_schedule: list[str]) -> bool:
    """Whether some time attention is followed by both another time attention and a variate
    attention, without which the future of a known covariate never reaches a target."""
    axes = [over_time for kind in block_schedule for over_time in _LAYER_KIND_AXES[kind]]
    return any(
        over_time and any(axes[i + 1 :]) and not all(axes[i + 1 :])
        for i, over_time in enumerate(axes)
    )


def _forecast(
    model: _Timestral,
    context: TensorVariable,
    past: TensorVariable | None,
    known: TensorVariable | None,
    *,
    prediction_length: int,
    symmetric_averaging: bool,
    clip_nonnegative: bool,
    max_context: int,
    block_patches: int,
    quantile_cap: float,
    extreme_value_threshold: float,
) -> TensorVariable:
    patch_size = model.patch_size
    n_targets = context.shape[1]
    horizon_steps = math.ceil(prediction_length / patch_size) * patch_size

    # The timestral package forward-fills the gaps of the targets here. The network zeroes every
    # unobserved value before reading it, so the fill changes nothing and is left out.
    values, observed = _observe(context)
    rows, masks, roles = [values], [observed], [pt.zeros((n_targets,), dtype="int64")]
    if past is not None:
        past_values, past_observed = _observe(past)
        rows.append(past_values)
        masks.append(past_observed)
        roles.append(pt.full((past.shape[1],), _ROLE_PAST_COVARIATE, dtype="int64"))
    if known is not None:
        known_values, known_observed = _observe(known)
        rows.append(known_values[..., :-prediction_length])
        masks.append(known_observed[..., :-prediction_length])
        roles.append(pt.full((known.shape[1],), _ROLE_KNOWN_COVARIATE, dtype="int64"))

    series_values = _pad_left_to_patches(
        pt.concatenate(rows, axis=1)[..., -max_context:], patch_size
    )
    series_observed = _pad_left_to_patches(
        pt.concatenate(masks, axis=1)[..., -max_context:], patch_size
    )
    n_series, n_rows = series_values.shape[0], series_values.shape[1]

    future = pt.zeros((n_series, n_rows, horizon_steps), dtype=values.type.dtype)
    future_observed = pt.zeros((n_series, n_rows, horizon_steps), dtype="bool")
    if known is not None:
        known_slots = (slice(None), slice(n_rows - known.shape[1], None), slice(prediction_length))
        future = pt.set_subtensor(future[known_slots], known_values[..., -prediction_length:])
        future_observed = pt.set_subtensor(
            future_observed[known_slots], known_observed[..., -prediction_length:]
        )

    if symmetric_averaging:
        # The mirrored pass forecasts the negated series. It rides along as extra series, which
        # never read each other, so one decode covers both passes.
        series_values = pt.concatenate([series_values, -series_values], axis=0)
        series_observed = pt.concatenate([series_observed, series_observed], axis=0)
        future = pt.concatenate([future, -future], axis=0)
        future_observed = pt.concatenate([future_observed, future_observed], axis=0)
    n_decoded = series_values.shape[0]

    quantiles = _decode_blocks(
        model,
        pt.join_dims(series_values, start_axis=0, n_axes=2),
        pt.join_dims(series_observed, start_axis=0, n_axes=2),
        role_ids=None if len(roles) == 1 else pt.tile(pt.concatenate(roles), n_decoded),
        rows_per_series=n_rows,
        future=pt.join_dims(future, start_axis=0, n_axes=2),
        future_observed=pt.join_dims(future_observed, start_axis=0, n_axes=2),
        n_patches=horizon_steps // patch_size,
        block_patches=block_patches,
        max_context=max_context,
        extreme_value_threshold=extreme_value_threshold,
    )
    quantiles = pt.split_dims(quantiles[:, :prediction_length], shape=(n_decoded, n_rows), axis=0)
    quantiles = quantiles[:, :n_targets]

    if quantile_cap > 0:
        quantiles = _cap(
            quantiles,
            series_values[:, :n_targets],
            series_observed[:, :n_targets],
            patch_size=patch_size,
            minimum_scale=model.minimum_scale,
            quantile_cap=quantile_cap,
        )
    if symmetric_averaging:
        n_original = n_decoded // 2
        quantiles = 0.5 * (quantiles[:n_original] - quantiles[n_original:, ..., ::-1])
    if clip_nonnegative:
        nonnegative = observed.any(axis=-1) & ((values >= 0) | ~observed).all(axis=-1)
        quantiles = pt.where(nonnegative[..., None, None], pt.maximum(quantiles, 0.0), quantiles)
    return quantiles


def _observe(x: TensorVariable) -> tuple[TensorVariable, TensorVariable]:
    """Split ``x`` into its values, zeroed where missing, and the mask of its finite entries."""
    observed = ~(pt.isnan(x) | pt.isinf(x))
    return pt.where(observed, x, 0.0), observed


def _pad_left_to_patches(x: TensorVariable, patch_size: int) -> TensorVariable:
    """Left-pad the last axis with zeros, which are unobserved in a mask, to whole patches."""
    padding = pt.zeros((x.shape[0], x.shape[1], -x.shape[2] % patch_size), dtype=x.type.dtype)
    return pt.concatenate([padding, x], axis=-1)


def _decode_blocks(
    model: _Timestral,
    context: TensorVariable,
    observed: TensorVariable,
    *,
    role_ids: TensorVariable | None,
    rows_per_series: TensorVariable,
    future: TensorVariable,
    future_observed: TensorVariable,
    n_patches: int,
    block_patches: int,
    max_context: int,
    extreme_value_threshold: float,
) -> TensorVariable:
    """
    Decode ``n_patches`` patches of packed rows block by block, shape ``(rows, steps, levels)``.

    After each block the context grows by it: a target carries its median, a known covariate its
    real future, and a past covariate a blank. Steps past ``max_context`` are dropped.
    """
    patch_size = model.patch_size
    median_index = model.levels.index(0.5)
    kept_steps = max(patch_size, max_context // patch_size * patch_size)

    blocks = []
    for start in range(0, n_patches, block_patches):
        size = min(block_patches, n_patches - start)
        block_steps = slice(start * patch_size, (start + size) * patch_size)

        if role_ids is None:
            quantiles = model.context_only(
                context,
                observed,
                pt.constant(size, dtype="int64"),
                rows_per_series=rows_per_series,
            )
        else:
            quantiles = model.with_covariates(
                context,
                observed,
                role_ids,
                future[:, block_steps],
                future_observed[:, block_steps],
                rows_per_series=rows_per_series,
            )
        if size > 1:
            quantiles = _refine(model, quantiles, context, observed, role_ids, size)
        blocks.append(quantiles)
        if start + size == n_patches:
            break

        median = quantiles[..., median_index]
        usable = ~(pt.isnan(median) | pt.isinf(median)) & (abs(median) < extreme_value_threshold)
        feedback, feedback_observed = pt.where(usable, median, 0.0), pt.ones_like(usable)
        if role_ids is not None:
            is_known = pt.eq(role_ids, _ROLE_KNOWN_COVARIATE)[:, None]
            is_past = pt.eq(role_ids, _ROLE_PAST_COVARIATE)[:, None]
            feedback = pt.where(is_known, future[:, block_steps], feedback)
            feedback = pt.where(is_past, 0.0, feedback)
            feedback_observed = pt.where(is_known, future_observed[:, block_steps], ~is_past)

        context = pt.concatenate([context, feedback], axis=-1)[:, -kept_steps:]
        observed = pt.concatenate([observed, feedback_observed], axis=-1)[:, -kept_steps:]

    return pt.concatenate(blocks, axis=1)


def _refine(
    model: _Timestral,
    quantiles: TensorVariable,
    context: TensorVariable,
    observed: TensorVariable,
    role_ids: TensorVariable | None,
    n_patches: int,
) -> TensorVariable:
    """
    Move a decoded block from the frame of the last context patch to the frame it was trained in.

    The first patch keeps the last context patch's location and scale. Each later patch takes the
    statistics of the observed context plus the medians of the block's earlier patches, which is
    causal per-patch normalization of the series when the medians are right. Covariate rows keep
    their quantiles.
    """
    patch_size = model.patch_size
    dtype = quantiles.type.dtype
    loc, scale = _causal_patch_statistics(context, observed, patch_size, model.minimum_scale)
    anchor_loc, anchor_scale = loc[:, -1, None, None], scale[:, -1, None, None]

    normalized = (quantiles - anchor_loc) / anchor_scale
    medians = pt.split_dims(
        normalized[..., model.levels.index(0.5)], shape=(n_patches, patch_size), axis=-1
    ).astype("float64")

    # Float64 running moments, which is how the checkpoint's training accumulated them.
    x, weights = context.astype("float64"), observed.astype("float64")
    count = weights.sum(axis=-1)
    mean = (x * weights).sum(axis=-1) / pt.maximum(count, 1.0)
    sum_of_squares = (weights * (x - mean[:, None]) ** 2).sum(axis=-1)

    # A median is clipped relative to the context mean, so a series at a large level keeps it.
    offset = mean
    limit = np.sqrt(np.finfo("float32").max) / 1e3

    def running_scale() -> TensorVariable:
        variance = pt.maximum(sum_of_squares / pt.maximum(count - 1.0, 1.0), 0.0)
        return pt.maximum(pt.sqrt(variance), model.minimum_scale)

    locs, scales = [anchor_loc[:, 0, 0]], [anchor_scale[:, 0, 0]]
    for patch in range(n_patches - 1):
        folded = medians[:, patch] * running_scale()[:, None] + (mean - offset)[:, None]
        folded = pt.clip(folded, -limit, limit) + offset[:, None]

        folded_mean = folded.mean(axis=-1)
        delta = folded_mean - mean
        total = count + patch_size
        sum_of_squares = (
            sum_of_squares
            + ((folded - folded_mean[:, None]) ** 2).sum(axis=-1)
            + delta**2 * count * patch_size / total
        )
        mean = mean + delta * patch_size / total
        count = total

        locs.append(mean.astype(dtype))
        scales.append(running_scale().astype(dtype))

    step_loc = pt.repeat(pt.stack(locs, axis=1), patch_size, axis=1)[..., None]
    step_scale = pt.repeat(pt.stack(scales, axis=1), patch_size, axis=1)[..., None]
    refined = _clamp_infinities(normalized * step_scale + step_loc)
    if role_ids is None:
        return refined
    return pt.where(pt.eq(role_ids, _ROLE_TARGET)[:, None, None], refined, quantiles)


def _cap(
    quantiles: TensorVariable,
    values: TensorVariable,
    observed: TensorVariable,
    *,
    patch_size: int,
    minimum_scale: float,
    quantile_cap: float,
) -> TensorVariable:
    """Clip each forecast to its observed context's range, widened by ``quantile_cap`` scales."""
    any_observed = observed.any(axis=-1)
    largest = pt.where(any_observed, pt.where(observed, values, -np.inf).max(axis=-1), 0.0)
    smallest = pt.where(any_observed, pt.where(observed, values, np.inf).min(axis=-1), 0.0)

    _, scale = _causal_patch_statistics(values, observed, patch_size, minimum_scale)
    margin = scale[..., -1] * quantile_cap
    return pt.clip(
        quantiles, (smallest - margin)[..., None, None], (largest + margin)[..., None, None]
    )
