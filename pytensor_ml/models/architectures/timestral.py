import numpy as np
import pytensor
import pytensor.tensor as pt

from pytensor.graph.basic import Variable
from pytensor.raise_op import Assert
from pytensor.tensor.variable import TensorVariable

from pytensor_ml.activations import Swish
from pytensor_ml.layers import Linear, RMSNorm, rotary_embedding, scaled_dot_product_attention
from pytensor_ml.models.loading.binding import bind_linear
from pytensor_ml.models.loading.keys import KeyMap, channels_last
from pytensor_ml.models.loading.registry import register_builder
from pytensor_ml.params import trainable
from pytensor_ml.state import ZeroInitializer

_ROLE_TARGET = 0
_ROLE_KNOWN_COVARIATE = 2

# The attention axes each layer kind runs, in order, before its feed-forward. True is the time axis.
_LAYER_KIND_AXES: dict[str, tuple[bool, ...]] = {
    "time": (True,),
    "variate": (False,),
    "time_variate": (True, False),
    "variate_time": (False, True),
}

# Whether each attention gate the package knows multiplies the merged heads by a sigmoid gate.
_ATTENTION_GATES = {"none": False, "sdpa_sigmoid": True}
_ONE_SERIES_LAYOUT = "Pass exactly one of group_ids and rows_per_series."

_silu = Swish()


@register_builder("TimestralModel")
def build_timestral(config: dict, keys: KeyMap) -> tuple[list[Variable], list[Variable]]:
    """
    Build Timestral's two forecasting graphs and record where each parameter loads from.

    Rows are packed: one row per variate of every series in the batch, with ``group_ids`` naming
    the series a row belongs to. The two outputs share every parameter and read different inputs,
    so compile each from the inputs it needs. A checkpoint whose ``covariate_enabled`` is false
    gets the context-only inputs and output alone.

    Parameters
    ----------
    config : dict
        Parsed ``config.json`` of a Timestral checkpoint.
    keys : KeyMap
        Filled with the checkpoint key of every parameter built.

    Returns
    -------
    data_inputs : list of Variable
        ``values`` and ``observed``, of shape ``(rows, steps)`` with ``steps`` a multiple of the
        patch size, ``group_ids`` of shape ``(rows,)``, and the scalar ``horizon_patches``, which
        only the context-only forecast reads. Then the inputs only the covariate forecast reads:
        ``role_ids`` of shape ``(rows,)``, holding 0 for a target, 1 for a past covariate and 2
        for a known covariate, and ``known_future`` and ``known_future_mask`` of shape
        ``(rows, horizon_steps)``. Their width sets the covariate forecast's horizon, which is at
        most ``block_size`` patches.
    outputs : list of Variable
        The context-only forecast and the covariate forecast. Each holds quantiles of shape
        ``(rows, horizon_steps, n_quantiles)``, non-decreasing along the last axis.
    """
    _check_config(config)
    model = _Timestral(config, keys)

    values = pt.matrix("values")
    observed = pt.matrix("observed", dtype="bool")
    group_ids = pt.vector("group_ids", dtype="int64")
    horizon_patches = pt.scalar("horizon_patches", dtype="int64")

    context_forecast = model.context_only(values, observed, horizon_patches, group_ids=group_ids)
    context_forecast.name = "context_forecast"
    inputs: list[Variable] = [values, observed, group_ids, horizon_patches]
    if not config["covariate_enabled"]:
        return inputs, [context_forecast]

    role_ids = pt.vector("role_ids", dtype="int64")
    known_future = pt.matrix("known_future")
    known_future_mask = pt.matrix("known_future_mask", dtype="bool")

    covariate_forecast = model.with_covariates(
        values, observed, role_ids, known_future, known_future_mask, group_ids=group_ids
    )
    covariate_forecast.name = "covariate_forecast"
    inputs += [role_ids, known_future, known_future_mask]
    return inputs, [context_forecast, covariate_forecast]


def _check_config(config: dict) -> None:
    # Either of these would load cleanly and forecast wrong numbers.
    if config["stabilize_with_global"]:
        raise ValueError(
            "Timestral's stabilize_with_global is True, which changes the input scaling and is not "
            "implemented here."
        )
    for key in ("time_attn_gate", "variate_attn_gate"):
        if config[key] not in _ATTENTION_GATES:
            raise ValueError(
                f"Timestral's {key} is {config[key]!r}, which is not implemented here. Known: "
                f"{sorted(_ATTENTION_GATES)}."
            )


class _Timestral:
    def __init__(self, config: dict, keys: KeyMap):
        d_model = config["d_model"]
        self.d_model = d_model
        self.patch_size = config["patch_size"]
        self.block_size = config["block_size"]
        self.minimum_scale = config["minimum_scale"]
        self.use_asinh = config["use_asinh"]
        self.attend_missing_patches = config["attend_missing_patches"]
        self.levels = [float(level) for level in config["quantile_knots"]]
        self.width_factor = config["quantile_width_factor"]

        self.patch_proj = _ResidualBlock(
            "patch_proj", n_in=2 * self.patch_size, n_hidden=4 * d_model, n_out=d_model, bias=True
        )
        initializer = ZeroInitializer()
        self.forecast_query = trainable(
            initializer.initial_value((d_model,)),
            "forecast_query",
            initializer=initializer,
            layer_name="forecast_query",
        )
        head_dim = d_model // config["num_heads"]
        self.blocks = [
            _Block(
                f"layer_{i}",
                axes=_LAYER_KIND_AXES[kind],
                d_model=d_model,
                n_head=config["num_heads"],
                hidden_dim=config["mlp_hidden_dim"],
                epsilon=config["norm_eps"],
                rotary_dim=int(head_dim * config["rope_partial_factor"]),
                rotary_base=config["rope_theta"],
                attn_bias=config["attn_bias"],
                mlp_bias=config["mlp_bias"],
                time_gated=_ATTENTION_GATES[config["time_attn_gate"]],
                variate_gated=_ATTENTION_GATES[config["variate_attn_gate"]],
            )
            for i, kind in enumerate(config["block_schedule"])
        ]
        self.out_norm = RMSNorm("out_norm", n_in=d_model, epsilon=config["norm_eps"])
        self.head = _ResidualBlock(
            "head",
            n_in=d_model,
            n_hidden=4 * d_model,
            n_out=self.patch_size * len(self.levels),
            bias=False,
        )

        self.patch_proj.bind(keys, "representation", "patch_proj")
        keys.bind(self.forecast_query, "representation", "forecast_query")
        for i, block in enumerate(self.blocks):
            with keys.scope("transformer", "layers", str(i)):
                block.bind(keys)
        _bind_rms_norm(keys, self.out_norm, "transformer", "out_norm")
        self.head.bind(keys, "head", "projection")

    def context_only(
        self,
        values: TensorVariable,
        observed: TensorVariable,
        horizon_patches: TensorVariable,
        *,
        group_ids: TensorVariable | None = None,
        rows_per_series: TensorVariable | None = None,
    ) -> TensorVariable:
        """
        Forecast from the context alone: one forecast token per horizon patch after it.

        Exactly one of ``group_ids`` and ``rows_per_series`` says which rows share a series.
        ``group_ids`` names the series of each row, and every row is scored against every other
        row with the pairs of different series masked. ``rows_per_series`` declares that every
        series holds that many consecutive rows, and variate attention then runs within each
        series, at a cost linear in the number of series.
        """
        values = self._whole_patches(values, "values")
        observed = self._whole_patches(observed, "observed")
        n_context = values.shape[1] // self.patch_size

        scaled, loc, scale = self._scale(values, observed)
        slot_valid = _with_query_slots(self._key_validity(observed), horizon_patches)
        if group_ids is not None and rows_per_series is None:
            variate_mask = _variate_mask(group_ids, slot_valid)
        elif rows_per_series is not None and group_ids is None:
            variate_mask = _series_variate_mask(slot_valid, rows_per_series)
        else:
            raise ValueError(_ONE_SERIES_LAYOUT)

        quantiles = self._decode(
            self._tokens(scaled, observed, horizon_patches),
            # A context token reads its own valid past. A forecast token reads the whole valid
            # context and the forecast tokens before it, which is the same causal rule over the
            # joined sequence.
            _causal_mask(slot_valid)[:, None],
            variate_mask,
            # The timestral package offsets each row's positions by its series' first observed
            # patch. Rotary attention reads only position differences within a row, so the offset
            # changes nothing and is left out.
            pt.arange(n_context + horizon_patches),
            n_context,
            rows_per_series,
        )
        return self._denormalize(quantiles, loc[:, -1], scale[:, -1])

    def with_covariates(
        self,
        values: TensorVariable,
        observed: TensorVariable,
        role_ids: TensorVariable,
        known_future: TensorVariable,
        known_future_mask: TensorVariable,
        *,
        group_ids: TensorVariable | None = None,
        rows_per_series: TensorVariable | None = None,
    ) -> TensorVariable:
        """
        Forecast with covariate rows: an encoder token and a forecast token for every patch of the
        context and the horizon, so a known covariate's future values are keys.

        ``group_ids`` and ``rows_per_series`` are as in :meth:`context_only`.
        """
        values = self._whole_patches(values, "values")
        observed = self._whole_patches(observed, "observed")
        # Past one block, a forecast token would read encoder tokens of the horizon's first block,
        # which hold no target values. The model was never trained on that layout.
        known_future = _require(
            self._whole_patches(known_future, "known_future"),
            known_future.shape[1] <= self.block_size * self.patch_size,
            f"The covariate forecast decodes one block, so known_future can hold at most "
            f"{self.block_size} patches of {self.patch_size} steps.",
        )
        known_future_mask = self._whole_patches(known_future_mask, "known_future_mask")
        n_context = values.shape[1] // self.patch_size
        is_target = pt.eq(role_ids, _ROLE_TARGET)
        is_known = pt.eq(role_ids, _ROLE_KNOWN_COVARIATE)

        window = pt.concatenate([values, known_future], axis=-1)
        window_observed = pt.concatenate([observed, known_future_mask], axis=-1)
        n_patches = window.shape[1] // self.patch_size

        scaled, loc, scale = self._scale(window, window_observed)
        # A known covariate is seen whole, so its statistics do not have to be causal. An indicator
        # row is left on its 0/1 scale.
        row_loc, row_scale, is_indicator = _whole_row_statistics(
            window, window_observed, self.minimum_scale
        )
        known_scaled = _standardize(window, row_loc, row_scale, window_observed)
        if self.use_asinh:
            known_scaled = pt.where(is_indicator, known_scaled, pt.arcsinh(known_scaled))
        scaled = pt.where(is_known[:, None], known_scaled, scaled)
        loc = pt.where(is_known[:, None], row_loc, loc)
        scale = pt.where(is_known[:, None], row_scale, scale)

        key_valid = self._key_validity(window_observed)
        slot_valid = _with_query_slots(key_valid, n_patches)
        if group_ids is not None and rows_per_series is None:
            variate_mask = _variate_mask(
                group_ids, slot_valid, _forbidden_pairs(is_target, is_known)
            )
        elif rows_per_series is not None and group_ids is None:
            by_series = (-1, rows_per_series)
            variate_mask = _series_variate_mask(
                slot_valid,
                rows_per_series,
                _forbidden_pairs(is_target.reshape(by_series), is_known.reshape(by_series)),
            )
        else:
            raise ValueError(_ONE_SERIES_LAYOUT)

        quantiles = self._decode(
            self._tokens(scaled, window_observed, n_patches),
            _window_time_mask(key_valid, n_context, self.block_size, is_known),
            variate_mask,
            pt.tile(pt.arange(n_patches), 2),
            n_patches,
            rows_per_series,
        )
        return self._denormalize(
            quantiles[:, n_context:], loc[:, n_context - 1], scale[:, n_context - 1]
        )

    def _whole_patches(self, steps: TensorVariable, name: str) -> TensorVariable:
        # The compiled graph checks shapes before it reaches this check, so a ragged last patch is
        # cut first. Otherwise a broadcast error that names nothing would be raised in its place.
        n_steps = self.patch_size * (steps.shape[1] // self.patch_size)
        return _require(
            steps[:, :n_steps],
            pt.eq(steps.shape[1], n_steps),
            f"The number of steps in {name} must be a multiple of the patch size, {self.patch_size}.",
        )

    def _patches(self, steps: TensorVariable) -> TensorVariable:
        n_patches = steps.shape[-1] // self.patch_size
        return pt.split_dims(steps, shape=(n_patches, self.patch_size), axis=-1)

    def _scale(
        self, values: TensorVariable, observed: TensorVariable
    ) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
        """Normalize each patch by the statistics of everything observed up to its end."""
        loc, scale = _causal_patch_statistics(values, observed, self.patch_size, self.minimum_scale)
        scaled = _standardize(
            values,
            pt.repeat(loc, self.patch_size, axis=-1),
            pt.repeat(scale, self.patch_size, axis=-1),
            observed,
        )
        if self.use_asinh:
            scaled = pt.arcsinh(scaled)
        return scaled, loc, scale

    def _tokens(
        self, scaled: TensorVariable, observed: TensorVariable, n_queries: TensorVariable
    ) -> TensorVariable:
        """One embedded token per patch, then ``n_queries`` copies of the forecast query."""
        missing = (~observed).astype(scaled.type.dtype)
        embedded = self.patch_proj(
            pt.concatenate([self._patches(scaled), self._patches(missing)], axis=-1)
        )
        queries = pt.broadcast_to(self.forecast_query, (scaled.shape[0], n_queries, self.d_model))
        return pt.concatenate([embedded, queries], axis=1)

    def _key_validity(self, observed: TensorVariable) -> TensorVariable:
        """Which patches of each row attention may read, shape ``(rows, n_patches)``."""
        observed_patches = self._patches(observed).any(axis=-1)
        if not self.attend_missing_patches:
            return observed_patches
        # A patch after the row's first observation is a valid key even when it is empty. The
        # all-missing patches before it are padding.
        # The count is an integer: a bool cumsum has a bool type and an integer value on
        # pytensor 3.4, which fails constant folding.
        return pt.cumsum(observed_patches.astype("int64"), axis=-1) > 0

    def _decode(
        self,
        tokens: TensorVariable,
        time_mask: TensorVariable,
        variate_mask: TensorVariable,
        positions: TensorVariable,
        n_encoder: TensorVariable,
        rows_per_series: TensorVariable | None,
    ) -> TensorVariable:
        """Run the transformer and return normalized quantiles, ``(rows, patches, steps, levels)``."""
        time_mask, variate_mask = _additive(time_mask), _additive(variate_mask)
        hidden = tokens
        for block in self.blocks:
            hidden = block(hidden, time_mask, variate_mask, positions, rows_per_series)

        raw = self.head(self.out_norm(hidden)[:, n_encoder:])
        raw = pt.split_dims(raw, shape=(self.patch_size, len(self.levels)), axis=-1)
        return _monotone_quantiles(raw, self.levels, self.width_factor)

    def _denormalize(
        self, quantiles: TensorVariable, loc: TensorVariable, scale: TensorVariable
    ) -> TensorVariable:
        """Return ``(rows, patches, steps, levels)`` quantiles to the scale of the last context patch."""
        flat = pt.join_dims(quantiles, start_axis=1, n_axes=2)
        if self.use_asinh:
            flat = pt.sinh(flat)
        return _clamp_infinities(flat * scale[:, None, None] + loc[:, None, None])


class _Block:
    """One pre-norm residual attention per axis of the layer kind, then a SwiGLU feed-forward."""

    def __init__(
        self,
        name: str,
        *,
        axes: tuple[bool, ...],
        d_model: int,
        n_head: int,
        hidden_dim: int,
        epsilon: float,
        rotary_dim: int,
        rotary_base: float,
        attn_bias: bool,
        mlp_bias: bool,
        time_gated: bool,
        variate_gated: bool,
    ):
        self.axes = axes
        self.d_model = d_model
        self.hidden_dim = hidden_dim

        self.attention_norms = [
            RMSNorm(f"{name}_attn_norm_{i}", n_in=d_model, epsilon=epsilon)
            for i in range(len(axes))
        ]
        self.attentions = [
            _Attention(
                f"{name}_attn_{i}",
                d_model=d_model,
                n_head=n_head,
                rotary_dim=rotary_dim,
                rotary_base=rotary_base,
                bias=attn_bias,
                gated=time_gated if over_time else variate_gated,
            )
            for i, over_time in enumerate(axes)
        ]
        self.mlp_norm = RMSNorm(f"{name}_mlp_norm", n_in=d_model, epsilon=epsilon)
        self.mlp_in = Linear(f"{name}_mlp_in", n_in=d_model, n_out=2 * hidden_dim, bias=mlp_bias)
        self.mlp_out = Linear(f"{name}_mlp_out", n_in=hidden_dim, n_out=d_model, bias=mlp_bias)

    def __call__(
        self,
        x: TensorVariable,
        time_mask: TensorVariable,
        variate_mask: TensorVariable,
        positions: TensorVariable,
        rows_per_series: TensorVariable | None,
    ) -> TensorVariable:
        for over_time, norm, attention in zip(self.axes, self.attention_norms, self.attentions):
            if over_time:
                x = x + attention(norm(x), time_mask, positions)
                continue

            # Variate attention treats the patches as the batch and the rows as the sequence, and
            # has no positional encoding.
            by_patch = norm(x).swapaxes(0, 1)
            if rows_per_series is None:
                attended = attention(by_patch, variate_mask)
            else:
                # Each series of each patch is its own short sequence.
                by_series = by_patch.reshape((-1, rows_per_series, self.d_model))
                attended = attention(by_series, variate_mask).reshape(by_patch.shape)
            x = x + attended.swapaxes(0, 1)

        fused = self.mlp_in(self.mlp_norm(x))
        gate, up = fused[..., : self.hidden_dim], fused[..., self.hidden_dim :]
        return x + self.mlp_out(gate * _silu(up))

    def bind(self, keys: KeyMap) -> None:
        for i, (norm, attention) in enumerate(zip(self.attention_norms, self.attentions)):
            _bind_rms_norm(keys, norm, "attn_norms", str(i))
            attention.bind(keys, "attns", str(i))
        _bind_rms_norm(keys, self.mlp_norm, "mlp_norm")
        bind_linear(keys, self.mlp_in, "mlp", "w12", transform=channels_last)
        bind_linear(keys, self.mlp_out, "mlp", "w3", transform=channels_last)


class _Attention:
    """Multi-head attention with an optional sigmoid gate on its merged heads."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        n_head: int,
        rotary_dim: int,
        rotary_base: float,
        bias: bool,
        gated: bool,
    ):
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.rotary_dim = rotary_dim
        self.rotary_base = rotary_base

        self.qkv_proj = Linear(f"{name}_qkv_proj", n_in=d_model, n_out=3 * d_model, bias=bias)
        self.out_proj = Linear(f"{name}_out_proj", n_in=d_model, n_out=d_model, bias=bias)
        self.gate_proj = (
            Linear(f"{name}_gate_proj", n_in=d_model, n_out=d_model, bias=bias) if gated else None
        )

    def __call__(
        self, x: TensorVariable, mask: TensorVariable, positions: TensorVariable | None = None
    ) -> TensorVariable:
        """Attend over axis 1 of ``x``, rotating queries and keys when ``positions`` is given."""
        # The checkpoint lays the fused projection out as (qkv, head_dim, n_head).
        qkv = pt.split_dims(self.qkv_proj(x), shape=(3, self.head_dim, self.n_head), axis=-1)
        q, k, v = (qkv[:, :, i].transpose(0, 3, 1, 2) for i in range(3))

        if positions is not None:
            q, k = (
                rotary_embedding(
                    states, positions, base=self.rotary_base, rotary_dim=self.rotary_dim
                )
                for states in (q, k)
            )

        attended = scaled_dot_product_attention(q, k, v, mask=mask)
        attended = pt.join_dims(attended.swapaxes(-3, -2), start_axis=-2, n_axes=2)

        if self.gate_proj is not None:
            attended = attended * pt.sigmoid(self.gate_proj(x))
        return self.out_proj(attended)

    def bind(self, keys: KeyMap, *parts: str) -> None:
        bind_linear(keys, self.qkv_proj, *parts, "wQKV", transform=channels_last)
        bind_linear(keys, self.out_proj, *parts, "wO", transform=channels_last)
        if self.gate_proj is not None:
            bind_linear(keys, self.gate_proj, *parts, "_gate", transform=channels_last)


class _ResidualBlock:
    """A two-layer SiLU network plus a linear skip from its input."""

    def __init__(self, name: str, *, n_in: int, n_hidden: int, n_out: int, bias: bool):
        self.hidden = Linear(f"{name}_hidden", n_in=n_in, n_out=n_hidden, bias=bias)
        self.output = Linear(f"{name}_output", n_in=n_hidden, n_out=n_out, bias=bias)
        self.residual = Linear(f"{name}_residual", n_in=n_in, n_out=n_out, bias=bias)

    def __call__(self, x: TensorVariable) -> TensorVariable:
        return self.output(_silu(self.hidden(x))) + self.residual(x)

    def bind(self, keys: KeyMap, *parts: str) -> None:
        bind_linear(keys, self.hidden, *parts, "hidden_layer", transform=channels_last)
        bind_linear(keys, self.output, *parts, "output_layer", transform=channels_last)
        bind_linear(keys, self.residual, *parts, "residual_layer", transform=channels_last)


def _bind_rms_norm(keys: KeyMap, norm: RMSNorm, *parts: str) -> None:
    # The layer types the scale as optional because a norm without an affine transform owns none.
    assert norm.scale is not None
    keys.bind(norm.scale, *parts, "scale")


def _require(value: TensorVariable, condition: TensorVariable, message: str) -> TensorVariable:
    """Return ``value``, raising ``message`` when the graph runs with ``condition`` false."""
    checked = Assert(message)(value, condition)
    assert isinstance(checked, TensorVariable)
    return checked


def _causal_patch_statistics(
    values: TensorVariable, observed: TensorVariable, patch_size: int, minimum_scale: float
) -> tuple[TensorVariable, TensorVariable]:
    """
    Mean and standard deviation of everything observed up to the end of each patch.

    Returns
    -------
    loc : TensorVariable
        Shape ``(rows, n_patches)``, at the dtype of ``values``.
    scale : TensorVariable
        Shape ``(rows, n_patches)``, floored at ``minimum_scale``.
    """
    # The checkpoint was trained on float64 running statistics, and a long context at float32 drifts
    # away from them.
    x = values.astype("float64")
    weights = observed.astype("float64")

    count = pt.maximum(pt.cumsum(weights, axis=-1), 1.0)
    means = pt.cumsum(weights * x, axis=-1) / count
    previous_means = pt.concatenate([pt.zeros_like(means[..., :1]), means[..., :-1]], axis=-1)
    sum_of_squares = pt.cumsum((x - previous_means) * (x - means) * weights, axis=-1)
    scales = pt.maximum(pt.sqrt(sum_of_squares / pt.maximum(count - 1.0, 1.0)), minimum_scale)

    last_step = slice(patch_size - 1, None, patch_size)
    dtype = values.type.dtype
    return means[..., last_step].astype(dtype), scales[..., last_step].astype(dtype)


def _whole_row_statistics(
    values: TensorVariable, observed: TensorVariable, minimum_scale: float
) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
    """
    Mean and standard deviation of each row over all of its observed steps.

    A row whose observed values are all 0 or 1 is an indicator, and keeps a location of 0 and a
    scale of 1.

    Returns
    -------
    loc : TensorVariable
        Shape ``(rows, 1)``.
    scale : TensorVariable
        Shape ``(rows, 1)``.
    is_indicator : TensorVariable
        Boolean, shape ``(rows, 1)``.
    """
    weights = observed.astype(values.type.dtype)
    count = pt.maximum(weights.sum(axis=-1, keepdims=True), 1.0)
    loc = (values * weights).sum(axis=-1, keepdims=True) / count
    variance = (((values - loc) * weights) ** 2).sum(axis=-1, keepdims=True) / count
    scale = pt.maximum(pt.sqrt(variance), minimum_scale)

    zero_or_one = pt.eq(values, 0.0) | pt.eq(values, 1.0) | ~observed
    is_indicator = zero_or_one.all(axis=-1, keepdims=True) & observed.any(axis=-1, keepdims=True)

    return pt.where(is_indicator, 0.0, loc), pt.where(is_indicator, 1.0, scale), is_indicator


def _standardize(
    values: TensorVariable, loc: TensorVariable, scale: TensorVariable, observed: TensorVariable
) -> TensorVariable:
    """Standardize the observed entries and zero the rest."""
    epsilon = np.finfo(values.type.dtype).eps
    return pt.where(observed, (values - loc) / pt.maximum(scale, epsilon), 0.0)


def _monotone_quantiles(
    raw: TensorVariable, levels: list[float], width_factor: float
) -> TensorVariable:
    """
    Non-crossing quantiles along the last axis of the head's raw outputs.

    The median channel is free. Every other channel sits a non-negative step beyond its neighbor
    toward the median, and the step scales with the probability gap between the two levels.
    """
    median_index = levels.index(0.5)
    gaps = np.zeros(len(levels))
    gaps[median_index + 1 :] = np.diff(levels)[median_index:]
    gaps[:median_index] = np.diff(levels)[:median_index]

    increments = width_factor * gaps.astype(raw.type.dtype) * pt.softplus(raw)
    median = raw[..., median_index : median_index + 1]
    above = pt.cumsum(increments[..., median_index + 1 :], axis=-1)
    below = pt.cumsum(increments[..., :median_index][..., ::-1], axis=-1)[..., ::-1]

    largest = np.finfo(raw.type.dtype).max
    return pt.clip(
        pt.concatenate([median - below, median, median + above], axis=-1), -largest, largest
    )


def _clamp_infinities(values: TensorVariable) -> TensorVariable:
    """
    Replace an infinity with the nearest finite value along the last axis, or 0 when there is none.

    NaN passes through, so an unstable forecast still shows up as one.
    """
    finite = ~(pt.isinf(values) | pt.isnan(values))
    largest = pt.where(finite, values, -np.inf).max(axis=-1, keepdims=True)
    smallest = pt.where(finite, values, np.inf).min(axis=-1, keepdims=True)

    clamped = pt.where(pt.eq(values, np.inf), largest, values)
    clamped = pt.where(pt.eq(values, -np.inf), smallest, clamped)
    return pt.where(pt.isinf(clamped), 0.0, clamped)


def _with_query_slots(key_valid: TensorVariable, n_queries: TensorVariable) -> TensorVariable:
    """Extend the patches' key validity with ``n_queries`` forecast queries, which are all valid."""
    queries = pt.ones((key_valid.shape[0], n_queries), dtype="bool")
    return pt.concatenate([key_valid, queries], axis=1)


def _additive(mask: TensorVariable) -> TensorVariable:
    """Turn a boolean may-attend mask into the additive mask the attention scores take."""
    return pt.where(mask, 0.0, -np.inf).astype(pytensor.config.floatX)


def _causal_mask(key_valid: TensorVariable) -> TensorVariable:
    """Causal mask over valid keys, shape ``(rows, n, n)``, with the diagonal always open."""
    n = key_valid.shape[-1]
    index = pt.arange(n)
    causal = index[None, :] <= index[:, None]
    return (causal[None] & key_valid[:, None, :]) | pt.eye(n, dtype="bool")[None]


def _window_time_mask(
    key_valid: TensorVariable,
    n_context: TensorVariable,
    block_size: int,
    bidirectional_rows: TensorVariable,
) -> TensorVariable:
    """
    Time mask over an encoder token and a decoder token per patch, shape ``(rows, 1, 2n, 2n)``.

    An encoder token reads valid encoder tokens causally, or all of them on a bidirectional row,
    and never a decoder token. A decoder token reads the valid encoder tokens before its block and
    the decoder tokens of its block causally. Decoding blocks are ``block_size`` patches wide and
    start at ``n_context``.
    """
    rows, n = key_valid.shape[0], key_valid.shape[1]
    index = pt.arange(n)
    diagonal = pt.eye(n, dtype="bool")
    causal = index[None, :] <= index[:, None]

    active = index >= n_context
    block_start = n_context + block_size * (pt.maximum(index - n_context, 0) // block_size)
    block_start = pt.where(active, block_start, 0)

    encoder = pt.where(
        bidirectional_rows[:, None, None],
        key_valid[:, None, :] | diagonal[None],
        _causal_mask(key_valid),
    )
    decoder_to_encoder = (
        active[None, :, None] & (index[None, None, :] < block_start[None, :, None])
    ) & key_valid[:, None, :]
    same_block = pt.eq(block_start[:, None], block_start[None, :])
    decoder = (same_block & causal & active[:, None] & active[None, :]) | diagonal

    top = pt.concatenate([encoder, pt.zeros((rows, n, n), dtype="bool")], axis=2)
    bottom = pt.concatenate(
        [decoder_to_encoder, pt.broadcast_to(decoder[None], (rows, n, n))], axis=2
    )
    return pt.concatenate([top, bottom], axis=1)[:, None]


def _forbidden_pairs(is_target: TensorVariable, is_known: TensorVariable) -> TensorVariable:
    """
    Reader-to-key pairs variate attention must not open, over the last axis of the role flags.

    A covariate never reads a target, and a known covariate never reads a causal row, whose future
    it could otherwise pass back to that row.
    """
    return (~is_target[..., :, None] & is_target[..., None, :]) | (
        is_known[..., :, None] & ~is_known[..., None, :]
    )


def _series_variate_mask(
    slot_valid: TensorVariable,
    rows_per_series: TensorVariable,
    forbidden: TensorVariable | None = None,
) -> TensorVariable:
    """
    Row-to-row mask within each series for every token slot, when every series holds
    ``rows_per_series`` consecutive rows. Shape ``(slots * series, 1, rows_per_series,
    rows_per_series)``, with ``forbidden`` of shape ``(series, rows_per_series, rows_per_series)``.
    """
    key_valid = slot_valid.T.reshape((slot_valid.shape[1], -1, rows_per_series))
    mask = key_valid[:, :, None, :]
    if forbidden is not None:
        mask = mask & ~forbidden[None]
    mask = mask | pt.eye(rows_per_series, dtype="bool")
    return pt.join_dims(mask, start_axis=0, n_axes=2)[:, None]


def _variate_mask(
    group_ids: TensorVariable, slot_valid: TensorVariable, forbidden: TensorVariable | None = None
) -> TensorVariable:
    """
    Row-to-row mask for every token slot, shape ``(slots, 1, rows, rows)``.

    A row reads the rows of its own series whose token at that slot is a valid key, never a
    forbidden pair, and always itself.
    """
    same_series = pt.eq(group_ids[:, None], group_ids[None, :])
    mask = same_series[None] & slot_valid.T[:, None, :]
    if forbidden is not None:
        mask = mask & ~forbidden[None]
    return (mask | pt.eye(group_ids.shape[0], dtype="bool")[None])[:, None]
