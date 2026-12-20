# Regenerate the committed Timestral reference checkpoints, in an environment holding torch,
# safetensors, and Mistral's timestral package (https://github.com/mistralai/timestral):
#
#     python tests/data/generate_timestral_reference.py
#
# Each directory holds the config and weights the timestral package itself reads, plus the quantiles
# it computes from them on both of its forward paths and through its forecaster, so the parity tests
# need neither library.

from pathlib import Path

import numpy as np
import torch

from safetensors.torch import save_file
from timestral import TimestralForecaster
from timestral.config import TimestralConfig
from timestral.model import ROLE_KNOWN_COV, ROLE_PAST_COV, ROLE_TARGET, TimestralModel

HERE = Path(__file__).parent

PATCH_SIZE = 4
HORIZON_PATCHES = 2
# Three decoding blocks, the last one cut short.
PREDICTION_LENGTH = 21
# A context cap that is not a whole number of patches, blocks of one patch, which skip the move into
# the trained frame, and a cap on the forecasts tight enough to bind on the options checkpoint.
FORECASTER_OPTIONS = dict(max_context=22, per_shot_horizon_patches=1, quantile_real_cap_k=0.05)
# Three of those blocks, the last one cut short.
FORECASTER_OPTIONS_PREDICTION_LENGTH = 9

SHARED_CONFIG = dict(
    patch_size=PATCH_SIZE,
    num_heads=3,
    mlp_hidden_dim=16,
    block_size=HORIZON_PATCHES,
    context_length=64,
    quantile_width_factor=3.0,
)

CONFIGS = {
    # The settings of the released checkpoints, at a small size.
    "tiny_timestral": TimestralConfig(
        d_model=24,
        block_schedule=("time", "time_variate", "variate"),
        quantile_knots=(0.1, 0.25, 0.5, 0.75, 0.9),
        **SHARED_CONFIG,
    ),
    # Every option the released checkpoints leave at its other value.
    "tiny_timestral_options": TimestralConfig(
        d_model=12,
        block_schedule=("variate_time", "time", "variate"),
        quantile_knots=(0.1, 0.25, 0.5, 0.8, 0.9),
        rope_partial_factor=1.0,
        attn_bias=True,
        mlp_bias=True,
        time_attn_gate="none",
        variate_attn_gate="none",
        use_asinh=False,
        attend_missing_patches=False,
        **SHARED_CONFIG,
    ),
}


def context_only_case(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Four rows in three series. One row starts a patch later than its series does, one series
    starts a patch late, and one row has a wholly missing patch after its first observation."""
    values = rng.normal(loc=5.0, scale=3.0, size=(4, 12)).astype("float32")
    observed = np.ones((4, 12), dtype=bool)
    observed[1, :4] = False
    observed[2, :4] = False
    observed[2, 5:7] = False
    observed[3, 4:8] = False
    values[~observed] = 0.0

    return {"values": values, "observed": observed, "group_ids": np.array([0, 0, 1, 2])}


def covariate_case(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One series with a target, a known-future covariate and a past covariate, and one with a
    target and a known-future indicator, which the model scales differently."""
    values = rng.normal(loc=-2.0, scale=4.0, size=(5, 12)).astype("float32")
    observed = np.ones((5, 12), dtype=bool)
    observed[0, :4] = False
    values[~observed] = 0.0
    values[4] = rng.integers(0, 2, size=12)

    horizon = HORIZON_PATCHES * PATCH_SIZE
    known_rows = np.array([False, True, False, False, True])
    known_future = np.zeros((5, horizon), dtype="float32")
    known_future[1] = rng.normal(loc=-2.0, scale=4.0, size=horizon)
    known_future[4] = rng.integers(0, 2, size=horizon)
    known_future_mask = np.repeat(known_rows[:, None], horizon, axis=1)

    return {
        "values": values,
        "observed": observed,
        "group_ids": np.array([0, 0, 0, 1, 1]),
        "role_ids": np.array(
            [ROLE_TARGET, ROLE_KNOWN_COV, ROLE_PAST_COV, ROLE_TARGET, ROLE_KNOWN_COV]
        ),
        "known_future": known_future,
        "known_future_mask": known_future_mask,
    }


def plain_forecast_case(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Two series of two variates, longer than the trained context and not a whole number of
    patches. One series is positive, one variate starts late, and one has a gap."""
    context = rng.normal(size=(2, 2, 70)).cumsum(-1).astype("float32")
    context[0] = np.abs(context[0]) + 1.0
    context[1, 0, :20] = np.nan
    context[0, 1, 40:47] = np.nan

    return {"context": context}


def covariate_forecast_case(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Two univariate series with two past covariates, one numeric known covariate and one
    categorical known covariate, each with missing values."""
    context = rng.normal(size=(2, 1, 37)).cumsum(-1).astype("float32")
    context[0, 0, :3] = np.nan
    past = rng.normal(size=(2, 2, 37)).astype("float32")
    past[1, 0, 10:14] = np.nan
    known = rng.normal(size=(2, 1, 37 + PREDICTION_LENGTH)).astype("float32")
    known[0, 0, 40:43] = np.nan
    codes = rng.integers(0, 4, size=(2, 1, 37 + PREDICTION_LENGTH)).astype("float64")
    codes[0, 0, :3] = np.nan
    codes[1, 0, 10:20] = np.nan
    # A category the context never shows.
    codes[1, 0, -2:] = 9.0

    return {
        "context": context,
        "past_covariates": past,
        "known_covariates": known,
        "categorical_known_covariates": codes,
    }


def forecasts(model: TimestralModel, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Forecaster outputs for both cases. The mirrored pass needs symmetric quantile levels, so a
    checkpoint without them gets the single-pass forecasts alone."""
    forecaster = TimestralForecaster(model)
    levels = forecaster.quantile_levels
    symmetric = all(abs(low + high - 1.0) < 1e-9 for low, high in zip(levels, reversed(levels)))

    plain = plain_forecast_case(rng)
    covariate = covariate_forecast_case(rng)
    arrays = {f"plain_{key}": array for key, array in plain.items()}
    arrays |= {f"covariate_{key}": array for key, array in covariate.items()}
    arrays["prediction_length"] = np.asarray(PREDICTION_LENGTH)

    # The forecaster target-encodes a categorical covariate before the network reads it. Its
    # encoding is stored, so the parity tests can pass it as a numeric known covariate.
    codes = covariate["categorical_known_covariates"]
    inputs, mask = forecaster._as_context(covariate["context"], None)
    arrays["covariate_encoded_known_covariates"] = forecaster._encode_categorical(
        forecaster._as_categorical(
            codes, codes.shape[0], codes.shape[-1], "categorical_known_covariates"
        ),
        forecaster._encoding_target(inputs, mask),
    ).numpy()

    options = {"single_pass": {"symmetric_averaging": False, "clip_nonnegative": False}}
    if symmetric:
        options["default"] = {}
    for label, keywords in options.items():
        arrays[f"plain_{label}_quantiles"] = forecaster.forecast(
            plain["context"], PREDICTION_LENGTH, **keywords
        ).quantiles.numpy()
        arrays[f"covariate_{label}_quantiles"] = forecaster.forecast(
            covariate["context"],
            PREDICTION_LENGTH,
            past_covariates=covariate["past_covariates"],
            known_covariates=covariate["known_covariates"],
            categorical_known_covariates=covariate["categorical_known_covariates"],
            **keywords,
        ).quantiles.numpy()

    arrays["plain_forecaster_options_quantiles"] = (
        TimestralForecaster(model, **FORECASTER_OPTIONS)
        .forecast(plain["context"], FORECASTER_OPTIONS_PREDICTION_LENGTH, **options["single_pass"])
        .quantiles.numpy()
    )
    return arrays


def write(name: str, config: TimestralConfig) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    model = TimestralModel(config).eval()
    # The package initializes the forecast query at zero and every norm scale at one, which would
    # leave a loader that dropped either of them matching the reference.
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            if parameter_name.endswith(("forecast_query", "scale")):
                parameter.normal_()

    context = context_only_case(rng)
    covariate = covariate_case(rng)
    with torch.no_grad():
        context_quantiles = model.predict_block(
            torch.from_numpy(context["values"]),
            torch.from_numpy(context["observed"]),
            torch.from_numpy(context["group_ids"]),
            HORIZON_PATCHES,
        )
        covariate_quantiles = model.predict_block(
            torch.from_numpy(covariate["values"]),
            torch.from_numpy(covariate["observed"]),
            torch.from_numpy(covariate["group_ids"]),
            HORIZON_PATCHES,
            role_ids=torch.from_numpy(covariate["role_ids"]),
            known_future=torch.from_numpy(covariate["known_future"]),
            known_future_mask=torch.from_numpy(covariate["known_future_mask"]),
        )

    directory = HERE / name
    directory.mkdir(exist_ok=True)
    config.save(directory / "config.json")
    save_file(model.state_dict(), directory / "model.safetensors")
    np.savez(
        directory / "expected_outputs.npz",
        horizon_patches=HORIZON_PATCHES,
        context_quantiles=context_quantiles.numpy(),
        covariate_quantiles=covariate_quantiles.numpy(),
        **{f"context_{key}": array for key, array in context.items()},
        **{f"covariate_{key}": array for key, array in covariate.items()},
    )
    np.savez(directory / "expected_forecasts.npz", **forecasts(model, rng))


def main() -> None:
    for name, config in CONFIGS.items():
        write(name, config)


if __name__ == "__main__":
    main()
