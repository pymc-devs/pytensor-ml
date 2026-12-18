import json

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from safetensors import safe_open

from pytensor_ml.models import build_from_config
from pytensor_ml.models.architectures.timestral import _clamp_infinities, _monotone_quantiles
from tests.conftest import REFERENCE_DATA

CONTEXT_INPUTS = ["values", "observed", "group_ids", "horizon_patches"]
COVARIATE_INPUTS = [
    "values",
    "observed",
    "group_ids",
    "role_ids",
    "known_future",
    "known_future_mask",
]
floatX = pytensor.config.floatX


# The first checkpoint has the settings of the released ones. The second flips every option they
# leave alone: no gates, attention and feed-forward biases, a variate_time layer, full-width rotary,
# no asinh, and missing patches left out of the keys.
@pytest.fixture(scope="module", params=["tiny_timestral", "tiny_timestral_options"])
def directory(request):
    return REFERENCE_DATA / request.param


@pytest.fixture(scope="module")
def config(directory):
    # Timestral's config.json names no architecture, so the marker a builder dispatches on is added.
    return {
        **json.loads((directory / "config.json").read_text()),
        "architectures": ["TimestralModel"],
    }


@pytest.fixture(scope="module")
def expected(directory):
    return np.load(directory / "expected_outputs.npz")


@pytest.fixture(scope="module")
def loaded(directory, config):
    inputs, outputs, keys = build_from_config(config)
    with safe_open(directory / "model.safetensors", framework="numpy") as weights:
        unused = keys.load(weights.get_tensor, weights.keys())

    return {variable.name: variable for variable in inputs}, outputs, unused


@pytest.fixture(scope="module")
def context_forecast(loaded):
    inputs, outputs, _ = loaded
    return pytensor.function([inputs[name] for name in CONTEXT_INPUTS], outputs[0])


@pytest.fixture(scope="module")
def covariate_forecast(loaded):
    inputs, outputs, _ = loaded
    return pytensor.function([inputs[name] for name in COVARIATE_INPUTS], outputs[1])


def reference_arguments(expected, case, names):
    arguments = {name: expected[f"{case}_{name}"] for name in names if name != "horizon_patches"}
    return {
        name: array.astype(floatX) if array.dtype.kind == "f" else array
        for name, array in arguments.items()
    }


def test_every_checkpoint_tensor_loads_into_a_parameter(loaded):
    """Loading raises when a parameter has no tensor, so an empty remainder means the key map and the
    checkpoint name the same set."""
    _, _, unused = loaded

    assert unused == []


def test_a_loaded_model_forecasts_what_timestral_forecasts_from_context_alone(
    context_forecast, expected
):
    """The context has two rows in one series, rows that start a patch late, and a row with a
    wholly missing patch after its first observation, so the padding rule, the key validity and the
    variate attention all reach the output. The checkpoints under tests/data are ones the timestral
    package itself reads -- see the script beside them to regenerate."""
    quantiles = context_forecast(
        **reference_arguments(expected, "context", CONTEXT_INPUTS),
        horizon_patches=expected["horizon_patches"],
    )

    np.testing.assert_allclose(quantiles, expected["context_quantiles"], rtol=1e-4, atol=1e-5)


def test_a_loaded_model_forecasts_what_timestral_forecasts_with_covariates(
    covariate_forecast, expected
):
    """One series carries a target, a known covariate and a past covariate, and another carries a
    target and a 0/1 known covariate, which the model scales by a different rule."""
    quantiles = covariate_forecast(**reference_arguments(expected, "covariate", COVARIATE_INPUTS))

    np.testing.assert_allclose(quantiles, expected["covariate_quantiles"], rtol=1e-4, atol=1e-5)


def test_the_covariate_forecast_refuses_a_horizon_past_one_block(covariate_forecast, expected):
    """The timestral package asserts the same limit. Past it the graph still runs, on a token
    layout the model was never trained on."""
    arguments = reference_arguments(expected, "covariate", COVARIATE_INPUTS)
    for name in ("known_future", "known_future_mask"):
        arguments[name] = np.concatenate([arguments[name], arguments[name][:, :4]], axis=1)

    with pytest.raises(AssertionError, match="at most 2 patches"):
        covariate_forecast(**arguments)


def test_a_context_that_is_not_whole_patches_raises(context_forecast, expected):
    arguments = reference_arguments(expected, "context", CONTEXT_INPUTS)
    arguments["values"] = arguments["values"][:, :10]
    arguments["observed"] = arguments["observed"][:, :10]

    with pytest.raises(AssertionError, match="multiple of the patch size, 4"):
        context_forecast(**arguments, horizon_patches=1)


def test_a_checkpoint_without_covariates_builds_the_context_forecast_alone(config):
    """The timestral package routes every call on such a checkpoint to the context-only path, so a
    covariate output would be a forecast the reference never makes."""
    inputs, outputs, _ = build_from_config({**config, "covariate_enabled": False})

    assert [variable.name for variable in inputs] == CONTEXT_INPUTS
    assert [variable.name for variable in outputs] == ["context_forecast"]


def test_quantiles_stay_ordered_and_finite_when_the_increments_overflow():
    raw = pt.matrix("raw", dtype="float32")
    quantiles = _monotone_quantiles(raw, levels=[0.1, 0.5, 0.9], width_factor=3.0)

    result = quantiles.eval({raw: np.array([[3e38, 0.0, 3e38]], dtype="float32")})

    largest = np.finfo("float32").max
    np.testing.assert_array_equal(result, [[-largest, 0.0, largest]])


def test_an_infinite_quantile_takes_the_nearest_finite_value_and_nan_passes_through():
    values = pt.matrix("values")
    quantiles = np.array(
        [
            [-np.inf, 1.0, 2.0, np.inf],
            [np.inf, np.inf, -np.inf, np.inf],
            [np.nan, 1.0, np.inf, 0.0],
        ],
        dtype=floatX,
    )

    result = _clamp_infinities(values).eval({values: quantiles})

    np.testing.assert_array_equal(
        result, [[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0], [np.nan, 1.0, 1.0, 0.0]]
    )


@pytest.mark.parametrize(
    "override, match",
    [
        ({"stabilize_with_global": True}, "stabilize_with_global"),
        ({"time_attn_gate": "softmax"}, "time_attn_gate is 'softmax'"),
    ],
    ids=["global_scaling", "unknown_gate"],
)
def test_timestral_builder_rejects_a_config_it_cannot_reproduce(config, override, match):
    """Each of these would load cleanly and forecast wrong numbers."""
    with pytest.raises(ValueError, match=match):
        build_from_config({**config, **override})
