import json

import numpy as np
import pytensor
import pytest

from pytensor_ml.models.architectures.timestral_forecast import (
    encode_categorical_covariates,
    timestral_forecast,
)
from tests.conftest import REFERENCE_DATA

DIRECTORY = REFERENCE_DATA / "tiny_timestral"
# Its quantile levels are not symmetric about 0.5 and its other options differ from the released
# checkpoints, the missing asinh included, which changes the frame each block is moved into.
OPTIONS_DIRECTORY = REFERENCE_DATA / "tiny_timestral_options"
SINGLE_PASS = {"symmetric_averaging": False, "clip_nonnegative": False}
floatX = pytensor.config.floatX


def expected_forecasts(directory):
    return np.load(directory / "expected_forecasts.npz")


def covariate_arguments(directory, expected):
    """The reference forecaster target-encodes the categorical covariate and appends it to the
    numeric known covariates, which is the caller's step here."""
    max_context = json.loads((directory / "config.json").read_text())["context_length"]
    encoded = encode_categorical_covariates(
        expected["covariate_context"][:, 0],
        expected["covariate_categorical_known_covariates"],
        max_context=max_context,
    )
    known = np.concatenate([expected["covariate_known_covariates"], encoded], axis=1)
    return (
        expected["covariate_context"].astype(floatX),
        expected["covariate_past_covariates"].astype(floatX),
        known.astype(floatX),
    )


@pytest.mark.parametrize(
    "directory, options, label",
    [
        (DIRECTORY, {}, "default"),
        (DIRECTORY, SINGLE_PASS, "single_pass"),
        (OPTIONS_DIRECTORY, SINGLE_PASS, "single_pass"),
    ],
    ids=["default", "single_pass", "options_checkpoint"],
)
def test_the_pipeline_forecasts_what_the_timestral_forecaster_forecasts(directory, options, label):
    """Two series of two variates, 70 steps against a trained context of 64, with a late start and
    a gap, forecast over three decoding blocks. The cap on the context, the left padding, the
    fed-back medians, the advancing frame, the mirrored pass and the clip at zero all reach the
    output. The expected values come from Mistral's forecaster -- see the script beside the
    checkpoints to regenerate."""
    expected = expected_forecasts(directory)
    inputs, quantiles = timestral_forecast(
        directory, prediction_length=int(expected["prediction_length"]), **options
    )

    result = pytensor.function(inputs, quantiles)(expected["plain_context"].astype(floatX))

    np.testing.assert_allclose(result, expected[f"plain_{label}_quantiles"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "directory, options, label",
    [
        (DIRECTORY, {}, "default"),
        (DIRECTORY, SINGLE_PASS, "single_pass"),
        (OPTIONS_DIRECTORY, SINGLE_PASS, "single_pass"),
    ],
    ids=["default", "single_pass", "options_checkpoint"],
)
def test_the_pipeline_forecasts_what_the_timestral_forecaster_forecasts_with_covariates(
    directory, options, label
):
    """Two univariate series with two past covariates, a numeric known covariate and a categorical
    known covariate, each with missing values, so every block feeds back a median to the target, the
    real future to the known rows and a blank to the past rows."""
    expected = expected_forecasts(directory)
    inputs, quantiles = timestral_forecast(
        directory,
        prediction_length=int(expected["prediction_length"]),
        past_covariates=True,
        known_covariates=True,
        **options,
    )

    result = pytensor.function(inputs, quantiles)(*covariate_arguments(directory, expected))

    np.testing.assert_allclose(
        result, expected[f"covariate_{label}_quantiles"], rtol=1e-4, atol=1e-5
    )


def test_fixed_input_shapes_leave_the_forecast_unchanged():
    """With every input axis fixed, the forecast keeps its values and its own shape is fixed too,
    which a backend that needs concrete shapes depends on."""
    expected = expected_forecasts(DIRECTORY)
    context, past, known = covariate_arguments(DIRECTORY, expected)

    inputs, quantiles = timestral_forecast(
        DIRECTORY,
        prediction_length=int(expected["prediction_length"]),
        past_covariates=past.shape[1],
        known_covariates=known.shape[1],
        context_shape=context.shape,
    )

    assert [variable.type.shape for variable in inputs] == [context.shape, past.shape, known.shape]
    assert quantiles.type.shape == expected["covariate_default_quantiles"].shape
    np.testing.assert_allclose(
        pytensor.function(inputs, quantiles)(context, past, known),
        expected["covariate_default_quantiles"],
        rtol=1e-4,
        atol=1e-5,
    )


def test_the_pipeline_follows_the_forecaster_options():
    """A context cap that is not a whole number of patches, blocks of one patch, which skip the
    move into the trained frame, and a cap on the forecasts tight enough to clip some of them. The
    reference forecaster was built with the same three settings, and each one changes its output."""
    expected = expected_forecasts(OPTIONS_DIRECTORY)
    inputs, quantiles = timestral_forecast(
        OPTIONS_DIRECTORY,
        prediction_length=9,
        max_context=22,
        block_patches=1,
        quantile_cap=0.05,
        **SINGLE_PASS,
    )

    result = pytensor.function(inputs, quantiles)(expected["plain_context"].astype(floatX))

    np.testing.assert_allclose(
        result, expected["plain_forecaster_options_quantiles"], rtol=1e-4, atol=1e-5
    )


def test_an_infinite_value_is_read_as_a_missing_one():
    context = np.random.default_rng(0).normal(size=(1, 1, 24)).cumsum(-1).astype(floatX)
    infinite, missing = context.copy(), context.copy()
    infinite[0, 0, [5, 17]] = [np.inf, -np.inf]
    missing[0, 0, [5, 17]] = np.nan

    inputs, quantiles = timestral_forecast(DIRECTORY, prediction_length=4, **SINGLE_PASS)
    forecast = pytensor.function(inputs, quantiles)

    np.testing.assert_array_equal(forecast(infinite), forecast(missing))
    assert not np.array_equal(forecast(missing), forecast(context))


def test_categories_are_encoded_as_smoothed_means_of_the_target():
    context = np.array([[np.nan, 1.0, 2.0, np.nan, 6.0]])
    codes = np.array([[[np.nan, 0.0, 1.0, 0.0, np.nan, 1.0, 7.0, np.nan]]])

    encoded = encode_categorical_covariates(context, codes, max_context=5)

    # The gap at step 3 is filled with 2, so the target is [nan, 1, 2, 2, 6] with mean 2.75.
    # Category 0 sees 1 and 2, category 1 sees 2, and the missing category sees 6.
    mean = 2.75
    category_0, category_1, missing = (mean + 3) / 3, (mean + 2) / 2, (mean + 6) / 2
    np.testing.assert_allclose(
        encoded[0, 0],
        [np.nan, category_0, category_1, category_0, missing, category_1, mean, missing],
    )


def test_steps_older_than_the_context_cap_stay_out_of_the_category_means():
    context = np.array([[10.0, 1.0, 2.0, 6.0]])
    codes = np.array([[[0.0, 0.0, 1.0, 0.0, 1.0]]])

    encoded = encode_categorical_covariates(context, codes, max_context=3)

    # The model reads [1, 2, 6], with mean 3. Category 0 sees 1 and 6, and category 1 sees 2.
    category_0, category_1 = (3 + 7) / 3, (3 + 2) / 2
    np.testing.assert_allclose(
        encoded[0, 0], [category_0, category_0, category_1, category_0, category_1]
    )


def test_an_infinite_category_code_raises():
    with pytest.raises(ValueError, match="infinite"):
        encode_categorical_covariates(
            np.ones((1, 3)), np.array([[[0.0, np.inf, 1.0]]]), max_context=3
        )


def test_symmetric_averaging_rejects_asymmetric_quantile_levels():
    with pytest.raises(ValueError, match="is not symmetric"):
        timestral_forecast(OPTIONS_DIRECTORY, prediction_length=8)


def test_symmetric_averaging_rejects_levels_that_are_nearly_symmetric(tmp_path):
    """The mirrored quantiles are averaged level by level, so levels that pair up only roughly
    would average two different quantiles."""
    config = json.loads((DIRECTORY / "config.json").read_text())
    levels = [0.1, 0.25, 0.5, 0.75, 0.900005]
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantile_knots": levels}))

    with pytest.raises(ValueError, match="is not symmetric"):
        timestral_forecast(tmp_path, prediction_length=8)


@pytest.mark.parametrize(
    "options",
    [
        {"prediction_length": 0},
        {"prediction_length": 8, "block_patches": 0},
        {"prediction_length": 8, "max_context": 0},
        {"prediction_length": 8, "max_context": -5},
    ],
    ids=["prediction_length", "block_patches", "zero_max_context", "negative_max_context"],
)
def test_a_length_below_one_is_rejected(options):
    """Each of these once built a graph or failed far from the cause: a zero block size fell back
    to the checkpoint's, and a zero context cap read the whole context."""
    with pytest.raises(ValueError, match="must be at least 1"):
        timestral_forecast(DIRECTORY, **options)


@pytest.mark.parametrize(
    "block_schedule",
    [["time", "time"], ["time", "variate"], ["variate", "time", "time"], ["variate_time"]],
    ids=["no_variate", "no_later_time", "variate_only_before", "one_mixed_layer"],
)
def test_known_covariates_are_rejected_when_no_layer_can_route_their_future(
    tmp_path, block_schedule
):
    """Some time attention must be followed by another time attention and a variate attention, or a
    known covariate's future never reaches a target and the forecast silently ignores it."""
    config = json.loads((DIRECTORY / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "block_schedule": block_schedule}))

    with pytest.raises(ValueError, match="cannot carry a known covariate's future"):
        timestral_forecast(tmp_path, prediction_length=8, known_covariates=True)


def test_covariates_are_rejected_by_a_checkpoint_trained_without_them(tmp_path):
    config = json.loads((DIRECTORY / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "covariate_enabled": False}))

    with pytest.raises(ValueError, match="not trained with covariates"):
        timestral_forecast(tmp_path, prediction_length=8, past_covariates=True)
