# Regenerate the committed Timestral reference checkpoints, in an environment holding torch,
# safetensors, and Mistral's timestral package (https://github.com/mistralai/timestral):
#
#     python tests/data/generate_timestral_reference.py
#
# Each directory holds the config and weights the timestral package itself reads, plus the quantiles
# it computes from them on both of its forward paths, so the parity tests need neither library.

from pathlib import Path

import numpy as np
import torch

from safetensors.torch import save_file
from timestral.config import TimestralConfig
from timestral.model import ROLE_KNOWN_COV, ROLE_PAST_COV, ROLE_TARGET, TimestralModel

HERE = Path(__file__).parent

PATCH_SIZE = 4
HORIZON_PATCHES = 2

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


def main() -> None:
    for name, config in CONFIGS.items():
        write(name, config)


if __name__ == "__main__":
    main()
