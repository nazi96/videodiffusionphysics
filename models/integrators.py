"""
Euler and Heun integrators shared by the WAN, CogVideoX and LTX inversion loops.
"""

# What does this file do?
# During inversion, a video starts as a clean latent (a compressed video).
# The inversion loop calls integrate_step once for each move toward higher noise.
# One call updates the whole clip. A step here is not a frame of the video.
#
# The caller supplies two functions. In wan_inversion.py, invert_t2v defines them.
# - predict asks Wan how fast the latent changes as the noise level changes.
# - step uses that prediction to move the latent to the next noise level.
# This file decides whether to use the first prediction (Euler) or check it
# at a trial point and average the two predictions (Heun).
#
# Example for both methods, using just one number from the latent
# Start at x = 2.0. The noise level sigma goes from 0.2 to 0.3, so dt = 0.1.
# Here dt is a change in noise level, not time in seconds.
# For easy math, pretend predict(x, i) returns x. Real Wan uses the full clip,
# the timestep, and the prompt. Its prediction is not the ball's physical speed.
# For this example, step(x, v, i) returns x + dt * v.
#
from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, ContextManager, Optional

import torch


# The caller selects one of these names. Euler is the default.
INTEGRATORS = ("euler", "heun")


def integrate_step(
    latents: torch.Tensor,
    step_idx: int,
    num_steps: int,
    predict: Callable[[torch.Tensor, int], torch.Tensor],
    step: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    integrator: str = "euler",
    capture: Optional[ContextManager] = None,
    average: Optional[Callable[..., torch.Tensor]] = None,
) -> torch.Tensor:
    """One inversion step built from ``predict(latents, idx)`` and ``step(latents, prediction, idx)``. Heun predicts
    again at the Euler result with the next timestep and averages; ``capture`` wraps the first prediction only."""
    # step_idx counts from 0. For 100 updates, the valid indices are 0 through 99.
    if integrator not in INTEGRATORS:
        raise ValueError(
            f"Unknown integrator {integrator!r}; expected one of {INTEGRATORS}."
        )

    # Both methods first predict at the current point. In our example, v1 = 2.0.
    # When capture is provided, Wan's hooks record hidden states during this call.
    # With no capture, nullcontext lets the same prediction run without hooks.
    with capture if capture is not None else nullcontext():
        prediction = predict(latents, step_idx)

    # Euler goes straight to the final return with v1.
    # Heun needs a next timestep for its second prediction. On the last step
    # there is no next timestep to query, so this code also uses Euler there.
    if integrator == "heun" and step_idx + 1 < num_steps:
        # Heun first tries the Euler result. x_trial = 2.0 + 0.1 * 2.0 = 2.2.
        # Keep the original x = 2.0 for the final update.
        latents_pred = step(latents, prediction, step_idx)
        # Now predict at the trial point and the next timestep. Here v2 = 2.2.
        # The capture block has ended, so this call does not overwrite the saved features.
        prediction_next = predict(latents_pred, step_idx + 1)
        if average is None:
            # Wan and LTX use the mean velocity. (2.0 + 2.2) / 2 = 2.1.
            prediction = 0.5 * (prediction + prediction_next)
        else:
            # CogVideoX supplies its own average function. It converts both predictions
            # to noise estimates before averaging them, then converts the result back.
            prediction = average(
                prediction, prediction_next, latents, latents_pred, step_idx
            )

    # Both methods update the ORIGINAL latent over the same interval.
    # Euler uses v1 alone.       2.0 + 0.1 * 2.0 = 2.20
    # Heun uses the mean.        2.0 + 0.1 * 2.1 = 2.21
    # The trial point helps estimate the change. It is not a second full step.
    return step(latents, prediction, step_idx)
