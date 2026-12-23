"""
Flow-matching inversion for WAN: takes a clean video latent to noise by
running the sampler's update on the reversed sigma schedule, with optional
capture of the transformer block outputs.
"""

# What does this file do?
# Imagine we already have a video of a ball bouncing. We want to see what
# Wan represents inside its layers while it processes that video.
#
# Generation starts from noise and builds a video. Inversion starts from the
# video and takes small steps toward noise. The frames stay in their original
# order. The recovered noise can help us reconstruct the clip later.
#
# How to follow one video from inference.py
# 1. prepare_video_for_inversion converts the frames into a small grid of numbers.
#    We call this compressed video a latent.
# 2. invert_t2v uses that grid and the encoded prompt. invert_i2v also uses
#    a reference image. Both functions start with the full input clip.
# 3. At selected steps, capture_block_outputs reads the hidden states.
#    A hidden state here is the set of feature vectors a transformer block returns.
# 4. The step_callback in inference.py receives the features and saves a summary
#    for each video. A separate script trains a probe on those summaries.
#
# Three numbers to keep separate
# - Frame 12 is one moment in the video.
# - Step 12 is one update of the latent for the whole clip.
# - Block 12 is one layer inside the transformer, used again at each step.
#
from __future__ import annotations

import torch
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from diffusers.utils.torch_utils import randn_tensor

# find_transformer_blocks locates the layers. integrate_step controls how
# the model's prediction moves the latent from one noise level to the next.
from models.block_capture import find_transformer_blocks
from models.integrators import integrate_step


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

# The return value groups the final noise, optional history, and step information.
# During inversion, block_outputs is temporary. See the callback and deletion
# at the end of each loop to understand why the returned dictionary is empty.
@dataclass
class InversionOutput:
    """Result of running inversion on a video latent.

    Attributes:
        noise_latent:   Recovered noise at sigma_max (the final state after
                        all inversion steps). Shape: same as input latents.
        trajectory:     List of latent tensors saved after each inversion step.
                        trajectory[0] = x_clean (original encoded video)
                        trajectory[-1] = noise_latent
                        Length = num_inference_steps + 1
        block_outputs:  Nested dict: step_idx -> block_idx -> hidden state tensor
                        (B, seq_len, hidden_dim) float32 on CPU.
                        Populated when capture_hidden_states=True.
        timesteps:      The reversed timestep sequence used (ascending sigma).
    """
    noise_latent: torch.Tensor
    # When enabled, this history tracks changes to the whole video latent.
    # The ball's physical path in PhyWorld is stored separately by the dataset.
    trajectory: List[torch.Tensor] = field(default_factory=list)
    block_outputs: Dict[int, Dict[int, torch.Tensor]] = field(default_factory=dict)
    timesteps: torch.Tensor = field(default_factory=lambda: torch.tensor([]))


# ---------------------------------------------------------------------------
# Block output capture via forward hooks
# ---------------------------------------------------------------------------

# How do we read a block without changing what it does?
# PyTorch lets us attach a function called a forward hook. It runs just after
# the block produces its output. We read that output during the normal model call.
# The context manager attaches the hooks on entry and removes them on exit.
@contextmanager
def capture_block_outputs(
    transformer,
    outputs_out: Dict[int, Dict[int, torch.Tensor]],
    step: int,
    temporal_pool: bool = False,
    T: int = 21,
    S: int = 1560,
    capture_blocks: Optional[set] = None,
):
    """Context manager that hooks the transformer blocks and writes their outputs for one
    inversion step into ``outputs_out[step][block_idx]`` (float32, on CPU)."""
    # Start a new dictionary for one step. outputs_out[step] and step_outputs
    # refer to the same dictionary. At step 50, writing step_outputs[12] also
    # fills outputs_out[50][12].
    step_outputs: Dict[int, torch.Tensor] = {}
    outputs_out[step] = step_outputs

    # make_hook creates a separate function for each block. Each function remembers
    # its own block_idx, so block 12 and block 13 write to different keys.
    def make_hook(block_idx: int):
        # PyTorch supplies the block itself, its inputs, and its output.
        # We only need the output. The hook returns None, so PyTorch passes the
        # original output on to the next part of the model.
        def hook(module, input, output):
            # Some blocks return several values together. In that case the first
            # value holds the video features. If output is already a tensor, keep it all.
            # hs contains the features after this block. It is different from the
            # attention weights inside the block and from Wan's final velocity prediction.
            hs = output[0] if isinstance(output, tuple) else output
            # For Wan, hs has shape (B, T*S, D). B counts videos in the batch.
            # T counts time points in the compressed video. S counts patches per time point.
            # D is the number of values in one patch's feature vector.
            # For example, (2, 12, 1536) could mean 2 clips, 3 times, and 4 patches per time.
            if temporal_pool:
                B, _, D = hs.shape
                # First split the token axis into time and space. Then average only the S patches.
                # In the example, (2, 12, 1536) becomes (2, 3, 4, 1536), then (2, 3, 1536).
                # If one feature has values [2, 4, 6, 8] across four patches, its mean is 5.
                # We repeat this for each time point and each feature separately.
                hs = hs.view(B, T, S, D).mean(dim=2)  # (B, T, D)
            # Without pooling, we keep one vector per token here. With pooling, we keep
            # one vector per time point. The writer in inference.py averages these vectors again.
            # detach() disconnects the tensor from gradient tracking. float() uses float32.
            # cpu() puts the captured features in CPU memory so we can save them later.
            # There is one slot per block. If the same block runs twice in this context,
            # the second pass replaces the first. See the guidance example in predict().
            step_outputs[block_idx] = hs.detach().float().cpu()
        # Return the function itself. PyTorch will call it later when the block runs.
        return hook

    # Autodetect block list: WAN uses `.blocks`, CogVideoX uses `.transformer_blocks`, etc.
    # These names all lead to the ordered list of layers. We use that order
    # to number the blocks starting at zero.
    if hasattr(transformer, "blocks"):
        blocks = transformer.blocks
    elif hasattr(transformer, "transformer_blocks"):
        blocks = transformer.transformer_blocks
    else:
        blocks, _ = find_transformer_blocks(transformer)

    # For capture_blocks={3, 12}, only blocks 3 and 12 get hooks. All blocks still run.
    # With None, every block gets a hook. Keep the handles so we can remove them later.
    handles = [
        block.register_forward_hook(make_hook(i))
        for i, block in enumerate(blocks)
        if capture_blocks is None or i in capture_blocks
    ]
    try:
        # Pause here while the caller runs the transformer. Each selected block
        # fills its own entry in step_outputs as soon as it finishes.
        yield
    finally:
        # Clean up even if the model raises an error. Otherwise these hooks could
        # keep recording on later steps that we did not select.
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# VAE encode helpers
# ---------------------------------------------------------------------------

# The VAE compresses pixels into a grid. The transformer will split this grid
# into patches and build a feature vector for each patch.
def encode_video_to_latents(
    pipeline,
    video: torch.Tensor,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """VAE-encode a preprocessed video ``(B, C, T, H, W)`` and normalize the latents.
    Returns ``(B, z_dim, T', H', W')``."""
    # Use the VAE's device and number format unless the caller requests another one.
    device = device or pipeline._execution_device
    dtype = dtype or pipeline.vae.dtype

    video = video.to(device=device, dtype=dtype)

    # Each latent channel has its own mean and scale. The dimensions of size 1 let
    # PyTorch reuse those values across videos, time points, and locations.
    latents_mean = (
        torch.tensor(pipeline.vae.config.latents_mean)
        .view(1, pipeline.vae.config.z_dim, 1, 1, 1)
        .to(device, dtype)
    )
    # Despite the name, this variable holds 1 divided by the standard deviation.
    latents_std = (
        1.0
        / torch.tensor(pipeline.vae.config.latents_std)
        .view(1, pipeline.vae.config.z_dim, 1, 1, 1)
        .to(device, dtype)
    )

    # We only need the encoded values, so there is no need to track gradients.
    # Using mode() picks the most likely latent instead of drawing a random sample.
    with torch.no_grad():
        # Use mode (argmax) for deterministic encoding
        latents = pipeline.vae.encode(video).latent_dist.mode()

    # For a channel with mean 2 and standard deviation 4, a value of 10 becomes
    # (10 - 2) * (1 / 4) = 2. The decoder below reverses this calculation.
    latents = (latents - latents_mean) * latents_std


    # DEBUG: round-trip decode to verify encode/decode correctness
    # latents_unnorm = latents / latents_std + latents_mean
    # with torch.no_grad():
    #     decoded = pipeline.vae.decode(latents_unnorm, return_dict=False)[0]
    # from diffusers.utils import export_to_video
    # export_to_video(pipeline.video_processor.postprocess_video(video, output_type="pil")[0], "debug_original.mp4", fps=16)
    # export_to_video(pipeline.video_processor.postprocess_video(decoded, output_type="pil")[0], "debug_reconstructed.mp4", fps=16)
    # END DEBUG


    # Keep the latent in float32 for the repeated updates during inversion.
    return latents.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Core inversion functions
# ---------------------------------------------------------------------------

def _build_inversion_schedule(
    scheduler,
    num_inference_steps: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(inv_timesteps, inv_sigmas)`` in ascending noise order; ``inv_sigmas`` has
    N + 1 entries, from 0 (clean) to sigma_max."""
    # Ask the scheduler for the same noise levels it would use during generation.
    scheduler.set_timesteps(num_inference_steps, device=device)

    # scheduler.sigmas: [sigma_max, ..., sigma_min, 0]  (length = N+1)
    # scheduler.timesteps: [t_max, ..., t_min]  (length = N)
    fwd_sigmas = scheduler.sigmas        # shape [N+1]
    fwd_timesteps = scheduler.timesteps  # shape [N]

    # Reverse: small-sigma first -> large-sigma last
    # For example, reversing [1.0, 0.7, 0.2, 0.0] gives [0.0, 0.2, 0.7, 1.0].
    # These four boundaries give three updates. The first change in sigma is 0.2.
    inv_sigmas = fwd_sigmas.flip(0)        # [0, sigma_min, ..., sigma_max]
    inv_timesteps = fwd_timesteps.flip(0)  # [t_min, ..., t_max]

    # At index i, the model reads inv_timesteps[i]. The update uses the gap
    # between inv_sigmas[i] and inv_sigmas[i + 1]. The gaps can vary.
    return inv_timesteps, inv_sigmas


# T2V means text-to-video. Here we use a T2V model to analyze an existing video.
# To follow one step, start at the for loop below, then read predict() and step().
def invert_t2v(
    pipeline,
    video_latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    capture_hidden_states: bool = False,
    temporal_pool: bool = False,
    capture_steps: Optional[set] = None,
    capture_blocks: Optional[set] = None,
    save_trajectory: bool = True,
    attention_kwargs: Optional[dict] = None,
    step_callback: Optional[callable] = None,
    integrator: str = "euler",
) -> InversionOutput:
    """Invert WAN text-to-video latents ``(B, C, T', H', W')`` from clean to noise. Block outputs at
    ``capture_steps`` are handed to ``step_callback(step_idx, {block_idx: tensor})``."""
    device = pipeline._execution_device
    transformer = pipeline.transformer
    transformer_dtype = transformer.dtype
    # With guidance_scale=1, the model still reads the prompt. A larger scale
    # and a negative prompt embedding together turn on classifier-free guidance (CFG).
    do_cfg = guidance_scale > 1.0 and negative_prompt_embeds is not None

    # The text encoder has already turned the prompt into vectors. Match their
    # number format to the transformer before the first call.
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if do_cfg:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    inv_timesteps, inv_sigmas = _build_inversion_schedule(
        pipeline.scheduler, num_inference_steps, device
    )

    # Work on a copy so the original clean latent stays available to the caller.
    # If we save the history, entry 0 is the clean video before the first update.
    latents = video_latents.clone().to(device=device, dtype=torch.float32)
    trajectory = [latents.clone().cpu()] if save_trajectory else []
    # The keys are step numbers. Each step contains a second dictionary keyed by block number.
    block_outputs: Dict[int, Dict[int, torch.Tensor]] = {}

    # Token-space dims derived from latent shape; patch_size=(1,2,2) is model-fixed
    _, _, T_lat, H_lat, W_lat = video_latents.shape
    # A patch spans one latent time point and a 2 by 2 area of the latent grid.
    # For a grid with 21 times and 32 by 32 cells, T_tok = 21 and S_tok = 16 * 16.
    # That gives 21 * 256 = 5376 tokens per video. T_tok and S_tok become T and S
    # in capture_block_outputs, so the hook can recover the time and space axes.
    T_tok = T_lat
    S_tok = (H_lat // 2) * (W_lat // 2)

    def predict(latents: torch.Tensor, idx: int) -> torch.Tensor:
        """Guided velocity for ``latents`` at ``inv_timesteps[idx]``, as float32."""
        # idx selects one noise level. Every video in this batch uses that level.
        timestep = inv_timesteps[idx].expand(latents.shape[0])
        latent_input = latents.to(transformer_dtype)
        with torch.no_grad():
            # This call runs all the transformer blocks. If hooks are active, they
            # record intermediate outputs while the model works through those blocks.
            # The final [0] below selects the first item of the model's return tuple.
            # It gives the predicted velocity for the latent, not the output of block 0.
            with transformer.cache_context("cond"):
                # hidden_states is the input grid here. encoder_hidden_states holds the text.
                # Each hook reads the output of its own block inside this model call.
                noise_pred = transformer(
                    hidden_states=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )[0]

            # CFG makes a second pass with the same latent and the negative text.
            # Both passes use the same hooks. The stored block features therefore come
            # from this second pass when CFG is active. The guidance formula combines only
            # the final velocity predictions, so it does not combine the hidden states.
            if do_cfg:
                with transformer.cache_context("uncond"):
                    noise_uncond = transformer(
                        hidden_states=latent_input,
                        timestep=timestep,
                        encoder_hidden_states=negative_prompt_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]
                noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)
        return noise_pred.float()

    # The velocity here describes how latent values change with sigma.
    # It has the shape of the video latent. It is not the ball's speed in meters per second.
    def step(latents: torch.Tensor, velocity: torch.Tensor, idx: int) -> torch.Tensor:
        """Flow-matching update from ``inv_sigmas[idx]`` to ``inv_sigmas[idx + 1]``."""
        # For one value, suppose the latent is 2, the velocity is 3, and sigma goes
        # from 0.2 to 0.3. The new value is 2 + (0.3 - 0.2) * 3 = 2.3.
        dt = inv_sigmas[idx + 1] - inv_sigmas[idx]  # positive: adding noise
        return latents + dt * velocity

    # step_idx starts at 0. For example, step_idx=50 is printed as step 51.
    # The capture options and folder names use the zero-based index 50.
    for step_idx, t in enumerate(inv_timesteps):
        print(f"Inversion step {step_idx+1}/{len(inv_timesteps)}: t={t.item():.4f}, sigma={inv_sigmas[step_idx].item():.4f}")

        # We run every step to reach the next noise level. With capture_hidden_states=True,
        # capture_steps=None records every step. A set such as {0, 50} records only those two.
        should_capture = capture_hidden_states and (
            capture_steps is None or step_idx in capture_steps
        )
        # Creating ctx prepares the hook manager. The hooks become active when
        # integrate_step enters this context. nullcontext lets the same code run without hooks.
        ctx = (
            capture_block_outputs(
                transformer, block_outputs, step_idx,
                temporal_pool=temporal_pool, T=T_tok, S=S_tok,
                capture_blocks=capture_blocks,
            )
            if should_capture
            else nullcontext()
        )

        # integrate_step in models/integrators.py runs predict() inside ctx, then updates
        # the latent. Euler uses one prediction. Heun usually checks a second point and
        # averages two predictions. That extra check runs after the hooks are removed.
        latents = integrate_step(
            latents, step_idx, len(inv_timesteps),
            predict=predict, step=step, integrator=integrator, capture=ctx,
        )

        # At step i, the hooks saw the latent before the update. This history entry
        # holds the latent after the update, so its index is i + 1.
        if save_trajectory:
            trajectory.append(latents.clone().cpu())

        # Flush captured step to callback and free memory
        if should_capture and step_idx in block_outputs:
            # Example for step 50 and block 12, with two videos in a batch.
            # block_outputs[50][12][1] holds the features for the second video.
            # The callback gets 50 and the inner dictionary, so it reads step_data[12][1].
            if step_callback is not None:
                # In inference.py, _save_step_batched stacks blocks in order for each video.
                # It averages the token axis, or the time axis if temporal_pool is on.
                # For all 30 blocks of Wan 2.1 T2V 1.3B, step_0050/block_outputs.pt
                # then has shape (30, 1, 1536). The probe loader reads it as (30, 1536).
                # The saved file has one vector per block, even when the hook kept time points.
                step_callback(step_idx, block_outputs[step_idx])
            # This runs even without a callback. To keep the features, a caller must
            # save them or hold a reference before this entry is removed.
            del block_outputs[step_idx]

    # noise_latent is the last grid. inference.py saves it as noise_latent.pt
    # for reconstruction. The probe uses the separately saved block features.
    return InversionOutput(
        noise_latent=latents.clone(),
        trajectory=trajectory,
        block_outputs=block_outputs,
        timesteps=inv_timesteps,
    )


# This helper goes in the generation direction. It lets us compare the math
# with invert_t2v. The usual reconstruction in inference.py calls the pipeline directly.
def manual_generate_t2v(
    pipeline,
    noise_latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    integrator: str = "euler",
    attention_kwargs: Optional[dict] = None,
) -> torch.Tensor:
    """Denoise with the same Euler or Heun update as ``invert_t2v``, in the opposite direction.
    Returns the clean latent without decoding it."""
    device = pipeline._execution_device
    transformer = pipeline.transformer
    transformer_dtype = transformer.dtype
    # Use the same guidance rule as in inversion so we can compare the two directions.
    do_cfg = guidance_scale > 1.0 and negative_prompt_embeds is not None

    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if do_cfg:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    # Keep the scheduler's original order here. We start at high noise and move toward zero.
    pipeline.scheduler.set_timesteps(num_inference_steps, device=device)
    sigmas = pipeline.scheduler.sigmas          # [sigma_max, ..., sigma_min, 0], length N+1
    timesteps = pipeline.scheduler.timesteps    # [t_max, ..., t_min],            length N

    latents = noise_latents.clone().to(device=device, dtype=torch.float32)

    for step_idx, t in enumerate(timesteps):
        # For example, moving from sigma 0.7 to 0.2 gives dt = -0.5.
        # The sign of dt changes the direction of the update.
        sigma_curr = sigmas[step_idx]
        sigma_next = sigmas[step_idx + 1]
        dt = sigma_next - sigma_curr            # negative for forward denoise

        timestep = t.expand(latents.shape[0])
        latent_input = latents.to(transformer_dtype)

        # Predict the velocity at the current point using the prompt.
        # This helper runs the model without installing the feature capture hooks.
        with torch.no_grad():
            with transformer.cache_context("cond"):
                noise_pred = transformer(
                    hidden_states=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )[0]
            # If guidance is on, compare the prediction with one using the negative prompt.
            if do_cfg:
                with transformer.cache_context("uncond"):
                    noise_uncond = transformer(
                        hidden_states=latent_input,
                        timestep=timestep,
                        encoder_hidden_states=negative_prompt_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]
                noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

        if integrator == "heun" and step_idx + 1 < len(timesteps):
            # Heun first takes a trial step. Keep the original latent until we have
            # checked the velocity at this proposed next point.
            latents_pred = latents + dt * noise_pred.float()
            t_next = timesteps[step_idx + 1].expand(latents.shape[0])
            latent_pred_input = latents_pred.to(transformer_dtype)
            with torch.no_grad():
                with transformer.cache_context("cond"):
                    # The second call uses both the proposed latent and the next timestep.
                    noise_pred_2 = transformer(
                        hidden_states=latent_pred_input,
                        timestep=t_next,
                        encoder_hidden_states=prompt_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]
                if do_cfg:
                    with transformer.cache_context("uncond"):
                        noise_uncond_2 = transformer(
                            hidden_states=latent_pred_input,
                            timestep=t_next,
                            encoder_hidden_states=negative_prompt_embeds,
                            attention_kwargs=attention_kwargs,
                            return_dict=False,
                        )[0]
                    noise_pred_2 = noise_uncond_2 + guidance_scale * (noise_pred_2 - noise_uncond_2)
            # For example, velocities 2 and 4 give an average of 3. Apply that average
            # to the original latent so we take just one step in total.
            noise_pred_avg = 0.5 * (noise_pred.float() + noise_pred_2.float())
            latents = latents + dt * noise_pred_avg
        else:
            # Euler uses the first prediction alone. Heun also takes this path on the
            # last step because there is no next model timestep to check.
            latents = latents + dt * noise_pred.float()

    # This is still a compressed video. Use decode_latents_to_video to see its frames.
    return latents


def decode_latents_to_video(pipeline, latents: torch.Tensor):
    """Un-normalize and VAE-decode a latent to a list of PIL frames, matching
    the pipeline's own post-processing path."""
    # Switch to the decoder's number format and undo the scaling from encode_video_to_latents.
    latents = latents.to(pipeline.vae.dtype)
    latents_mean = (
        torch.tensor(pipeline.vae.config.latents_mean)
        .view(1, pipeline.vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipeline.vae.config.latents_std).view(
        1, pipeline.vae.config.z_dim, 1, 1, 1
    ).to(latents.device, latents.dtype)
    # Using the earlier example, the normalized value 2 becomes 2 / (1 / 4) + 2 = 10.
    latents = latents / latents_std + latents_mean
    with torch.no_grad():
        video = pipeline.vae.decode(latents, return_dict=False)[0]
    # The last [0] selects the first video in the batch, including all its frames.
    return pipeline.video_processor.postprocess_video(video, output_type="pil")[0]


# I2V means image-to-video. Here the first image guides inversion of a full clip.
# The full clip already contains later frames, so this is different from predicting
# what happens next using just the first image.
def invert_i2v(
    pipeline,
    video_latents: torch.Tensor,
    condition: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    image_embeds: Optional[torch.Tensor] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    capture_hidden_states: bool = False,
    temporal_pool: bool = False,
    capture_steps: Optional[set] = None,
    capture_blocks: Optional[set] = None,
    save_trajectory: bool = True,
    attention_kwargs: Optional[dict] = None,
    step_callback: Optional[callable] = None,
) -> InversionOutput:
    """Invert WAN image-to-video latents from clean to noise, given the image-to-video condition
    tensor. Same capture options as ``invert_t2v``."""
    device = pipeline._execution_device
    transformer = pipeline.transformer
    transformer_dtype = transformer.dtype
    do_cfg = guidance_scale > 1.0 and negative_prompt_embeds is not None

    # The prompt describes the scene. The optional negative prompt gives the second
    # text input for guidance, just as it does in invert_t2v.
    prompt_embeds = prompt_embeds.to(transformer_dtype)
    if do_cfg:
        negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

    inv_timesteps, inv_sigmas = _build_inversion_schedule(
        pipeline.scheduler, num_inference_steps, device
    )

    # Only latents change as the noise level rises. The image condition stays fixed.
    latents = video_latents.clone().to(device=device, dtype=torch.float32)
    condition = condition.to(device=device, dtype=transformer_dtype)

    trajectory = [latents.clone().cpu()] if save_trajectory else []
    block_outputs: Dict[int, Dict[int, torch.Tensor]] = {}

    # Token-space dims derived from latent shape; patch_size=(1,2,2) is model-fixed
    _, _, T_lat, H_lat, W_lat = video_latents.shape
    T_tok = T_lat
    S_tok = (H_lat // 2) * (W_lat // 2)

    # The two neighboring sigma values tell us how far to move on this step.
    for step_idx, t in enumerate(inv_timesteps):
        sigma_curr = inv_sigmas[step_idx]
        sigma_next = inv_sigmas[step_idx + 1]
        dt = sigma_next - sigma_curr  # positive

        timestep = t.expand(latents.shape[0])

        # I2V concatenates condition along channel dim; cast to transformer_dtype for the forward pass
        # dim=1 joins channels. For example, 16 latent channels plus 20 condition
        # channels give 36 input channels. The number of time points stays the same.
        latent_model_input = torch.cat([latents.to(transformer_dtype), condition], dim=1)

        # Use the same step and block filters as T2V. The hooks read the outputs
        # inside the transformer, after it has received the image condition.
        should_capture = capture_hidden_states and (
            capture_steps is None or step_idx in capture_steps
        )
        ctx = (
            capture_block_outputs(
                transformer, block_outputs, step_idx,
                temporal_pool=temporal_pool, T=T_tok, S=S_tok,
                capture_blocks=capture_blocks,
            )
            if should_capture
            else nullcontext()
        )

        with torch.no_grad():
            # The hooks stay active for both passes inside this context. The second
            # pass, if enabled, writes to the same block entries as the first one.
            with ctx:
                with transformer.cache_context("cond"):
                    # The model receives the image through the extra channels in latent_model_input
                    # and, when available, the separate image feature vectors in image_embeds.
                    noise_pred = transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        encoder_hidden_states_image=image_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                    )[0]

                # The second pass changes the text but keeps the same reference image.
                if do_cfg:
                    with transformer.cache_context("uncond"):
                        noise_uncond = transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep,
                            encoder_hidden_states=negative_prompt_embeds,
                            encoder_hidden_states_image=image_embeds,
                            attention_kwargs=attention_kwargs,
                            return_dict=False,
                        )[0]
                    noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

        # This I2V loop uses one Euler update. Only the video latent gets updated.
        # The extra image channels are added again at the start of the next step.
        latents = latents + dt * noise_pred.float()

        if save_trajectory:
            trajectory.append(latents.clone().cpu())

        # Flush captured step to callback and free memory
        if should_capture and step_idx in block_outputs:
            # The callback receives the current step and its block features before deletion.
            # As in T2V, use the callback to keep the features you need.
            if step_callback is not None:
                step_callback(step_idx, block_outputs[step_idx])
            del block_outputs[step_idx]

    return InversionOutput(
        noise_latent=latents.clone(),
        trajectory=trajectory,
        block_outputs=block_outputs,
        timesteps=inv_timesteps,
    )


# ---------------------------------------------------------------------------
# High-level convenience wrappers
# ---------------------------------------------------------------------------

# Start here for a video from the data loader. inference.py calls this helper
# once per clip and combines the results for T2V inversion.
def prepare_video_for_inversion(
    pipeline,
    video_frames,
    height: int,
    width: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Preprocess and VAE-encode a video (PIL list, array or ``(C, T, H, W)`` tensor).
    Returns ``(1, z_dim, T', H', W')`` latents."""
    device = device or pipeline._execution_device

    # For example, move 81 frames ahead of the 3 color channels.
    # The shape changes from (3, 81, 256, 256) to (81, 3, 256, 256).
    if isinstance(video_frames, torch.Tensor) and video_frames.ndim == 4:
        video_frames = video_frames.permute(1, 0, 2, 3)  # (C, T, H, W) -> (T, C, H, W)

    # The processor prepares the pixels for the VAE. The encoder then compresses them.
    # For Wan 2.1 with 16 latent channels and compression factors of 4 and 8,
    # the example above becomes (1, 16, 21, 32, 32). The first 1 means one video.
    video = pipeline.video_processor.preprocess_video(video_frames, height=height, width=width)
    return encode_video_to_latents(pipeline, video, device=device)


# Build the fixed image inputs for invert_i2v. This helper handles the reference
# image separately from the full video that prepare_video_for_inversion encodes.
def prepare_i2v_condition(
    pipeline,
    first_frame,
    height: int,
    width: int,
    num_frames: int,
    device: Optional[torch.device] = None,
    last_frame=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build the image-to-video condition (mask and first-frame latent) from a PIL image.
    Returns ``(condition, image_embeds)``."""
    device = device or pipeline._execution_device
    dtype = torch.float32

    # Pre-process image(s)
    # Use the requested video dimensions so the image and video grids line up.
    image = pipeline.video_processor.preprocess(first_frame, height=height, width=width)
    image = image.to(device=device, dtype=dtype)

    # Some calls also provide a final image. Otherwise only the start is specified.
    if last_frame is not None:
        last_image = pipeline.video_processor.preprocess(last_frame, height=height, width=width)
        last_image = last_image.to(device=device, dtype=dtype)
    else:
        last_image = None

    # Use prepare_latents but with a dummy noise tensor (we only need the condition)
    # prepare_latents normally provides starting noise as well as an image condition.
    # A grid of zeros stands in for that noise here. It never replaces video_latents.
    dummy_latents = torch.zeros(
        1,
        pipeline.vae.config.z_dim,
        (num_frames - 1) // pipeline.vae_scale_factor_temporal + 1,
        height // pipeline.vae_scale_factor_spatial,
        width // pipeline.vae_scale_factor_spatial,
        dtype=dtype,
        device=device,
    )

    # Let the image-to-video pipeline build the condition for one clip.
    # For Wan 2.1 I2V, it combines a mask of known frames with encoded image data.
    result = pipeline.prepare_latents(
        image=image,
        batch_size=1,
        num_channels_latents=pipeline.vae.config.z_dim,
        height=height,
        width=width,
        num_frames=num_frames,
        dtype=dtype,
        device=device,
        generator=None,
        latents=dummy_latents,
        last_image=last_image,
    )

    # The pipeline can return two or three values. In both cases the second value
    # is the condition. The underscores mark values we do not need here.
    if pipeline.config.expand_timesteps:
        _, condition, _ = result
    else:
        _, condition = result

    # CLIP image embeds (wan2.1 i2v only)
    image_embeds = None
    # Only models with an image encoder and a configured image feature size
    # use this extra set of vectors. Otherwise image_embeds stays None.
    if (
        pipeline.transformer is not None
        and pipeline.transformer.config.image_dim is not None
        and pipeline.image_encoder is not None
    ):
        with torch.no_grad():
            if last_frame is None:
                image_embeds = pipeline.encode_image(first_frame, device)
            else:
                image_embeds = pipeline.encode_image([first_frame, last_frame], device)
        image_embeds = image_embeds.to(pipeline.transformer.dtype)

    # invert_i2v joins condition to the latent along the channel axis.
    # It passes image_embeds separately as encoder_hidden_states_image.
    return condition, image_embeds
