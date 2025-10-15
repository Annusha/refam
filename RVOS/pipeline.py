import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import einops
import torch
import time
import numpy as np
from collections import defaultdict

# from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
# from diffusers.schedulers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler
# from diffusers.utils import logging, replace_example_docstring
# from diffusers.utils.torch_utils import randn_tensor
# from diffusers.video_processor import VideoProcessor
from diffusers.pipelines.mochi.pipeline_output import MochiPipelineOutput
from diffusers.pipelines.mochi.pipeline_mochi import MochiPipeline
import diffusers.utils.torch_utils as util

from diffusers.pipelines.mochi.pipeline_mochi import retrieve_timesteps, linear_quadratic_schedule
from diffusers import CogVideoXPipeline

class ModifiedMochiPipeline(MochiPipeline):
    r"""
    Pipeline for text-to-video generation using CogVideoX.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods the
    library implements for all the pipelines (such as downloading or saving, running on a particular device, etc.)

    Args:
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode videos to and from latent representations.
        text_encoder ([`T5EncoderModel`]):
            Frozen text-encoder. CogVideoX uses
            [T5](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5EncoderModel); specifically the
            [t5-v1_1-xxl](https://huggingface.co/PixArt-alpha/PixArt-alpha/tree/main/t5-v1_1-xxl) variant.
        tokenizer (`T5Tokenizer`):
            Tokenizer of class
            [T5Tokenizer](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Tokenizer).
        transformer ([`CogVideoXTransformer3DModel`]):
            A text conditioned `CogVideoXTransformer3DModel` to denoise the encoded video latents.
        scheduler ([`SchedulerMixin`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded video latents.
    """

    def encode_concepts(
        self,
        concepts: list[str],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        seq_length: int = 226,
        do_classifier_free_guidance: bool = True,
        only_first_token: bool = True,
        random_stop_words: bool = False,
    ):
        r"""
        Encodes the prompt into text encoder hidden states.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            do_classifier_free_guidance (`bool`, *optional*, defaults to `True`):
                Whether to use classifier free guidance or not.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                Number of videos that should be generated per prompt. torch device to place the resulting embeddings on
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            device: (`torch.device`, *optional*):
                torch device
            dtype: (`torch.dtype`, *optional*):
                torch dtype
        """
        device = device or self._execution_device

        concept_embeds, concept_attention_mask = self._get_t5_prompt_embeds(
            prompt=concepts,
            num_videos_per_prompt=1,
            max_sequence_length=seq_length,
            device=device,
            dtype=dtype,
        )
        # Pull out the first token of each one
        if only_first_token:
            concept_embeds = concept_embeds[:, 0, :]
            # Duplicate the concept embeddings to match the batch size
            if do_classifier_free_guidance:
                concept_embeds = torch.stack([concept_embeds] * 2)
                zeros = torch.zeros(2, seq_length - len(concepts), concept_embeds.size(-1), device=device, dtype=dtype)
            else:
                concept_embeds = concept_embeds.unsqueeze(0)
                zeros = torch.zeros(1, seq_length - len(concepts), concept_embeds.size(-1), device=device, dtype=dtype)
            # Pad to the sequence length
            trues = torch.ones_like(concept_embeds, dtype=torch.bool)

            concept_embeds = torch.cat([concept_embeds, zeros], dim=1)
            # concept_embeds[:, trues.shape[1]] =  last_embed

            falses = torch.zeros_like(zeros, device=device, dtype=torch.bool)
            concept_attention_mask = torch.cat([trues, falses], dim=1)
            concept_attention_mask = concept_attention_mask[:].sum(-1).to(torch.bool)

        elif len(concepts) > 1:
            tmp = concept_embeds[0:1, :].clone()
            tmp_mask = concept_attention_mask[0:1, ].clone()

            cur_idx = concept_attention_mask[0].sum()
            ref_exp_idx = concept_attention_mask[0].sum()
            extra_sw_count = 0

            for i in range(1, len(concept_attention_mask)):
                shift = concept_attention_mask[i].sum()
                extra_sw_count += shift

                tmp[0, cur_idx: cur_idx + shift] = concept_embeds[i, :shift]
                tmp_mask[0, cur_idx: cur_idx + shift] = concept_attention_mask[i, :shift]

                cur_idx += shift

            concept_embeds = tmp.detach().clone()
            concept_attention_mask = tmp_mask.detach().clone()

            if random_stop_words: # exp130
                threshold = ref_exp_idx + extra_sw_count
                mean = concept_embeds[0][:threshold].mean(dim=0)  # shape [4096]
                std = concept_embeds[0][:threshold].std(dim=0, unbiased=False)  # shape [4096]

                for idx_x in range(ref_exp_idx, threshold):
                    # Step 2: Generate Gaussian samples with per-dimension mean/var
                    rand_vec = torch.randn_like(mean) * std + mean  # shape [4096]

                    concept_embeds[0][idx_x] = rand_vec.detach().clone()
                    del rand_vec

                del mean
                del std

            if do_classifier_free_guidance:
                concept_embeds = torch.stack([concept_embeds[0]] * 2)
                concept_attention_mask = torch.stack([concept_attention_mask[0]] * 2)

            del tmp_mask
            del tmp
            torch.cuda.empty_cache()

        return concept_embeds, concept_attention_mask

    @torch.no_grad()
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        concepts: Optional[List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 6,
        use_dynamic_cfg: bool = False,
        num_videos_per_prompt: int = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
            # Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        callback_on_step_end: Optional[

            Union[Callable[[int, int, Dict], None]]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 226,
        concept_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Union[MochiPipelineOutput, Tuple]:
        """
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            height (`int`, *optional*, defaults to self.transformer.config.sample_height * self.vae_scale_factor_spatial):
                The height in pixels of the generated image. This is set to 480 by default for the best results.
            width (`int`, *optional*, defaults to self.transformer.config.sample_height * self.vae_scale_factor_spatial):
                The width in pixels of the generated image. This is set to 720 by default for the best results.
            num_frames (`int`, defaults to `48`):
                Number of frames to generate. Must be divisible by self.vae_scale_factor_temporal. Generated video will
                contain 1 extra frame because CogVideoX is conditioned with (num_seconds * fps + 1) frames where
                num_seconds is 6 and fps is 8. However, since videos can be saved at any fps, the only condition that
                needs to be satisfied is that of divisibility mentioned above.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            timesteps (`List[int]`, *optional*):
                Custom timesteps to use for the denoising process with schedulers which support a `timesteps` argument
                in their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is
                passed will be used. Must be in descending order.
            guidance_scale (`float`, *optional*, defaults to 7.0):
                Guidance scale as defined in [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
                `guidance_scale` is defined as `w` of equation 2. of [Imagen
                Paper](https://arxiv.org/pdf/2205.11487.pdf). Guidance scale is enabled by setting `guidance_scale >
                1`. Higher guidance scale encourages to generate images that are closely linked to the text `prompt`,
                usually at the expense of lower image quality.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                The number of videos to generate per prompt.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                One or a list of [torch generator(s)](https://pytorch.org/docs/stable/generated/torch.Generator.html)
                to make generation deterministic.
            latents (`torch.FloatTensor`, *optional*):
                Pre-generated noisy latents, sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor will ge generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generate image. Choose between
                [PIL](https://pillow.readthedocs.io/en/stable/): `PIL.Image.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion_xl.StableDiffusionXLPipelineOutput`] instead
                of a plain tuple.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, *optional*):
                A function that calls at the end of each denoising steps during the inference. The function is called
                with the following arguments: `callback_on_step_end(self: DiffusionPipeline, step: int, timestep: int,
                callback_kwargs: Dict)`. `callback_kwargs` will include a list of all tensors as specified by
                `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int`, defaults to `226`):
                Maximum sequence length in encoded prompt. Must be consistent with
                `self.transformer.config.max_text_seq_length` otherwise may lead to poor results.

        Examples:

        Returns:
            [`~pipelines.cogvideo.pipeline_cogvideox.CogVideoXPipelineOutput`] or `tuple`:
            [`~pipelines.cogvideo.pipeline_cogvideox.CogVideoXPipelineOutput`] if `return_dict` is True, otherwise a
            `tuple`. When returning a tuple, the first element is a list with the generated images.
        """

        # if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
        #     callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # height = height or self.transformer.config.sample_height * self.vae_scale_factor_spatial
        # width = width or self.transformer.config.sample_width * self.vae_scale_factor_spatial
        height = height or self.default_height
        width = width or self.default_width
        # num_frames = num_frames or self.transformer.config.sample_frames

        num_videos_per_prompt = 1

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False
        self._current_timestep = None

        # 2. Default call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        # 3. Encode input prompt
        prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

        ############# Encode the concepts #############
        concept_embeds, concept_attention_mask = self.encode_concepts(
            concepts, 
            device=device, 
            dtype=prompt_embeds.dtype,
            do_classifier_free_guidance=do_classifier_free_guidance
        )
        # if do_classifier_free_guidance:
        #     concept_embeds = torch.cat([concept_embeds, concept_embeds], dim=0)
        #     concept_attention_mask = torch.cat([concept_attention_mask, concept_attention_mask], dim=0)
        ###############################################

        # 4. Prepare timesteps
        # timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
        # self._num_timesteps = len(timesteps)

        threshold_noise = 0.025
        sigmas = linear_quadratic_schedule(num_inference_steps, threshold_noise)
        sigmas = np.array(sigmas)

        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            timesteps,
            sigmas,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # 5. Prepare latents
        latent_frames = (num_frames - 1) // self.vae_temporal_scale_factor + 1
        #
        # # For CogVideoX 1.5, the latent frames should be padded to make it divisible by patch_size_t
        # patch_size_t = self.transformer.config.patch_size_t
        # additional_frames = 0
        # if patch_size_t is not None and latent_frames % patch_size_t != 0:
        #     additional_frames = patch_size_t - latent_frames % patch_size_t
        #     num_frames += additional_frames * self.vae_scale_factor_temporal

        # latent_channels = self.transformer.config.in_channels
        # latents = self.prepare_latents(
        #     batch_size * num_videos_per_prompt,
        #     latent_channels,
        #     num_frames,
        #     height,
        #     width,
        #     prompt_embeds.dtype,
        #     device,
        #     generator,
        #     latents,
        # )

        num_channels_latents = self.transformer.config.in_channels
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            width,
            num_frames,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        # do not need to have it for MOCHI
        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        # extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # # 7. Create rotary embeds if required
        # image_rotary_emb = (
        #     self._prepare_rotary_positional_embeddings(height, width, latents.size(1), device)
        #     if self.transformer.config.use_rotary_positional_embeddings
        #     else None
        # )
        #
        # # 8. Denoising loop
        # num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

        concept_attention_dict = {
            "concept_attention_maps": []
        }

        concept_attention_dict = defaultdict(list)

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            # for DPM-solver++
            old_pred_original_sample = None
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # Note: Mochi uses reversed timesteps. To ensure compatibility with methods like FasterCache, we need
                # to make sure we're using the correct non-reversed timestep values.
                self._current_timestep = 1000 - t

                latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                # latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latent_model_input.shape[0])

                # predict noise model_output
                transformer_output = self.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=prompt_embeds,
                    encoder_attention_mask=prompt_attention_mask,
                    concept_hidden_states=concept_embeds,
                    concept_attention_mask=concept_attention_mask,
                    timestep=timestep,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )
                noise_pred = transformer_output[0]
                current_concept_attention_dict = transformer_output[1]
                for key in current_concept_attention_dict:
                    if current_concept_attention_dict[key] is not None:
                        concept_attention_dict[key].append(current_concept_attention_dict[key])
                # concept_attention_dict["concept_attention_maps"].append(
                #     current_concept_attention_dict["concept_attention_maps"]
                # )

                noise_pred = noise_pred.float()
                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)



                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents.to(torch.float32), return_dict=False)[0]
                latents = latents.to(latents_dtype)

                # call the callback, if provided
                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    # negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        # Reshape the concept attention dict to the correct shape
        # concept_attention_dict["concept_attention_maps"] = torch.stack(concept_attention_dict["concept_attention_maps"], dim=0)
        # Pull ou the timesteps and layers of interest
        # concept_attention_dict["concept_attention_maps"] = concept_attention_dict["concept_attention_maps"][concept_attention_kwargs["timesteps"]]
        # concept_attention_dict["concept_attention_maps"] = concept_attention_dict["concept_attention_maps"][:, :, concept_attention_kwargs["layers"]]
        # # Apply a softmax over the concept dimension
        # concept_attention_dict["concept_attention_maps"] = torch.nn.functional.softmax(concept_attention_dict["concept_attention_maps"], dim=1)
        # # # Rearrange the tensor to the correct shape
        # grid_height = height // (self.vae_spatial_scale_factor  * self.transformer.config.patch_size)
        # grid_width = width // (self.vae_spatial_scale_factor * self.transformer.config.patch_size)
        # concept_attention_dict["concept_attention_maps"] = einops.rearrange(
        #     concept_attention_dict["concept_attention_maps"],
        #     "steps concepts layers (frames height width) -> steps concepts layers frames height width",
        #     frames=latent_frames,
        #     width=grid_width,
        #     height=grid_height,
        # )
        # # Reduce
        # concept_attention_dict["concept_attention_maps"] = einops.reduce(
        #     concept_attention_dict["concept_attention_maps"],
        #     "steps concepts layers frames width height -> concepts frames width height",
        #     reduction="mean",
        # )
        # Pull out only the first len(concept) concept maps
        # concept_attention_dict["concept_attention_maps"] = concept_attention_dict["concept_attention_maps"][:len(concepts)]

        if not output_type == "latent":
            # Discard any padding frames that were added for CogVideoX 1.5
            # latents = latents[:, additional_frames:]
            # video = self.decode_latents(latents)
            # video = self.video_processor.postprocess_video(video=video, output_type=output_type)

            # unscale/denormalize the latents
            # denormalize with the mean and std if available and not None
            has_latents_mean = hasattr(self.vae.config, "latents_mean") and self.vae.config.latents_mean is not None
            has_latents_std = hasattr(self.vae.config, "latents_std") and self.vae.config.latents_std is not None
            if has_latents_mean and has_latents_std:
                latents_mean = (
                    torch.tensor(self.vae.config.latents_mean).view(1, 12, 1, 1, 1).to(latents.device, latents.dtype)
                )
                latents_std = (
                    torch.tensor(self.vae.config.latents_std).view(1, 12, 1, 1, 1).to(latents.device, latents.dtype)
                )
                latents = latents * latents_std / self.vae.config.scaling_factor + latents_mean
            else:
                latents = latents / self.vae.config.scaling_factor

            video = self.vae.decode(latents, return_dict=False)[0]
            video = self.video_processor.postprocess_video(video, output_type=output_type)

        else:
            video = latents

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (video,)

        return MochiPipelineOutput(frames=video), concept_attention_dict

    def encode_video(self, video, prompt="", negative_prompt=None, device="gpu", concepts=["dog", "grass"], t=0, guidance_scale=0):

        do_classifier_free_guidance = guidance_scale > 1.0
        num_videos_per_prompt = 1
        prompt_embeds = None
        negative_prompt_embeds = None
        max_sequence_length = 226

        # 3. Encode input prompt
        prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

        ############# Encode the concepts #############
        concept_embeds, concept_attention_mask = self.encode_concepts(
            concepts,
            device=device,
            dtype=prompt_embeds.dtype
        )
        if do_classifier_free_guidance:
            concept_embeds = torch.cat([concept_embeds, concept_embeds], dim=0)
            concept_attention_mask = torch.cat([concept_attention_mask, concept_attention_mask], dim=0)
        ###############################################

        start_time = time.time()
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                self.vae.gradient_checkpointing = False
                latents = self.vae.config.scaling_factor * self.vae.encode(video.to(torch.bfloat16)).latent_dist.sample()
                # breakpoint()

        vae_time = time.time()
        latents = latents.permute(0, 2, 1, 3, 4)  # BxCxTxHxW -> BxTxCxHxW

        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents

        t = torch.tensor(t, device='cuda')
        # noise = torch.randn_like(latents).to('cuda')
        noise = util.randn_tensor(latents.shape, dtype=torch.float32, device='cuda')
        noise.to(latents.dtype)
        sigma = self.scheduler.sigmas[t].flatten()
        noise = torch.cat([noise] * 2) if do_classifier_free_guidance else noise
        noisy_latent = latent_model_input + noise * torch.tensor(sigma, device='cuda')
        #
        # t = torch.tensor(t, device=self.device)
        # noise = torch.randn_like(latents).to(self.device)
        # noisy_latent = self.scheduler.add_noise(latents, noise, t)


        with torch.no_grad():
            timestep = t.expand(latents.shape[0])
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    cond_batch = self.text_embed.repeat(latents.shape[0], 1, 1)

                    transformer_output = self.transformer(
                        hidden_states=noisy_latent,
                        encoder_hidden_states=prompt_embeds,
                        encoder_attention_mask=prompt_attention_mask,
                        concept_hidden_states=concept_embeds,
                        concept_attention_mask=concept_attention_mask,
                        timestep=timestep,
                        return_dict=False,
                    )

        unet_time = (time.time() - vae_time)
        print(f'vae time: {vae_time - start_time:.3f}, transformer time: {unet_time:.3f}')


        return transformer_output[1]