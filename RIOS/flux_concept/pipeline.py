import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, Dict, List, Optional, Union
from einops import rearrange

from diffusers import FluxPipeline, AutoencoderKL
from diffusers.pipelines.flux.pipeline_flux import retrieve_timesteps, calculate_shift
from flux_concept.transformer import FluxTransformer2DModel
from diffusers.utils.torch_utils import randn_tensor


def get_last_one_index(t: torch.Tensor) -> torch.Tensor:
    """
    Finds the last index of 1 for each row in a batch of tensors.

    Args:
        t (torch.Tensor): A 2D tensor of shape (batch_size, sequence_length).

    Returns:
        torch.Tensor: A 1D tensor of shape (batch_size,) where each element
                      is the last index of 1 for its corresponding row.
                      Returns -1 if no 1 is found in a row.
    """
    if t.dim() != 2:
        raise ValueError("Input tensor must be 2-dimensional.")

    batch_size, tensor_dim = t.shape
    has_ones = torch.any(t == 1, dim=1)
    t_flipped = torch.flip(t, dims=[1])
    dist_from_end = torch.argmax(t_flipped, dim=1)
    last_indices = tensor_dim - 1 - dist_from_end
    last_indices[~has_ones] = -1

    return last_indices


class RefAMFluxPipeline(nn.Module):
    def __init__(self, model_name, inference_steps, device, dtype, layers=range(4, 17), seed=53557, softmax=True):
        super().__init__()
        self.device = device
        self.dtype = dtype

        self.layer = layers
        self.head = None
        if self.head is not None:
            print("Using head", self.head)

        self.seed = seed
        self.generator = torch.Generator(device=device).manual_seed(self.seed) if self.seed is not None else None

        self.model_name = model_name

        transformer = FluxTransformer2DModel.from_pretrained(
            self.model_name,
            subfolder="transformer",
            torch_dtype=dtype,
        ).to(device)

        self.pipe = FluxPipeline.from_pretrained(
            self.model_name,
            transformer=transformer,
            torch_dtype=dtype,
        ).to(device)

        self.vae = self.pipe.vae
        self.transformer = self.pipe.transformer
        self.tokenizer_2 = self.pipe.tokenizer_2
        
        self.scheduler = self.pipe.scheduler
        self.inference_steps = inference_steps
        
        for param in self.parameters():
            param.requires_grad = False
        
        self.softmax = softmax
            
        for l, blk in enumerate(self.transformer.transformer_blocks):
            blk.layer_id = l
            if self.layer is not None and l in self.layer:
                blk.attn.processor.attn_cache = []
                blk.attn.processor.softmax = self.softmax
                blk.attn.processor.head = self.head
                blk.attn.processor.keep_head = False
            else:
                blk.attn.processor.attn_cache = None
        
        for l, blk in enumerate(self.transformer.single_transformer_blocks):
            blk.layer_id = l + 19
            if self.layer is not None and l+19 in self.layer:
                blk.attn.processor.attn_cache = []
                blk.attn.processor.softmax = self.softmax
                blk.attn.processor.head = self.head
                blk.attn.processor.keep_head = False
            else:
                blk.attn.processor.attn_cache = None


    def _set_attention_recording(self, record: bool):
        # Helper to enable/disable attention caching on blocks
        for l, blk in enumerate(self.transformer.transformer_blocks):
            if self.layer is not None and blk.layer_id in self.layer:
                blk.attn.processor.attn_cache = [] if record else None
                blk.attn.processor.keep_head = False
        
        for l, blk in enumerate(self.transformer.single_transformer_blocks):
             if self.layer is not None and blk.layer_id in self.layer:
                blk.attn.processor.attn_cache = [] if record else None
                blk.attn.processor.keep_head = False


    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_t5_prompt_embeds
    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self.pipe._execution_device
        dtype = dtype or self.pipe.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.pipe.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.pipe.tokenizer_2(prompt, padding="longest", return_tensors="pt").input_ids

        prompt_embeds = self.pipe.text_encoder_2(text_input_ids.to(device), output_hidden_states=False)[0]

        dtype = self.pipe.text_encoder_2.dtype
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        _, seq_len, _ = prompt_embeds.shape

        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        lenghts = get_last_one_index(text_inputs.attention_mask)
        return prompt_embeds, lenghts + 1

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_clip_prompt_embeds
    def _get_clip_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        num_images_per_prompt: int = 1,
        device: Optional[torch.device] = None,
    ):
        device = device or self.pipe._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer_max_length,
            truncation=True,
            return_overflowing_tokens=False,
            return_length=False,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.pipe.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
        
        prompt_embeds = self.pipe.text_encoder(text_input_ids.to(device), output_hidden_states=False)

        prompt_embeds = prompt_embeds.pooler_output
        prompt_embeds = prompt_embeds.to(dtype=self.pipe.text_encoder.dtype, device=device)

        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

        lenghts = get_last_one_index(text_inputs.attention_mask) + 1
        return prompt_embeds, lenghts

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.encode_prompt
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        prompt_2: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        max_sequence_length: int = 512,
        lora_scale: Optional[float] = None, sinks = None, merge_sinks=False
    ):
        r"""

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in all text-encoders
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            lora_scale (`float`, *optional*):
                A lora scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
        """
        device = device or self.pipe._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

            pooled_prompt_embeds, prompt_clip_lenghts = self._get_clip_prompt_embeds(
                prompt=prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
            )
            prompt_embeds, prompt_t5_lenghts  = self._get_t5_prompt_embeds(
                prompt=prompt_2,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
            )
            if sinks is not None:
                if merge_sinks:
                    sinks = [" ".join(sinks)]
                sinks_pooled_prompt_embeds, sinks_clip_lenghts = self._get_clip_prompt_embeds(
                    prompt=sinks,
                    device=device,
                    num_images_per_prompt=num_images_per_prompt,
                )
                sinks_prompt_embeds, sinks_t5_lenghts = self._get_t5_prompt_embeds(
                    prompt=sinks,
                    num_images_per_prompt=num_images_per_prompt,
                    max_sequence_length=max_sequence_length,
                    device=device,
                )
                
                merged_sinks = []
                for i in range(len(sinks_clip_lenghts)):
                    cropped_sink = sinks_pooled_prompt_embeds[i, :sinks_clip_lenghts[i]]
                    merged_sinks.append(cropped_sink)

                merged_sink = torch.cat(merged_sinks, dim=0)

                for i in range(len(prompt_clip_lenghts)):
                    start_idx = prompt_clip_lenghts[i]
                    end_idx = start_idx + merged_sink.shape[0]

                    if end_idx <= 512:
                        pooled_prompt_embeds[i, start_idx:end_idx] = merged_sink

                merged_sinks_t5 = []
                for i in range(len(sinks_t5_lenghts)):
                    cropped_sink_t5 = sinks_prompt_embeds[i, :sinks_t5_lenghts[i]]
                    merged_sinks_t5.append(cropped_sink_t5)
                merged_sink_t5 = torch.cat(merged_sinks_t5, dim=0)

                for i in range(len(prompt_t5_lenghts)):
                    start_idx = prompt_t5_lenghts[i]
                    end_idx = start_idx + merged_sink_t5.shape[0] 

                    if end_idx <= max_sequence_length:
                        prompt_embeds[i, start_idx:end_idx] = merged_sink_t5[:]

        dtype = self.pipe.text_encoder.dtype if self.pipe.text_encoder is not None else self.pipe.transformer.dtype
        text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)

        return prompt_embeds, pooled_prompt_embeds, text_ids
                
    def forward(
        self, image, source_prompt=None, concept_prompts=[], noise=None, noise_steps=None,
        SINKS: List[str] = None, merge_sinks: bool = False,
        joint_attention_kwargs=None, guidance_scale=3.5
    ):
        device = image.device

        num_channels_latents = self.transformer.config.in_channels // 4
        height = (int(image.shape[2]) // self.pipe.vae_scale_factor)
        width = (int(image.shape[3]) // self.pipe.vae_scale_factor)
        
        shape = (image.shape[0], num_channels_latents, height, width)
        
        # set timestep
        sigmas = np.linspace(1.0, 1 / self.inference_steps, self.inference_steps)
        image_seq_len = shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.base_image_seq_len,
            self.scheduler.config.max_image_seq_len,
            self.scheduler.config.base_shift,
            self.scheduler.config.max_shift,
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            self.inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        
        if isinstance(noise_steps, int):
            noise_steps_list = [noise_steps]
            return_single = True
        else:
            noise_steps_list = noise_steps
            return_single = False
            
        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
            prompt=source_prompt,
            prompt_2=None,
            max_sequence_length=self.pipe.tokenizer_max_length,
            device=device,
        )

        concept_embeds, _, _ = self.encode_prompt(
            prompt=concept_prompts,
            prompt_2=concept_prompts,
            device=device,
            sinks=SINKS, merge_sinks=merge_sinks,
            max_sequence_length=self.pipe.tokenizer_max_length
        )
        
        if noise is None and noise_steps is not None:
             noise = randn_tensor(shape, device=device, generator=self.generator, dtype=self.dtype)

        clean_latents = self.image_to_latents(image).to(device=device).to(self.dtype)

        latent_image_ids = self.pipe._prepare_latent_image_ids(image.shape[0], height // 2, width // 2, device, image.dtype)
        guidance = torch.full([1], guidance_scale, device=device, dtype=self.dtype).expand(shape[0])

        outputs = []
        
        for n_step in noise_steps_list:
            timestep = timesteps[-n_step].expand(shape[0])

            current_latent = self.scheduler.scale_noise(clean_latents, self.scheduler.timesteps[-n_step].unsqueeze(0), noise)
            latent_model_input = self.pipe._pack_latents(current_latent, image.shape[0], num_channels_latents, height, width)

            indices = None
            pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep/1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        concept_hidden_states=concept_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                        softmax_weights=None,
                        indices=indices,
            )

            out = []
            for l, blk in enumerate(self.transformer.transformer_blocks):
                if blk.attn.processor.attn_cache is not None:
                    out.append(torch.cat(blk.attn.processor.attn_cache).detach())
                    blk.attn.processor.attn_cache = []

            for l, blk in enumerate(self.transformer.single_transformer_blocks):
                if blk.attn.processor.attn_cache is not None:
                    out.append(torch.cat(blk.attn.processor.attn_cache).detach())
                    blk.attn.processor.attn_cache = []

            pred_step = torch.stack(out, dim=1)

            del out

            ind = int((height//2) * (width//2))
            pred_step = pred_step[:, :, -ind:, :-ind].mean(dim=1)

            pred_step = rearrange(pred_step, "b (h w) l -> b l h w", h=height//2, w=width//2)

            outputs.append(pred_step.cpu())
        
        if return_single:
            return outputs[0]
        
        return torch.stack(outputs, dim=0).mean(dim=0)

    def image_to_latents(self, image: torch.Tensor):
        image = 2.0 * image - 1.0
        
        posterior = self.vae.encode(image).latent_dist.mean

        image_latents = (posterior - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        return image_latents
