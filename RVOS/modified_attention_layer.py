from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
import einops
#
# from diffusers.configuration_utils import ConfigMixin, register_to_config
# from diffusers.loaders import PeftAdapterMixin
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
# from diffusers.utils.torch_utils import maybe_allow_in_graph
# from diffusers.models.attention import FeedForward
# from diffusers.models.cache_utils import CacheMixin
# from diffusers.models.embeddings import MochiCombinedTimestepCaptionEmbedding, PatchEmbed
# from diffusers.models.modeling_outputs import Transformer2DModelOutput
# from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import MochiRMSNorm

# from modified_attention_layer import ModifiedCogVideoXBlock


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class ModifiedMochiAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        added_kv_proj_dim: int,
        processor: "ModifiedMochiAttnProcessor2_0",
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        added_proj_bias: bool = True,
        out_dim: Optional[int] = None,
        out_context_dim: Optional[int] = None,
        out_bias: bool = True,
        context_pre_only: bool = False,
        eps: float = 1e-5,
    ):
        super().__init__()
        # from .normalization import MochiRMSNorm

        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.out_context_dim = out_context_dim if out_context_dim else query_dim
        self.context_pre_only = context_pre_only

        self.heads = out_dim // dim_head if out_dim is not None else heads

        self.norm_q = MochiRMSNorm(dim_head, eps, True)
        self.norm_k = MochiRMSNorm(dim_head, eps, True)
        self.norm_added_q = MochiRMSNorm(dim_head, eps, True)
        self.norm_added_k = MochiRMSNorm(dim_head, eps, True)

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(query_dim, self.inner_dim, bias=bias)

        self.add_k_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)
        self.add_v_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)
        if self.context_pre_only is not None:
            self.add_q_proj = nn.Linear(added_kv_proj_dim, self.inner_dim, bias=added_proj_bias)

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, self.out_dim, bias=out_bias))
        self.to_out.append(nn.Dropout(dropout))

        if not self.context_pre_only:
            self.to_add_out = nn.Linear(self.inner_dim, self.out_context_dim, bias=out_bias)

        self.processor = processor

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        concepts_hidden_states: Optional[torch.Tensor] = None,
        concepts_attention_mask: Optional[torch.Tensor] = None,
        compute_cross_attention: Optional[bool] = False,
        **kwargs,
    ):
        return self.processor(
            self,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            concepts_hidden_states=concepts_hidden_states,
            concepts_attention_mask=concepts_attention_mask,
            compute_cross_attention=compute_cross_attention,
            **kwargs,
        )


class ModifiedMochiAttnProcessor2_0:
    """Attention processor used in Mochi."""

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("MochiAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: "ModifiedMochiAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        concepts_hidden_states: torch.Tensor,
        concepts_attention_mask: torch.Tensor,
        image_rotary_emb: Optional[torch.Tensor] = None,
        compute_cross_attention: Optional[bool] = False,
        compute_actual_ca: Optional[bool] = False,
    ):


        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        encoder_query = attn.add_q_proj(encoder_hidden_states)
        encoder_key = attn.add_k_proj(encoder_hidden_states)
        encoder_value = attn.add_v_proj(encoder_hidden_states)

        encoder_query = encoder_query.unflatten(2, (attn.heads, -1))
        encoder_key = encoder_key.unflatten(2, (attn.heads, -1))
        encoder_value = encoder_value.unflatten(2, (attn.heads, -1))

        if attn.norm_added_q is not None:
            encoder_query = attn.norm_added_q(encoder_query)
        if attn.norm_added_k is not None:
            encoder_key = attn.norm_added_k(encoder_key)

        # breakpoint()

        if image_rotary_emb is not None:

            def apply_rotary_emb(x, freqs_cos, freqs_sin):
                x_even = x[..., 0::2].float()
                x_odd = x[..., 1::2].float()

                cos = (x_even * freqs_cos - x_odd * freqs_sin).to(x.dtype)
                sin = (x_even * freqs_sin + x_odd * freqs_cos).to(x.dtype)

                return torch.stack([cos, sin], dim=-1).flatten(-2)

            query = apply_rotary_emb(query, *image_rotary_emb)
            key = apply_rotary_emb(key, *image_rotary_emb)

        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        encoder_query, encoder_key, encoder_value = (
            encoder_query.transpose(1, 2),
            encoder_key.transpose(1, 2),
            encoder_value.transpose(1, 2),
        )

        #0########################################
        if concepts_hidden_states is not None:
            encoder_query_concept = attn.add_q_proj(concepts_hidden_states)
            encoder_key_concept = attn.add_k_proj(concepts_hidden_states)
            encoder_value_concept = attn.add_v_proj(concepts_hidden_states)

            # unflatten 2nd dim into (attn.head * x)
            encoder_query_concept = encoder_query_concept.unflatten(2, (attn.heads, -1))
            encoder_key_concept = encoder_key_concept.unflatten(2, (attn.heads, -1))
            encoder_value_concept = encoder_value_concept.unflatten(2, (attn.heads, -1))

            if attn.norm_added_q is not None:
                encoder_query_concept = attn.norm_added_q(encoder_query_concept)
            if attn.norm_added_k is not None:
                encoder_key_concept = attn.norm_added_k(encoder_key_concept)

            encoder_query_concept, encoder_key_concept, encoder_value_concept = (
                encoder_query_concept.transpose(1, 2),
                encoder_key_concept.transpose(1, 2),
                encoder_value_concept.transpose(1, 2),
            )
        #1########################################


        sequence_length = query.size(2)
        encoder_sequence_length = encoder_query.size(2)
        total_length = sequence_length + encoder_sequence_length

        #0########################################
        if concepts_hidden_states is not None:
            encoder_sequence_length_concept = encoder_query_concept.size(2)
            total_length_concept = sequence_length + encoder_sequence_length_concept
        #1########################################

        batch_size, heads, _, dim = query.shape
        attn_outputs = []
        attn_outputs_concepts = []
        for idx in range(batch_size):
            mask = attention_mask[idx][None, :]
            valid_prompt_token_indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()

            valid_encoder_query = encoder_query[idx : idx + 1, :, valid_prompt_token_indices, :]
            valid_encoder_key = encoder_key[idx : idx + 1, :, valid_prompt_token_indices, :]
            valid_encoder_value = encoder_value[idx : idx + 1, :, valid_prompt_token_indices, :]

            valid_query = torch.cat([query[idx : idx + 1], valid_encoder_query], dim=2)
            valid_key = torch.cat([key[idx : idx + 1], valid_encoder_key], dim=2)
            valid_value = torch.cat([value[idx : idx + 1], valid_encoder_value], dim=2)

            attn_output = F.scaled_dot_product_attention(
                valid_query, valid_key, valid_value, dropout_p=0.0, is_causal=False
            )
            valid_sequence_length = attn_output.size(2)
            attn_output = F.pad(attn_output, (0, 0, 0, total_length - valid_sequence_length))
            attn_outputs.append(attn_output)


            #0###########################################################################################################
            if concepts_hidden_states is not None:
                mask = concepts_attention_mask[idx][None, :]
                valid_prompt_token_indices = torch.nonzero(mask.flatten(), as_tuple=False).flatten()

                valid_encoder_query = encoder_query_concept[idx : idx + 1, :, valid_prompt_token_indices, :]
                valid_encoder_key = encoder_key_concept[idx : idx + 1, :, valid_prompt_token_indices, :]
                valid_encoder_value = encoder_value_concept[idx : idx + 1, :, valid_prompt_token_indices, :]

                valid_query_concept = torch.cat([query[idx : idx + 1], valid_encoder_query], dim=2)
                valid_key_concept = torch.cat([key[idx : idx + 1], valid_encoder_key], dim=2)
                valid_value_concept = torch.cat([value[idx : idx + 1], valid_encoder_value], dim=2)

                attn_output = F.scaled_dot_product_attention(
                    valid_query_concept, valid_key_concept, valid_value_concept, dropout_p=0.0, is_causal=False
                )
                valid_sequence_length = attn_output.size(2)
                attn_output = F.pad(attn_output, (0, 0, 0, total_length_concept - valid_sequence_length))
                attn_outputs_concepts.append(attn_output)
            #1############################################################################################################

        hidden_states = torch.cat(attn_outputs, dim=0)
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)

        # this hidden_states => img_attn encoder_sequence_length
        hidden_states, encoder_hidden_states = hidden_states.split_with_sizes(
            (sequence_length, encoder_sequence_length), dim=1
        )

        concept_attention_dict = {}
        if compute_cross_attention:
            concept_attention_dict.update({
                # "output_space_concept_vectors": concepts_hidden_states.detach().cpu(),
                # "output_space_image_vectors": hidden_states.detach().cpu(),
                # "cross_attention_concept_vectors": encoder_hidden_states.detach().cpu(),
                # "cross_attention_image_vectors": hidden_states.detach().cpu(),
                "cross_query": valid_query.detach().cpu(),
                "cross_key": valid_key.detach().cpu(),
                # "total_length": total_length,
            })

        #0############################################################################################################
        if concepts_hidden_states is not None:
            hidden_states_concepts = torch.cat(attn_outputs_concepts, dim=0)
            hidden_states_concepts = hidden_states_concepts.transpose(1, 2).flatten(2, 3)
            _, concepts_hidden_states = hidden_states_concepts.split_with_sizes(
                (sequence_length, encoder_sequence_length_concept), dim=1
            )
            if compute_actual_ca:
                concept_attention_dict.update(
                    {
                        "cross_query_concept": hidden_states.detach().cpu(),
                        "cross_key_concept": concepts_hidden_states.detach().cpu(),
                    }
                )
            else:
                concept_attention_dict.update(
                    {
                        "cross_query_concept": valid_query_concept.detach().cpu(),
                        "cross_key_concept": valid_key_concept.detach().cpu(),
                    }
                )

        #1############################################################################################################

        # scale_factor = 1 / math.sqrt(query.size(-1))
        # attn_weight = query @ key.transpose(-2, -1) * scale_factor
        # attn_weight = torch.softmax(attn_weight, dim=-1)



        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if hasattr(attn, "to_add_out"):
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            #0############################################################################################################
            if concepts_hidden_states is not None:
                concepts_hidden_states = attn.to_add_out(concepts_hidden_states)
            #1############################################################################################################


        return hidden_states, encoder_hidden_states, concepts_hidden_states, concept_attention_dict