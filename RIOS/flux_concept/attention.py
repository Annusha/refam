import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import inspect
import logging
from einops import rearrange
from typing import Optional, Dict, List
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb

logger = logging.getLogger(__name__)


class FluxAttnProcessor2_0:
    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("FluxAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        concept_hidden_states: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
        batch_size, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape

        # `sample` projections.
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        c_batch_size = None
        if concept_hidden_states is not None:
            c_batch_size = concept_hidden_states.size(0)
            c_states = []
            for c_idx in range(c_batch_size):
                c_hidden_states = concept_hidden_states[c_idx:c_idx+1]
                concept_hidden_states_query_proj = attn.add_q_proj(c_hidden_states)
                concept_hidden_states_key_proj = attn.add_k_proj(c_hidden_states)
                concept_hidden_states_value_proj = attn.add_v_proj(c_hidden_states)

                concept_hidden_states_query_proj = concept_hidden_states_query_proj.view(
                    batch_size, -1, attn.heads, head_dim
                ).transpose(1, 2)
                concept_hidden_states_key_proj = concept_hidden_states_key_proj.view(
                    batch_size, -1, attn.heads, head_dim
                ).transpose(1, 2)
                concept_hidden_states_value_proj = concept_hidden_states_value_proj.view(
                    batch_size, -1, attn.heads, head_dim
                ).transpose(1, 2)

                if attn.norm_added_q is not None:
                    concept_hidden_states_query_proj = attn.norm_added_q(concept_hidden_states_query_proj)
                if attn.norm_added_k is not None:
                    concept_hidden_states_key_proj = attn.norm_added_k(concept_hidden_states_key_proj)

                query_c = torch.cat([concept_hidden_states_query_proj, query], dim=2)
                key_c = torch.cat([concept_hidden_states_key_proj, key], dim=2)
                value_c = torch.cat([concept_hidden_states_value_proj, value], dim=2)
                
                if image_rotary_emb is not None:
                    query_c = apply_rotary_emb(query_c, image_rotary_emb)
                    key_c = apply_rotary_emb(key_c, image_rotary_emb)

                if self.attn_cache is not None:
                    attn_scores = (query_c @ key_c.transpose(-1, -2) / math.sqrt(head_dim))
                    if self.softmax:
                        attn_scores = attn_scores.softmax(dim=-1)
                    
                    self.attn_cache.append(attn_scores.mean(dim=1))


                hidden_states_c = F.scaled_dot_product_attention(
                    query_c, key_c, value_c, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
                )

                hidden_states_c = hidden_states_c.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
                hidden_states_c = hidden_states_c.to(query.dtype)

                concept_hidden_states_i, _ = (
                    hidden_states_c[:, : concept_hidden_states.shape[1]],
                    hidden_states_c[:, concept_hidden_states.shape[1] :],
                )

                concept_hidden_states_i = attn.to_add_out(concept_hidden_states_i)
                c_states.append(concept_hidden_states_i)

            concept_hidden_states = torch.cat(c_states)

        if encoder_hidden_states is not None:
            encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

            encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
            if attn.norm_added_k is not None:
                encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

            # attention
            query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
            key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
            value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb)
            key = apply_rotary_emb(key, image_rotary_emb)
            
        hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = (
                hidden_states[:, : encoder_hidden_states.shape[1]],
                hidden_states[:, encoder_hidden_states.shape[1] :],
            )

            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states, encoder_hidden_states, concept_hidden_states
        else:
            return hidden_states
