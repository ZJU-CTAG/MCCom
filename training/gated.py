"""Llama with a sigmoid gate before the attention output projection."""
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import (
    ALL_ATTENTION_FUNCTIONS, LlamaAttention, apply_rotary_pos_emb, eager_attention_forward,
)


def architecture():
    return LlamaConfig(
        vocab_size=16256, hidden_size=768, intermediate_size=1920, num_hidden_layers=16,
        num_attention_heads=12, num_key_value_heads=6, head_dim=64, max_position_embeddings=2048,
        rope_parameters={'rope_type': 'default', 'rope_theta': 1_000_000.},
        rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
        pad_token_id=3, use_cache=False, architectures=['GatedLlamaForCausalLM'])


class GatedAttention(LlamaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.gate = nn.Linear(config.hidden_size, self.o_proj.in_features, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, k, v = (proj(hidden_states).view(shape).transpose(1, 2)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward)
        out, weights = attention(self, q, k, v, attention_mask,
                                 dropout=self.attention_dropout if self.training else 0.,
                                 scaling=self.scaling, **kwargs)
        gated = out.reshape_as(hidden_states) * torch.sigmoid(self.gate(hidden_states))
        return self.o_proj(gated), weights


class GatedLlamaForCausalLM(LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        for i, layer in enumerate(self.model.layers):
            layer.self_attn = GatedAttention(config, i)
        self.post_init()


# Store the custom implementation in checkpoints for AutoModel loading.
GatedLlamaForCausalLM.register_for_auto_class('AutoModelForCausalLM')
