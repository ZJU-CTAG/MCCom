"""Greedy HF assisted decoding with separate, unpadded decoder-only prompts."""
from copy import copy

import torch
from transformers.generation.candidate_generator import AssistedCandidateGenerator


def generate_with_draft_prompt(target, assistant, input_ids, draft_input_ids, *,
                               max_new_tokens, stopping_criteria=None):
    """Return full target IDs, using the same tokenizer and a separate draft prompt.

    Both prompts include their own special tokens. The assistant sees the fixed
    draft prompt followed by all confirmed tokens. No target KV entries are
    shared. Only batch-one, greedy, unpadded decoder-only generation is supported.
    """
    for ids in (input_ids, draft_input_ids):
        if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) == 0:
            raise ValueError("Each prompt must be a nonempty [1, length] tensor")
    if target.config.is_encoder_decoder or assistant.config.is_encoder_decoder:
        raise ValueError("Requires decoder-only models")
    if target.config.vocab_size != assistant.config.vocab_size:
        raise ValueError("Requires a shared token vocabulary")

    # Keep the override local to this call. A shallow copy shares the weights
    # and leaves the target's normal generate() and the HF classes untouched.
    model = copy(target)
    prompt = draft_input_ids.to(assistant.device)
    start = input_ids.size(1)

    def make_generator(*args, **kwargs):
        generator = target._get_candidate_generator(*args, **kwargs)
        if type(generator) is not AssistedCandidateGenerator:
            raise ValueError("Requires standard same-tokenizer assisted decoding")
        # Keep the original generator as the owner of both cache and schedule.
        # An instance-level closure on it would retain its KV cache in a cycle.
        native = generator.get_candidates
        # Express the stopping budget in assistant coordinates so HF can
        # crop its cache normally even after a rejected first candidate.
        delta = prompt.size(1) - start
        generator.generation_config.max_length += delta
        generator.main_model_min_length = max(0, generator.main_model_min_length + delta)
        opts = generator.assistant_kwargs
        opts['attention_mask'] = torch.ones_like(prompt)
        opts.pop('position_ids', None)
        opts.pop('cache_position', None)

        def get_candidates(ids):
            confirmed = ids[:, start:].to(prompt.device)
            short = torch.cat((prompt, confirmed), dim=1) if confirmed.size(1) else prompt
            candidates, logits = native(short)
            proposed = candidates[:, short.size(1):].to(ids.device)
            return torch.cat((ids, proposed), dim=1), logits

        class PromptAdapter:
            def get_candidates(self, ids):
                return get_candidates(ids)

            def __getattr__(self, name):
                return getattr(generator, name)

        return PromptAdapter()

    model._get_candidate_generator = make_generator
    return model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                          assistant_model=assistant, use_cache=True, do_sample=False,
                          num_beams=1, max_new_tokens=max_new_tokens,
                          stopping_criteria=stopping_criteria)
