"""CPU checks for separate HF prompts, without downloading model weights."""
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from utils.hf_assisted import generate_with_draft_prompt


class DraftPromptTest(unittest.TestCase):
    def test_asymmetric(self):
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, pad_token_id=0, eos_token_id=None)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            target = LlamaForCausalLM(config).eval()
            draft = LlamaForCausalLM(config).eval()
        prompt = torch.tensor([[1, 7, 13, 6, 5, 2]])
        expected = target.generate(prompt, max_new_tokens=9, do_sample=False)
        forwards = []
        def capture(module, args, kwargs):
            forwards.append(kwargs['input_ids'].clone())
        hook = draft.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            for short in (prompt[:, -2:], prompt, torch.tensor([[3]])):
                forwards.clear()
                actual = generate_with_draft_prompt(target, draft, prompt, short,
                                                    max_new_tokens=9)
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(forwards[0], short))
                self.assertNotIn('_get_candidate_generator', vars(target))
        finally:
            hook.remove()
        actual = generate_with_draft_prompt(target, draft, prompt, prompt[:, -2:],
                                            max_new_tokens=1)
        self.assertTrue(torch.equal(expected[:, :7], actual))
        with self.assertRaises(ValueError):
            generate_with_draft_prompt(target, draft, prompt, prompt[:, :0],
                                       max_new_tokens=9)
