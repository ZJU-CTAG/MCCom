"""Regression checks for gated attention, independent packs and exact target counting."""
import tempfile
from pathlib import Path
import unittest

import torch
from transformers import AutoModelForCausalLM

from .gated import GatedLlamaForCausalLM, architecture
from .pretrain import Packs, STEP, ROOT


class TestPlain(unittest.TestCase):
    def model(self, impl):
        cfg = architecture()
        cfg.num_hidden_layers = 2
        cfg._attn_implementation = impl
        return GatedLlamaForCausalLM(cfg).eval()

    @torch.no_grad()
    def test_cache_and_reload(self):
        model = self.model('sdpa')
        ids = torch.tensor([[6, 100, 5, 101, 7, 103]])
        target = model(ids).logits[:, -1]
        cache = model(ids[:, :-1], use_cache=True).past_key_values
        out = model(ids[:, -1:], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(out.logits[:, -1], target, atol=1e-5, rtol=1e-4)
        Path('temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir='temp') as folder:
            model.save_pretrained(folder)
            loaded = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True).eval()
            torch.testing.assert_close(loaded(ids).logits[:, -1], target)

    @unittest.skipUnless((ROOT/'preview/manifest.json').exists(), 'run the preview first')
    def test_exact_budget(self):
        budget = 2*STEP + 103424
        data = Packs(True, 16384, budget)
        self.assertEqual(len(data), 48)
        count = 0
        for i in range(len(data)):
            pack = data[i]
            self.assertTrue((pack['labels'][pack['position_ids'] == 0] == -100).all())
            count += (pack['labels'] != -100).sum().item()
        self.assertEqual(count, budget)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.no_grad()
    def test_independent_examples(self):
        model = self.model('flash_attention_2').cuda().bfloat16()
        ids = torch.tensor([[6, 333, 5, 7, 88, 2, 6, 101, 5, 100, 7, 202, 2]], device='cuda')
        offsets = torch.tensor([0, 6, 13], device='cuda', dtype=torch.int32)
        kwargs = dict(position_ids=torch.tensor([list(range(6))+list(range(7))], device='cuda'),
                      cu_seq_lens_q=offsets, cu_seq_lens_k=offsets, max_length_q=7, max_length_k=7)
        target = model(ids, **kwargs).logits[:, 6:]
        ids[:, :6] = 999
        torch.testing.assert_close(model(ids, **kwargs).logits[:, 6:], target, rtol=0, atol=0)
