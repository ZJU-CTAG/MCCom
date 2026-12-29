import unittest
from types import SimpleNamespace

import torch
from dual_decoding import SPDecoding
from utils.decoding_strategy import Decoding
from utils.speculative import SpeculativeDecoding


class Model:
    def __init__(self):
        self.requested = []

    def forward(self, inputs, use_cache, logits_to_keep=0):
        self.requested.append(logits_to_keep)
        indices = torch.arange(inputs.size(1))[-logits_to_keep:]
        return SimpleNamespace(logits=indices[None, :, None], past_key_values=inputs)

    __call__ = forward


class SpeculativeTest(unittest.TestCase):
    def test_projection_retains_correction_and_cache(self):
        model = Model()
        decoder = Decoding(model, "opc", SimpleNamespace(vocab={}), 8, "cpu", None)
        inputs = torch.arange(9).unsqueeze(0)
        for length in (0, 3):
            logits, cache = decoder.verify_logits(inputs, length)
            self.assertIs(cache, inputs)
            self.assertEqual(logits[:, 0].tolist(), list(range(8 - length, 9)))
        self.assertEqual(model.requested, [1, 4])

    def test_prepared_context(self):
        decoder = Decoding(Model(), "opc", SimpleNamespace(vocab={}), 8, "cpu", None)
        ids = torch.tensor([[1, 2, 3]])
        self.assertIs(decoder.context_tensor("", "", "", {"context_ids": ids}), ids)

    def test_stop_inside_mined_draft(self):
        tokenizer = SimpleNamespace(vocab={}, eos_token_id=8, decode=lambda t, **kw: list(t))
        decoder = SpeculativeDecoding(Model(), "opc", tokenizer, 4, "cpu", None)
        decoder.newlines = {2}
        decoder.set_task("repoeval_line")
        decoder.prepare_draft_tokens = lambda _: [1, 2, 3]
        decoder.verify_logits = lambda *_, **kw: (torch.eye(5)[1:], None)
        output = decoder.verify_and_continue(task_id="r/1", context_ids=torch.tensor([[9]]),
                                             flag="verified", small_output="draft")
        self.assertEqual(output, [1, 2])


class CloudVerificationTest(unittest.TestCase):
    def run_cloud(self, draft, predictions, limit=8):
        calls = []

        def model(inputs, use_cache, past_key_values, logits_to_keep):
            cached = 0 if past_key_values is None else past_key_values[0][0].size(2)
            calls.append((cached, inputs[0].tolist()))
            tokens = predictions[len(calls) - 1]
            self.assertEqual(len(tokens), logits_to_keep)
            layer = torch.zeros(1, 1, cached + inputs.size(1), 1)
            return SimpleNamespace(logits=torch.eye(10)[tokens].unsqueeze(0),
                                   past_key_values=((layer, layer),))

        tokenizer = SimpleNamespace(vocab={}, eos_token_id=9, encode=lambda *a, **kw: draft,
                                    decode=lambda ids, **kw: [i for i in ids if i != 9])
        model.forward = model
        decoder = SPDecoding(model, "opc", tokenizer, limit, "cpu", None)
        decoder.set_task("repoeval_line")
        decoder.newlines = {2}
        result = decoder.generate(context_ids=torch.tensor([[7, 8]]), task_id="repo/1",
                                  small_output="draft", flag="verified")
        return result, calls

    def test_mismatch_crops_cache_and_only_uses_draft_once(self):
        result, calls = self.run_cloud([1, 3, 4], [[1, 5, 6, 7], [6], [9]])
        self.assertEqual(result, [1, 5, 6])
        self.assertEqual(calls, [(0, [7, 8, 1, 3, 4]), (3, [5]), (4, [6])])

    def test_only_accepted_boundary_stops_cloud_draft(self):
        self.assertEqual(self.run_cloud([2, 3], [[2, 3, 2]])[0], [2, 3, 2])
        self.assertEqual(self.run_cloud([1, 2, 3], [[1, 2, 5, 6]])[0], [1, 2])

    def test_eos_and_length_limit(self):
        self.assertEqual(self.run_cloud([1, 3], [[1, 3, 9]])[0], [1, 3])
        self.assertEqual(self.run_cloud([1, 3, 4], [[1, 3, 5]], limit=2)[0], [1, 3])
