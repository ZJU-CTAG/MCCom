import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from types import SimpleNamespace
from unittest.mock import patch

from first_SD import FirstSPDecoding
from utils.tree_draft import DraftSource, Trie, retain, clean_python_code


class TreeAttentionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_branch_logits_and_compacted_continuation(self):
        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        config._attn_implementation = "sdpa"
        model = LlamaForCausalLM(config).eval()
        tree = Trie([[11, 12, 13], [11, 14, 15], [20]])
        prompt = [1, 2, 3, 4]
        for cached in [0, 3]:
            cache = (
                model(torch.tensor([prompt[:cached]])).past_key_values
                if cached
                else None
            )
            seed = prompt[cached:]
            kw = tree.attention(cached, len(seed), torch.float32, "cpu")
            out = model(torch.tensor([seed + tree.ids]), past_key_values=cache, **kw)
            for path, slots in [
                ([11, 12, 13], [1, 2, 3]),
                ([11, 14, 15], [1, 4, 5]),
                ([20], [6]),
            ]:
                ref = model(torch.tensor([prompt + path])).logits
                torch.testing.assert_close(
                    out.logits[:, [len(seed) - 1 + i for i in [0] + slots]],
                    ref[:, len(prompt) - 1 :],
                    atol=1e-6,
                    rtol=1e-5,
                )
            cache = retain(out.past_key_values, len(prompt), [1, 4, 5])
            next_logits = model(torch.tensor([[16]]), past_key_values=cache).logits
            ref = model(torch.tensor([prompt + [11, 14, 15, 16]])).logits
            torch.testing.assert_close(next_logits, ref[:, -1:], atol=1e-6, rtol=1e-5)


class DraftCacheTest(unittest.TestCase):
    def test_static_lines_reused_while_cursor_advances(self):
        tok = SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids))
        prefix = "a = 1\n"
        suffix = "# note\na = 1\nb = 2\n"
        snippet = "b = 2\nc = 3\n"
        source = DraftSource(prefix, suffix, [snippet], False, tok, list)
        with patch(
            "utils.tree_draft.clean_python_code", wraps=clean_python_code
        ) as clean:
            self.assertEqual(source.paths([], 128)[0], list("b = 2\n"))
            self.assertEqual(source.paths(list("b = 2\n"), 128)[0], list("c = 3\n"))
            self.assertEqual(
                [call.args[0] for call in clean.call_args_list],
                [prefix, suffix, snippet, prefix + "b = 2\n"],
            )

    def test_strict_before_relaxed_distinct_top_four(self):
        refs = ["other = f(x)\n" + x + "\n" for x in "aabcd"]
        refs.append("result = f(x)\nz\n")
        source = DraftSource("result = f(x)\n", "", refs, False, None, list)
        self.assertEqual(source.paths([], 1), [[x] for x in "zabc"])


class LocalRoutingTest(unittest.TestCase):
    def test_confidence_uses_selected_branch_across_rounds(self):
        class Model:
            dtype = torch.float32

            def __call__(self, inputs, past_key_values, use_cache, **kwargs):
                if past_key_values is None:
                    # No draft on the first round. The next lookup must use token 1.
                    probs = [0.95]
                else:
                    # Root selects the second branch. The first branch's .99
                    # must not contribute to the routing confidence.
                    probs = [0.7, 0.99, 0.6]
                logits = torch.tensor([[1 - p, p] for p in probs]).log()
                return SimpleNamespace(logits=logits[None], past_key_values=())

        tok = SimpleNamespace(vocab={}, eos_token_id=9, encode=list)
        decoder = FirstSPDecoding(
            Model(), "opc", tok, 4, "cpu", None, static_routing=True
        )
        decoder.set_task("repoeval_line")
        seen = []

        def lookup(ids, limit):
            seen.append(ids.copy())
            return [[0], [1]] if ids else []

        with patch.object(DraftSource, "paths", side_effect=lookup):
            text = decoder.generate(
                context_ids=torch.tensor([[7]]),
                prompt="x",
                draft_suffix="",
                task_id="test",
            )
        self.assertEqual(seen, [[], [1]])
        self.assertEqual(text, "")
        self.assertEqual(decoder.skip_task_id, ["test"])
        self.assertAlmostEqual(decoder.confidence["test"], 0.75, places=6)
