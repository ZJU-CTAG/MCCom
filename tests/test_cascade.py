import csv
import io
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tree_sitter import Language, Parser
import tree_sitter_python

import filter_result
from dual_decoding import SPDecoding
from first_SD import FirstSPDecoding
from main import attach_drafts
from utils.eval_util import edit_similarity, exact_match, process_examples


class MetricsTest(unittest.TestCase):
    def test_python_tokens(self):
        self.assertTrue(exact_match("", "x=  a +  b", "x = a+b"))
        self.assertTrue(exact_match("f(\n", " x, y,", "  x,y,"))
        self.assertTrue(exact_match("", "x=1 + " + chr(92), "x = 1+ " + chr(92)))
        self.assertFalse(exact_match("", "x=1" + chr(92), "x=1"))
        self.assertTrue(exact_match("if a:\n", "  x=2", "    x = 2"))
        for left, right in [("Foo()", "foo()"), ('"#a"', '"#b"'), ("a # x", "a # y"),
                            ("a", "a # x"), ('"a b"', '"ab"'), ("a b", "ab"),
                            ("if a:\n    x=1\ny=2", "if a:\n    x=1\n    y=2")]:
            self.assertFalse(exact_match("", left, right))
        self.assertFalse(exact_match('x = "a', ' b"', 'b"'))
        self.assertFalse(exact_match("x = ", '"a b', '"ab'))

    def test_es_independent_of_em(self):
        self.assertAlmostEqual(edit_similarity("abc", "ab"), 200 / 3)
        self.assertEqual(edit_similarity("", ""), 100)
        self.assertEqual(edit_similarity("", "a"), 0)
        parser = Parser(Language(tree_sitter_python.language()))
        row, label = process_examples("python", parser, dict(
            prefix="", pred="x=1\n", ground_truth="x = 1\n", task_id="r/1", time=0))
        self.assertEqual(label, 1)
        self.assertEqual(edit_similarity(row["pred"], row["target"]), 60)


class RoutingTest(unittest.TestCase):
    def test_skipped_draft_and_cloud_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "result/demo"
            out.mkdir(parents=True)
            (out / "skip_task_id.jsonl").write_text('["skip"]')
            (out / "prediction_truncated.jsonl").write_text(
                '{"task_id":"keep","pred":"b"}\n{"task_id":"skip","pred":"a"}\n')
            items = [SimpleNamespace(task_id=k) for k in ("skip", "keep")]
            attach_drafts(folder, "demo", items)
            self.assertEqual([x.small_pred for x in items], ["", "b"])

        def results(path, name):
            local = path == "local"
            return ({k: {"time": 0.1, "es": 100 if local else 0}
                     for k in ("skip", "keep")}, {"skip", "keep"} if local else set())

        output = io.StringIO()
        with patch.multiple(filter_result, bn_names=["demo"], preprocessed_names=["demo"],
                            local_task_id={"demo": {"keep"}}, load_predictions=results), \
                patch("builtins.open", return_value=io.BytesIO(pickle.dumps(items))), \
                redirect_stdout(output):
            rows = filter_result.evaluate("local", "cloud", "baseline")
        for expected in ("mccom:0.25", "mccom:0.5", "mccom:50.0", "mccom:1 | local_task:1"):
            self.assertIn(expected, output.getvalue())

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "summary.csv"
            filter_result.save_summary(rows, path)
            with path.open(newline="", encoding="utf-8") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [{
                    "dataset": "demo", "large_time_s": "0.3", "mccom_time_s": "0.25",
                    "large_em": "0.0", "mccom_em": "0.5", "large_es": "0.0",
                    "mccom_es": "50.0", "large_cloud_calls": "2",
                    "mccom_cloud_calls": "1", "local_task": "1",
                }])


class FakeModel:
    device = "cpu"

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def __call__(self, inputs, use_cache, past_key_values=None):
        offset = 0 if past_key_values is None else past_key_values[0][0].size(2)
        end = offset + inputs.size(1)
        logits = torch.tensor([[1-p, p] for p in self.probabilities[offset:end]]).log()
        layer = torch.zeros(1, 1, end, 1)
        return SimpleNamespace(logits=logits.unsqueeze(0), past_key_values=((layer, layer),))


class DecoderTest(unittest.TestCase):
    def decoder(self, draft, probabilities, static=True):
        tok = SimpleNamespace(vocab={}, eos_token_id=9, decode=lambda t, **kw: str(list(t)))
        obj = FirstSPDecoding(FakeModel(probabilities), "qwen", tok, 3, "cpu", None,
                              static_routing=static)
        obj.set_task("repoeval_line")
        obj.prepare_input = lambda *args: torch.tensor([[7]])
        obj.prepare_draft_tokens = lambda _: draft
        text = obj.generate(task_id="t", path="a", flag="verified" if draft else None,
                            small_output="draft")
        return text, obj

    def test_confidence_after_mismatch(self):
        for draft in ([], [0, 0], [1, 0], [1, 1], [1, 1, 1]):
            text, obj = self.decoder(draft, [.99, .6, .6, .95])
            self.assertAlmostEqual(obj.confidence["t"], .73, places=6)
            self.assertEqual(obj.skip_task_id, ["t"])
            self.assertEqual(text, "")
            self.assertEqual(self.decoder(draft, [.95]*4)[0], "[1, 1, 1]")
        self.assertEqual(self.decoder([], [.6]*3, static=False)[0], "[1, 1, 1]")

    def test_short_completion(self):
        tok = SimpleNamespace(vocab={}, eos_token_id=1, decode=lambda *a, **kw: "")
        obj = FirstSPDecoding(FakeModel([.6]), "qwen", tok, 3, "cpu", None, static_routing=True)
        obj.set_task("repoeval_line")
        obj.prepare_input = lambda *a: torch.tensor([[7]])
        obj.generate(task_id="short", path="a")
        self.assertEqual(obj.skip_task_id, ["short"])
        self.assertAlmostEqual(obj.confidence["short"], .6, places=6)

    def test_without_sp_uses_actual_input_length(self):
        def generate(inputs, **options):
            self.assertEqual(options["stopping_criteria"][0].input_ids_len, inputs.size(1))
            return inputs
        model = SimpleNamespace(device="cpu", generate=generate)
        tok = SimpleNamespace(vocab={}, pad_token_id=0, eos_token_id=9, decode=lambda *a, **k: "")
        obj = SPDecoding(model, "qwen", tok, 3, "cpu", None, without_sp=True)
        obj.prepare_input = lambda *a: torch.ones((1, 2 + (len(a[5]) if len(a)>5 else 0)))
        obj.prepare_draft_tokens = lambda s: torch.zeros(len(s))
        obj.generate(task_id="t", path="a", flag=None, small_output="draft", prompt="")
