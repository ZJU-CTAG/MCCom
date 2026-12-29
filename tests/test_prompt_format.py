import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from utils.decoding_strategy import Decoding
from utils.util import CodeBlock, encode_cross_file_context


class PromptFormatTest(unittest.TestCase):
    def test_each_block_gets_its_own_newline(self):
        blocks = [CodeBlock("a.py", "a\n"), CodeBlock("b.py", "b")]
        for model, sep in (("qwen", "<|file_sep|>"), ("deepseek", "#")):
            with self.subTest(model=model):
                tokenizer = Mock(return_value={"input_ids": [1, 2], "attention_mask": [1, 1]})
                result = encode_cross_file_context(blocks, tokenizer, 1, SimpleNamespace(model_type=model))
                tokenizer.assert_called_once_with(
                    f"{sep}a.py\na\n\n{sep}b.py\nb\n", add_special_tokens=False
                )
                self.assertEqual(result, {"input_ids": [1], "attention_mask": [1]})

    def test_qwen_repository_and_target_boundaries(self):
        tokenizer = Mock(vocab={}, return_value=SimpleNamespace(input_ids=torch.tensor([[1]])))
        decoder = Decoding(None, "qwen", tokenizer, 8, "cpu", None)
        for related in ("", "<|file_sep|>utils.py\nx = 1\n"):
            with self.subTest(related=related):
                decoder.prepare_input(related, "left", "right", "demo", "main.py", "draft")
                tokenizer.assert_called_with(
                    f"<|repo_name|>demo\n{related}<|file_sep|>main.py\n"
                    "<|fim_prefix|>left<|fim_suffix|>right<|fim_middle|>draft",
                    return_tensors="pt",
                )
