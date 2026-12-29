"""Check native segmentation, special IDs, model input and checkpoint reload on CPU."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .plain_bbpe import TAGS, VOCAB
from .pretrain import Packs, STEP, setup, architecture, GatedLlamaForCausalLM, get_model_processor, get_template


@unittest.skipUnless(importlib.util.find_spec('boundlessbpe') and
                     Path('preprocessed/boundless_2b/boundless.model').exists(), 'train BoundlessBPE first')
class TestBoundless(unittest.TestCase):
    @torch.no_grad()
    def test_checkpoint(self):
        from .boundless_codec import ROOT, BoundlessCodec
        setup(True)
        native = BoundlessCodec(ROOT/'boundless.model')
        _, tok = get_model_processor(str(ROOT/'processor'), model_type='llama',
                                     load_model=False, download_model=False, torch_dtype=torch.float32)
        template = get_template(tok, template_type='llama', use_chat_template=False,
                                max_length=2048, loss_scale='default')
        template.set_mode('train')
        self.assertEqual(len(tok), VOCAB)
        self.assertEqual(tok.encode(''.join(TAGS), add_special_tokens=False), list(range(len(TAGS))))
        parts = ['\n    return 变量\r\n', 'for i in range(', 'len(xs)):', '']
        text = ''.join(tag+part for tag,part in zip(['<SUFFIX>', '<PREFIX>', '<MIDDLE>', '<EOS>'], parts))
        ids = [i for marker,part in zip([6,5,7,2], parts) for i in [marker, *native.encode(part).ids]]
        self.assertEqual(tok.encode(text, add_special_tokens=False), ids)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(native.decode(ids), text)
        cfg = architecture()
        cfg._attn_implementation = 'sdpa'
        model = GatedLlamaForCausalLM(cfg).eval()
        x = torch.tensor([ids])
        self.assertTrue(torch.isfinite(model(x, labels=x).loss))
        Path('temp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir='temp') as d:
            tok.save_pretrained(d)
            loaded = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
            self.assertEqual(loaded.encode(text, add_special_tokens=False), ids)
            self.assertEqual(loaded.decode(ids), text)

    @unittest.skipUnless(Path('preprocessed/boundless_2b/preview/manifest.json').exists(), 'prepare preview')
    def test_packed_labels(self):
        data = Packs(True, 16384, 5*STEP, True)
        self.assertEqual(sum(int((batch['labels'] != -100).sum()) for batch in data), 5*STEP)
