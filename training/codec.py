"""Two-stage byte BPE for SLM. Model checkpoints retain the original ID mapping."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, models

MODEL = Path('/data1/hanzhenlu/model/private/SLM_bf16')
RULES = Path(__file__).resolve().parents[1] / 'results/stack_python_full/merges.json'


class Codec:
    def __init__(self, rules=RULES, model=MODEL, dropout=0.0):
        self.rules = Path(rules)
        meta = json.loads(self.rules.read_text())
        path = Path(model) / 'tokenizer.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
            raise ValueError('Merge table does not match the base tokenizer')
        self.base = Tokenizer.from_file(str(path))
        self.base.model.dropout = dropout or None
        self.size = meta['base_size']
        assert self.size == self.base.get_vocab_size() == 16003
        self.special = set(self.base.get_added_tokens_decoder())
        assert [self.base.token_to_id(s) for s in ('<EOS>', '<PREFIX>', '<SUFFIX>', '<MIDDLE>')] == [2, 5, 6, 7]
        # Map each original ID to one Unicode scalar. No second pre-tokenization.
        symbols = [chr(i + 0x4000) for i in range(self.size)]
        self.expansions = [[i] for i in range(self.size)]
        pairs = []
        for left, right in meta['merges']:
            pairs.append((symbols[left], symbols[right]))
            symbols.append(symbols[left] + symbols[right])
            ids = self.expansions[left] + self.expansions[right]
            assert not self.special.intersection(ids)
            self.expansions.append(ids)
        vocab = {s: i for i, s in enumerate(symbols)}
        assert len(vocab) == len(symbols) == 16256
        self.overlay = Tokenizer(models.BPE(vocab, pairs, dropout=dropout or None))

    def encode(self, text):
        old = self.base.encode(text, add_special_tokens=False).ids
        return self.overlay.encode(''.join(chr(i + 0x4000) for i in old),
                                   add_special_tokens=False).ids

    def encode_with_offsets(self, text):
        """Return the source character interval of each merged ID."""
        old = self.base.encode(text, add_special_tokens=False)
        merged = self.overlay.encode(''.join(chr(i + 0x4000) for i in old.ids),
                                     add_special_tokens=False)
        offsets = old.offsets
        return merged.ids, [(offsets[i][0], offsets[j - 1][1]) for i, j in merged.offsets]

    def decode(self, ids):
        old = [i for j in ids for i in self.expansions[j]]
        return self.base.decode(old, skip_special_tokens=False)
