"""Keep the native BoundlessBPE segmentation and map specials to SLM IDs 0..10."""
from pathlib import Path
from types import SimpleNamespace

from boundlessbpe import FastTokenizer

from .plain_bbpe import TAGS, VOCAB

ROOT = Path('preprocessed/boundless_2b')


class BoundlessCodec:
    def __init__(self, path):
        self.native = FastTokenizer()
        self.native.load(str(path))
        assert self.native.get_vocab_size() == VOCAB
        assert self.native.get_vocab_size(False) == VOCAB - len(TAGS)
        assert all(self.native.decode([VOCAB-len(TAGS)+i]) == tag for i, tag in enumerate(TAGS))

    def encode(self, text):
        ids = self.native.encode_ordinary(text)
        if self.native.decode_bytes(ids) != text.encode():
            raise ValueError('Native BoundlessBPE failed lossless round trip')
        return SimpleNamespace(ids=[i+len(TAGS) for i in ids])

    def encode_batch(self, texts):
        return [self.encode(text) for text in texts]

    def decode(self, ids):
        return self.native.decode([(int(i)-len(TAGS)) % VOCAB for i in ids])
