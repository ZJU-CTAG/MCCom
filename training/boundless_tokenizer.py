"""Transformers adapter for an official two-pass .model (not a flattened BPE)."""
import shutil
from pathlib import Path

from boundlessbpe import FastTokenizer
from transformers.tokenization_python import PythonBackend


class BoundlessTokenizer(PythonBackend):
    vocab_files_names = {'vocab_file': 'boundless.model'}
    model_input_names = ['input_ids', 'attention_mask']

    def __init__(self, vocab_file, **kwargs):
        self.vocab_file = str(vocab_file)
        self.native = FastTokenizer()
        self.native.load(self.vocab_file)
        size = self.native.get_vocab_size()
        normal = self.native.get_vocab_size(False)
        self.offset = size - normal
        # Hex names are reversible even for partial UTF-8 characters.
        self.symbols = [self.native.decode([i]) for i in range(normal, size)]
        self.symbols.extend(self.native.decode_bytes([i]).hex() for i in range(normal))
        self.ids = {s: i for i, s in enumerate(self.symbols)}
        assert len(self.ids) == size and self.offset == 11
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return len(self.symbols)

    def get_vocab(self):
        return {**self.ids, **self.added_tokens_encoder}

    def _tokenize(self, text, **kwargs):
        return [self.symbols[i+self.offset] for i in self.native.encode_ordinary(text)]

    def _convert_token_to_id(self, token):
        return self.ids.get(token, 0)

    def _convert_id_to_token(self, index):
        return self.symbols[index]

    def convert_tokens_to_string(self, tokens):
        return self.native.decode([(self.ids[t]-self.offset) % self.vocab_size for t in tokens])

    def save_vocabulary(self, save_directory, filename_prefix=None):
        dest = Path(save_directory)/((filename_prefix+'-' if filename_prefix else '')+'boundless.model')
        if dest.resolve() != Path(self.vocab_file).resolve():
            shutil.copyfile(self.vocab_file, dest)
        return (str(dest),)


BoundlessTokenizer.register_for_auto_class('AutoTokenizer')
