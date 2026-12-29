"""Fit official two-pass BoundlessBPE to the exact plain BBPE source manifest.

Run training/.venv/bin/python -m training.boundless_train --work <scratch dir>.
No raw documents or intermediate checkpoints are needed for later encoding.
"""
import argparse
import hashlib
import json
from pathlib import Path

from boundlessbpe import FastBpeTrainer, FastBoundlessBpeTrainer, FastTokenizer, GPT2_REGEX

from .plain_bbpe import DATA, ROOT, TAGS, VOCAB, documents, exclusions

DEST = Path('preprocessed/boundless_2b')


def corpus(work, manifest):
    out = work/'corpus.jsonl'
    if not out.exists():
        exc = exclusions()
        with out.with_suffix('.part').open('w') as f:
            for name, expected in manifest.items():
                keys = []
                for text, digest, val in documents(DATA/name, exc, 1):
                    if not val:
                        keys.append(digest.hex())
                        f.write(json.dumps({'text': text}, ensure_ascii=False)+'\n')
                assert keys == expected
        out.with_suffix('.part').replace(out)
    with out.open() as f:
        for hashes in manifest.values():
            for key in hashes:
                assert hashlib.sha256(json.loads(next(f))['text'].encode()).hexdigest() == key
        assert not f.readline()
    return out


def main(work):
    work.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(exist_ok=True)
    path = DEST/'boundless.model'
    if path.exists():
        raise FileExistsError(path)
    source = (ROOT/'vocab_files.json').read_bytes()
    manifest = json.loads(source)
    docs = sum(map(len, manifest.values()))
    filename = str(corpus(work, manifest))
    params = dict(filepath=filename, num_lines=docs, max_bytes=10_000_000_000,
                  recalc=8192, checkpoint_iterations=65536, verbose=False, progress_interval=1024)
    print('Verified training files', docs, flush=True)
    first = FastBpeTrainer(main_regex=GPT2_REGEX)
    first.train(tau=1.1, outprefix=str(work/'first'), vocab_size=VOCAB-len(TAGS),
                blowup=False, **params)
    first.save(str(work/'words'))
    del first
    second = FastBoundlessBpeTrainer(main_regex=GPT2_REGEX)
    second.train(outprefix=str(work/'second'), word_model_file=str(work/'words.model'), **params)
    second.register_special_tokens(TAGS)
    second.save(str(work/'boundless'))
    tok = FastTokenizer()
    tok.load(str(work/'boundless.model'))
    assert tok.get_vocab_size() == VOCAB and tok.get_vocab_size(False) == VOCAB-len(TAGS)
    for text in ['    for i in range(10):\n', '中文 = "🌍"\r\n', 'a_b +=  2\t']:
        assert tok.decode(tok.encode_ordinary(text)) == text
    (DEST/'vocab_files.json').write_bytes(source)
    (work/'boundless.model').replace(path)
    print('Saved', path, tok.get_vocab_size())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    main(parser.parse_args().work)
