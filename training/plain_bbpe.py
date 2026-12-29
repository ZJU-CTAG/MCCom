"""Train a fresh byte vocabulary on a repeatable sample of all Python shards."""
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .prepare import DATA, SEED

ROOT = Path('preprocessed/plain_2b')
TAGS = ['<UNK>', '<BOS>', '<EOS>', '<PAD>', '<MASK>', '<PREFIX>', '<SUFFIX>',
        '<MIDDLE>', '<|eot_id|>', '<RETRIEVAL_START>', '<RETRIEVAL_END>']
VOCAB = 16256


def exclusions():
    names = pq.read_table('data/corpus/files.parquet', columns=['repo_id'])[0].unique()
    repos = {x.lower().replace('--', '/').split('/')[-1] for x in names.to_pylist()}
    for folder in Path('data/repoeval').glob('*_level'):
        for path in folder.glob('*.parquet'):
            for name in pq.read_table(path, columns=['repo_id'])[0].unique().to_pylist():
                repos.add(name.replace('--', '/').split('/')[-1].lower())
                repos.add(name.partition('_')[2].lower())
    held = {hashlib.sha256(x.encode()).digest()
            for x in pq.read_table('data/corpus/contents.parquet', columns=['text'])[0].to_pylist()}
    return repos, held


def documents(path, excluded, groups):
    repos, held = excluded
    source = pq.ParquetFile(path)
    order = list(range(source.num_row_groups))
    random.Random(f'{SEED}/{path.name}').shuffle(order)
    for batch in source.iter_batches(256, row_groups=order[:groups],
                                     columns=['content', 'max_stars_repo_name']):
        for text, repo in zip(batch[0].to_pylist(), batch[1].to_pylist()):
            if not text or '\x00' in text or (repo or '').lower().split('/')[-1] in repos:
                continue
            digest = hashlib.sha256(text.encode()).digest()
            if digest in held or any(tag in text for tag in TAGS):
                continue
            yield text, digest, int.from_bytes(digest[:8], 'big') % 1000 == 0


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/'tokenizer.json').exists():
        raise FileExistsError('Keep the existing tokenizer and its associated dataset together')
    files = sorted(DATA.glob('*.parquet'))
    assert len(files) == 144
    excluded = exclusions()
    stats = {}

    def sample():
        for path in files:
            hashes = []
            for text, key, val in documents(path, excluded, 1):
                if not val:
                    hashes.append(key.hex())
                    yield text
            stats[path.name] = hashes
            if len(stats) % 24 == 0:
                print('sampled', len(stats), flush=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=TAGS, show_progress=False)
    tokenizer.train_from_iterator(sample(), trainer)
    assert tokenizer.get_vocab_size() == VOCAB
    assert [tokenizer.token_to_id(t) for t in TAGS] == list(range(len(TAGS)))
    for s in ['    for i in range(10):\n', '变量 = "α"\r\n', 'a_b +=  2\t']:
        assert tokenizer.decode(tokenizer.encode(s).ids) == s
    (ROOT/'vocab_files.json').write_text(json.dumps(stats))
    tokenizer.save(str(ROOT/'tokenizer.json'))
    print('trained', tokenizer.get_vocab_size(), 'documents', sum(map(len, stats.values())))


if __name__ == '__main__':
    main()
