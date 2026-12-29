"""Build independent, restartable uint16 shards for the full-loss BBPE experiment."""
import argparse
import hashlib
import json
import random
import warnings
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tokenizers import Tokenizer

from .plain_bbpe import DATA, ROOT, SEED, documents, exclusions
from .prepare import LIMIT, COMMENT_START, spans

BUDGET = 2_000_000_000
WINDOW = 6000  # Unicode characters, shared across tokenizer variants


def samples(text, digest, tok):
    # Select windows and cursor offsets BEFORE tokenization for paired comparisons.
    rng = random.Random(digest + bytes([SEED]))
    pools = spans(text)
    for lo in range(0, len(text), WINDOW):
        hi = min(lo + WINDOW, len(text))
        draw = rng.random()
        if draw >= .9:
            ids = tok.encode(text[lo:hi]).ids[:LIMIT - 1]
            if ids:
                yield 2, ids + [2]
            continue
        mode = int(draw >= .45)
        pool = pools[mode]
        candidates = [p for p in pool[bisect_left(pool, (lo,)):bisect_left(pool, (hi,))] if p[1] <= hi]
        if not candidates:
            continue
        i, j = rng.choices(candidates, weights=[2 + text[a:b].count('\n') for a,b in candidates])[0]
        if rng.random() >= .2:
            i = rng.randint(i, max(i, i + len(text[i:j].rstrip()) - 5))
        if not text[i:j].strip() or text[i:j].lstrip().startswith(COMMENT_START):
            continue
        left, mid, right = [e.ids for e in tok.encode_batch([text[lo:i], text[i:j], text[j:hi]])]
        available = LIMIT - 4 - len(mid)
        n = min(len(left), max(available // 2, available - len(right)))
        left = left[len(left)-n:]
        right = right[:available-n]
        while left and tok.decode(left[:4]).startswith('�'):
            left = left[1:]
        while right and tok.decode(right[-4:]).endswith('�'):
            right.pop()
        yield mode, [6, *right, 5, *left, 7, *mid, 2]


def build(job):
    path, folder, groups, sha = job
    stem = folder / path.stem
    index = stem.with_suffix('.npz')
    blob = stem.with_suffix('.bin')
    if index.exists():
        with np.load(index) as data:
            assert str(data['sha']) == sha and int(data['groups']) == groups
            assert blob.stat().st_size == int(data['sizes'].sum()) * 2
            return int(data['sizes'].sum()) - len(data['sizes'])
    sizes, kinds = [], []
    with stem.with_suffix('.part').open('wb') as out:
        for text, key, val in documents(path, excluded, groups):
            if val:
                continue
            for kind, ids in samples(text, key, tokenizer):
                assert 1 < len(ids) <= LIMIT and ids[-1] == 2
                out.write(np.asarray(ids, dtype='<u2').tobytes())
                sizes.append(len(ids))
                kinds.append(kind)
    stem.with_suffix('.part').replace(blob)
    with stem.with_suffix('.part').open('wb') as out:
        np.savez(out, sizes=np.array(sizes, dtype=np.uint16), kinds=np.array(kinds, dtype=np.uint8),
                 sha=sha, groups=groups)
    stem.with_suffix('.part').replace(index)
    return sum(sizes) - len(sizes)


def initialize(model):
    global excluded, tokenizer
    warnings.filterwarnings('ignore', category=SyntaxWarning)
    excluded = exclusions()
    if model.suffix == '.model':
        from .boundless_codec import BoundlessCodec
        tokenizer = BoundlessCodec(model)
    else:
        tokenizer = Tokenizer.from_file(str(model))


def paths(boundless):
    if boundless:
        from .boundless_codec import ROOT as folder
        return folder, folder/'boundless.model'
    return ROOT, ROOT/'tokenizer.json'


def prepare(preview, workers, boundless=False):
    root, model = paths(boundless)
    folder = root / ('preview' if preview else 'train')
    folder.mkdir(exist_ok=True)
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    files = sorted(DATA.glob('*.parquet'))
    assert len(files) == 144
    random.Random(SEED).shuffle(files)
    if preview:
        files = files[:6]
    groups = 1 if preview else 18
    jobs = [(f, folder, groups, sha) for f in files]
    total = 0
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(model,)) as pool:
        for i, count in enumerate(pool.map(build, jobs), 1):
            total += count
            print(i, '/', len(files), 'targets', total, flush=True)
    assert preview or total >= BUDGET
    (folder/'manifest.json').write_text(json.dumps(dict(sha=sha, targets=total,
        files=[p.stem for p in files], preview=preview, groups=groups)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--boundless', action='store_true')
    args = parser.parse_args()
    prepare(args.preview, args.workers, args.boundless)
