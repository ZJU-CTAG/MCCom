"""Build variable-length SPM completion examples with the original and extended BPE.

Run from the repository root with training/.venv/bin/python -m training.prepare.
A positive --rows-per-shard produces a review subset, not a production dataset.
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import random
import tempfile
import tokenize
import warnings
import zipfile
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .codec import Codec, RULES

DATA = Path('/data1/hanzhenlu/dataset/the-stack-dedup/data/python')
LIMIT = 2048
DROPOUT = 0.1
SEED = 42
KINDS = ('line', 'statement', 'prefix_only')
FORMAT = 'spm_middle_v1'
COMMENT_START = ('#', "'" * 3, '"' * 3)


def middle_labels(ids):
    """Mask the entire SPM prompt. The model shifts labels internally."""
    if not ids or ids[0] != 6 or ids[-1] != 2 or ids.count(7) != 1:
        raise ValueError('Expected an SPM example ending in EOS')
    start = ids.index(7) + 1
    if 5 not in ids[:start] or start >= len(ids) - 1:
        raise ValueError('Missing prefix marker or empty completion')
    return [-100] * start + ids[start:]


def spans(text):
    """Return physical lines and logical statements with character offsets.

    No standalone comments or docstrings. Keep trailing comments in suffix.
    A partial final statement from invalid Python is never used as a target.
    """
    if '\x00' in text:
        return [], []
    lines = text.split('\n')
    offsets = np.cumsum([0] + [len(s) + 1 for s in lines]).tolist()
    physical, logical = [], []
    first = None
    comments = {}
    used = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            typ, value, (line, col), (end, _), _ = token
            if typ == tokenize.COMMENT:
                comments[line] = col
            elif typ not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                             tokenize.DEDENT, tokenize.ENDMARKER):
                if first is None:
                    first = line
                    skip = typ == tokenize.STRING
                if typ != tokenize.STRING or line == end:
                    used.add(line)
            if typ != tokenize.NEWLINE or first is None:
                continue
            if not skip:
                def bounds(i, j):
                    stop = offsets[j - 1] + comments[j] if j in comments else min(offsets[j], len(text))
                    return offsets[i - 1], stop

                if not any(i in comments for i in range(first, line)):
                    logical.append(bounds(first, line))
                physical.extend(bounds(i, i) for i in range(first, line + 1) if i in used)
            first = None
    except SystemError as exc:
        # CPython 3.12 can wrap a source syntax error in TokenInfo._make.
        if not isinstance(exc.__cause__, SyntaxError):
            raise
        return [], []
    except (tokenize.TokenError, SyntaxError):
        pass
    return tuple([(i, j) for i, j in candidates if j - i < 400 and len(text[i:j].strip()) > 10
                  and not text[i:j].lstrip().startswith(COMMENT_START)]
                 for candidates in (physical, logical))


def make_fim(text, candidates, codec, rng, ids, starts, ends, *, prefix_only=False):
    weights = [1 + len(text[i:j].splitlines()) for i, j in candidates]
    i, j = rng.choices(candidates, weights=weights)[0]
    if rng.random() >= .2:
        last = i + len(text[i:j].rstrip()) - 5
        i = rng.randint(i, max(i, last))
    if not text[i:j].strip() or text[i:j].lstrip().startswith(COMMENT_START):
        return None
    middle = codec.encode(text[i:j])
    if not middle or len(middle) > LIMIT - 4 or codec.decode(middle).lstrip().startswith(COMMENT_START):
        return None
    # Re-encode only the fragments of tokens straddling the cursor boundaries.
    # The surrounding tokens keep the same dropout segmentation as the source.
    a = bisect_right(ends, i)
    b = bisect_left(starts, j)
    left = ids[max(0, a - LIMIT):a] + codec.encode(text[starts[a]:i])
    right = [] if prefix_only else codec.encode(text[j:ends[b - 1]]) + ids[b:b + LIMIT]
    budget = LIMIT - 4 - len(middle)
    n = min(len(left), max(budget // 2, budget - len(right)))
    m = min(len(right), budget - n)
    # Avoid cutting through a UTF-8 character at either outside edge.
    left = left[len(left) - n:]
    right = right[:m]
    while left and codec.decode(left[:4]).startswith('�'):
        left = left[1:]
    while right and codec.decode(right[-4:]).endswith('�'):
        right.pop()
    return [6, *right, 5, *left, 7, *middle, 2]


def examples(text, codec, rng):
    """One task per window. The 45/45/10 probabilities precede eligibility filtering."""
    physical, logical = spans(text)
    if not physical or not logical:
        return
    ids, offsets = codec.encode_with_offsets(text)
    if not ids:
        return
    starts, ends = zip(*offsets)
    # A target cannot cross a window edge. The last window overlaps its
    # predecessor instead of throwing away the short tail of a long file.
    width = LIMIT - 4
    for stop in range(width, len(ids) + width, width):
        end = min(stop, len(ids))
        start = max(0, end - width)
        lo, hi = starts[start], ends[end - 1]
        choices = [[(i, j) for i, j in pool[bisect_left(pool, (lo,)):bisect_left(pool, (hi,))]
                    if j <= hi] for pool in (physical, logical)]
        if not all(choices):
            continue
        draw = rng.random()
        mode = 0 if draw < .45 else 1 if draw < .9 else 2
        # Prefix-only completion keeps a supervised target even without right context.
        pool = choices[rng.randrange(2)] if mode == 2 else choices[mode]
        example = make_fim(text, pool, codec, rng, ids, starts, ends, prefix_only=mode == 2)
        if example:
            yield mode, example


def initialize(rules):
    global codecs, repos, held, special_text
    warnings.filterwarnings('ignore', message='invalid escape sequence', category=SyntaxWarning)
    codecs = [Codec(rules, dropout=DROPOUT), Codec(rules)]
    special_text = tuple(codecs[0].base.id_to_token(i) for i in codecs[0].special)
    repos = {x.lower().replace('--', '/').split('/')[-1]
             for x in pq.read_table('data/corpus/files.parquet', columns=['repo_id'])[0].to_pylist()}
    held = {hashlib.sha256(x.encode()).digest()
            for x in pq.read_table('data/corpus/contents.parquet', columns=['text'])[0].to_pylist()}


def prepare(job):
    path, dest, count = job
    # Publish the index last so an interrupted write is never a finished pair.
    with tempfile.TemporaryDirectory(dir=WORK, prefix=path.stem) as tmp:
        stats = write_shard(path, Path(tmp), count)
        (dest / path.with_suffix('.npz').name).unlink(missing_ok=True)
        for suffix in ('.bin', '.npz'):
            name = path.stem + suffix
            (Path(tmp) / name).replace(dest / name)
    return stats


def write_shard(path, dest, count):
    target = dest / path.stem
    lengths, kinds, splits = [], [], []
    rng = random.Random(f'{SEED}/{path.name}')
    shard = pq.ParquetFile(path)
    rows = skipped_null = 0
    with target.with_suffix('.bin').open('wb') as stream:
        for batch in shard.iter_batches(256, columns=['content', 'max_stars_repo_name']):
            for text, repo in zip(batch[0].to_pylist(), batch[1].to_pylist()):
                if not text or (repo or '').lower().split('/')[-1] in repos:
                    continue
                if '\x00' in text:
                    skipped_null += 1
                    continue
                digest = hashlib.sha256(text.encode()).digest()
                if digest in held or any(tag in text for tag in special_text):
                    continue
                val = int.from_bytes(digest[:8], 'big') % 1000 == 0
                for mode, ids in examples(text, codecs[val], rng):
                    if any(i in codecs[val].special for i in ids[:-1] if i not in (5, 6, 7)):
                        continue
                    if [i for i in ids if i in (5, 6, 7)] != [6, 5, 7]:
                        continue
                    assert 1 < len(ids) <= LIMIT and ids[-1] == 2 and max(ids) < 16256
                    stream.write(np.asarray(ids, dtype='<u2').tobytes())
                    lengths.append(len(ids))
                    kinds.append(mode)
                    splits.append(val)
                rows += 1
                if count and rows >= count:
                    break
            if count and rows >= count:
                break
    np.savez(target.with_suffix('.npz'), lengths=np.array(lengths, dtype=np.uint16),
             kinds=np.array(kinds, dtype=np.uint8), validation=np.array(splits, dtype=bool))
    return path.name, len(lengths), sum(lengths), f'skipped_null={skipped_null}'


WORK = Path(__file__).resolve().parents[1] / 'temp'


def complete(target):
    """Verify paired cache files, including legacy caches without a done marker."""
    blob = target.with_suffix('.bin')
    try:
        with target.with_suffix('.npz').open('rb') as stream, np.load(stream, allow_pickle=False) as index:
            lengths, kinds, val = (index[k] for k in ('lengths', 'kinds', 'validation'))
    except (FileNotFoundError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        return False
    if (lengths.ndim != 1 or lengths.shape != kinds.shape or lengths.shape != val.shape
            or lengths.dtype != np.uint16 or kinds.dtype != np.uint8 or val.dtype != bool
            or np.any(lengths < 5) or np.any(lengths > LIMIT) or np.any(kinds >= len(KINDS))):
        return False
    if not blob.is_file() or blob.stat().st_size != 2 * int(lengths.sum()):
        return False
    if not len(lengths):
        return True
    ids = np.memmap(blob, dtype='<u2', mode='r')
    ends = lengths.cumsum(dtype=np.int64)
    starts = ends - lengths
    return bool(np.all(ids[starts] == 6) and np.all(ids[ends - 1] == 2)
                and np.all(ids[starts[kinds == 2] + 1] == 5))


def publish_json(path, data):
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, sort_keys=True))
        staged.replace(path)


def pending_shards(folder, paths, config, adopt=False):
    plan = folder / 'preparation.json'
    existing = {p.stem for ext in ('*.bin', '*.npz') for p in folder.glob(ext)}
    if existing - {p.stem for p in paths}:
        raise ValueError('Unexpected shard names in output folder')
    if plan.exists():
        if json.loads(plan.read_text()) != config:
            raise ValueError('Cache settings differ. Use a new output directory.')
    elif existing and not adopt:
        raise ValueError('Unversioned cache. Verify its origin before using --adopt-legacy.')
    missing = [p for p in paths if not complete(folder / p.stem)]
    if not plan.exists():
        publish_json(plan, config)
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rules', type=Path, default=RULES)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--rows-per-shard', type=int, default=0)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true', help='Reuse validated matching shards')
    parser.add_argument('--check-only', action='store_true', help='Validate and register the cache without processing rows')
    parser.add_argument('--adopt-legacy', action='store_true', help='Trust the settings of an interrupted pre-manifest run')
    args = parser.parse_args()
    if args.rows_per_shard < 0:
        parser.error('--rows-per-shard must be nonnegative')
    manifest = args.rules.with_name('corpus.csv')
    with manifest.open() as f:
        paths = [DATA / r['name'] for r in csv.DictReader(f)]
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error('Empty or duplicate shard manifest')
    config = dict(format=FORMAT, rules_digest=hashlib.sha256(args.rules.read_bytes()).hexdigest(),
                  manifest_digest=hashlib.sha256(manifest.read_bytes()).hexdigest(), dropout=DROPOUT,
                  rows_per_shard=args.rows_per_shard, shards=len(paths), seed=SEED, limit=LIMIT)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    WORK.mkdir(exist_ok=True)
    with (args.output / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = pending_shards(args.output, paths, config, args.adopt_legacy)
        done = len(paths) - len(pending)
        print(f'Validated {done}/{len(paths)} shards, pending {len(pending)}', flush=True)
        if args.check_only:
            return
        metadata = args.output / 'metadata.json'
        if pending:
            metadata.unlink(missing_ok=True)
            with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.rules,)) as pool:
                futures = [pool.submit(prepare, (p, args.output, args.rows_per_shard)) for p in pending]
                for future in as_completed(futures):
                    result = future.result()
                    if not complete(args.output / Path(result[0]).stem):
                        raise ValueError(f'Incomplete output: {result[0]}')
                    done += 1
                    print(f'[{done}/{len(paths)}]', *result, flush=True)
        publish_json(metadata, config)


if __name__ == '__main__':
    main()
