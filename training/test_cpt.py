"""Run with training/.venv/bin/python -m unittest training.test_cpt."""
import csv
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .codec import Codec, RULES
from .prepare import COMMENT_START, LIMIT, WORK, pending_shards, examples, middle_labels, spans


class DataTests(unittest.TestCase):
    def test_invalid_source(self):
        self.assertEqual(spans('valid_statement = 123\ninvalid\x00source'), ([], []))
        wrapped = SystemError('tokenizer error')
        wrapped.__cause__ = SyntaxError('bad source')
        with patch('tokenize.generate_tokens', side_effect=wrapped):
            self.assertEqual(spans('example = 123'), ([], []))
        with patch('tokenize.generate_tokens', side_effect=SystemError('unexpected')):
            with self.assertRaises(SystemError):
                spans('example = 123')

    def test_resume_preprocessing(self):
        WORK.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder = Path(tmp)
            paths = [Path('part.parquet')]
            config = {'seed': 42}
            blob = folder / 'part.bin'
            index = folder / 'part.npz'
            blob.write_bytes(b'partial')
            with self.assertRaisesRegex(ValueError, 'Unversioned'):
                pending_shards(folder, paths, config)
            self.assertEqual(pending_shards(folder, paths, config, adopt=True), paths)
            np.savez(index, lengths=np.array([5], dtype=np.uint16),
                     kinds=np.array([2], dtype=np.uint8), validation=np.array([False]))
            self.assertEqual(pending_shards(folder, paths, config), paths)
            np.array([6, 5, 7, 42, 2], dtype='<u2').tofile(blob)
            self.assertEqual(pending_shards(folder, paths, config), [])
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                pending_shards(folder, paths, {'seed': 43})
            index.write_bytes(index.read_bytes()[:12])
            self.assertEqual(pending_shards(folder, paths, config), paths)

    def test_middle_labels(self):
        self.assertEqual(middle_labels([6, 25, 5, 13, 7, 16003, 17, 2]),
                         [-100] * 5 + [16003, 17, 2])
        self.assertEqual(middle_labels([6, 5, 13, 7, 42, 2]), [-100] * 4 + [42, 2])
        for bad in ([24, 25, 2], [6, 5, 7, 2], [6, 5, 7, 7, 2]):
            with self.assertRaises(ValueError):
                middle_labels(bad)

    def test_logical_statement(self):
        source = ('# a standalone comment\n'
                  '"""a standalone docstring"""\n'
                  'result = compute(\n'
                  '    first_argument,\n'
                  '    second_argument,\n'
                  ')\n'
                  'print(result)  # keep in suffix\n')
        lines, statements = spans(source)
        self.assertTrue(all(len(source[i:j].splitlines()) == 1 for i, j in lines))
        self.assertEqual([source[i:j] for i, j in statements],
                         ['result = compute(\n    first_argument,\n    second_argument,\n)\n',
                          'print(result)  '])
        self.assertEqual(spans('# this is a comment\n'), ([], []))

    def test_spm_roundtrip(self):
        text = ('# comment stays in the context\n'
                'class ExampleClass:\n'
                '    """not a target"""\n'
                '    def __init__(self, value):\n'
                '        self.value = compute(\n'
                '            first_argument,\n'
                '            second_argument,\n'
                '        )\n'
                '        self.title = "中文字符"\n')
        for dropout in (0., .1):
            codec = Codec(dropout=dropout)
            seen = set()
            for i in range(100):
                for mode, ids in examples(text, codec, random.Random(i)):
                    seen.add(mode)
                    self.assertEqual(ids[-1], 2)
                    p, m = ids.index(5), ids.index(7)
                    self.assertEqual(ids[0], 6)
                    middle = codec.decode(ids[m + 1:-1])
                    self.assertFalse(middle.lstrip().startswith(COMMENT_START))
                    if mode == 0:
                        self.assertEqual(len(middle.splitlines()), 1)
                    rebuilt = ids[p + 1:m] + ids[m + 1:-1] + ids[1:p]
                    self.assertEqual(middle_labels(ids), [-100] * (m + 1) + ids[m + 1:])
                    if mode == 2:
                        self.assertEqual(p, 1)
                        self.assertTrue(text.startswith(codec.decode(rebuilt)))
                    else:
                        self.assertEqual(codec.decode(rebuilt), text)
            self.assertEqual(seen, {0, 1, 2})

    def test_length_and_unicode(self):
        text = 'data = process("中文测试字符", optional_argument)\n' * 1200
        codec = Codec(dropout=.1)
        rows = list(examples(text, codec, random.Random(42)))
        self.assertGreater(len(rows), 1)
        for _, ids in rows:
            self.assertLessEqual(len(ids), LIMIT)
            self.assertNotIn('�', codec.decode(ids))
            self.assertEqual(ids[-1], 2)

    def test_against_independent_merge_evaluator(self):
        codec = Codec()
        with RULES.with_name('samples.csv').open(encoding='utf-8-sig') as fp:
            rows = {(r['group'], r['file'], r['task_id']): r for r in csv.DictReader(fp)}
        for path in sorted(Path('data').glob('*/*/*.parquet')):
            group = ('repo_' + path.parent.name.split('_')[0] if 'repoeval' in path.parts
                     else 'stmt' + path.stem[4:])
            for row in pq.read_table(path, columns=['task_id', 'groundtruth']).to_pylist():
                expected = rows.pop((group, path.name, row['task_id']))
                text = row['groundtruth']
                ids = codec.encode(text)
                self.assertEqual(len(ids), int(expected['new253']))
                self.assertEqual([i for i in ids if i >= codec.size],
                                 list(map(int, expected['new_ids'].split())))
                self.assertEqual(codec.decode(ids), codec.base.normalizer.normalize_str(text))
        self.assertFalse(rows)
