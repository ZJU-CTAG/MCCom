import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dataset.convert import convert
from dataset.loader import candidate_files, load_items


def sample(task, path, files):
    return dict(task_id=task, path=path, left_context="before", right_context="after",
                groundtruth="answer", crossfile_context=[
                    dict(path=name, text=text) for name, text in files])


class CorpusTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "original"
        self.output = Path(tmp.name) / "compact"
        self.folder = Path("suite/python")
        (self.source / self.folder).mkdir(parents=True)

    def write(self, name, rows):
        path = self.folder / (name + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows), self.source / path)
        return str(self.output / path)

    def test_shared_files_across_shards(self):
        first = self.write("first", [
            sample("r/1", "a", [("c", "shared"), ("b", "B")]),
            sample("other/1", "b", [("a", "shared")]),
            sample("empty/1", "only", []),
        ])
        second = self.write("second", [sample("r/2", "b", [("c", "shared"), ("a", "A")])])
        convert(self.source, self.output)
        items, corpus = load_items(first + "," + second)
        self.assertEqual(pq.read_table(self.output / "corpus/contents.parquet").num_rows, 3)
        self.assertEqual([list(candidate_files(corpus, r, path))
                          for _, path, _, _, r, _ in items], [
            [("b", "B"), ("c", "shared")], [("a", "shared")], [],
            [("a", "A"), ("c", "shared")],
        ])

    def test_reject_changed_candidates(self):
        self.write("tasks", [sample("r/1", "a", [("b", "B")]),
                             sample("r/2", "b", [("c", "C")])])
        with self.assertRaisesRegex(ValueError, "changes candidates"):
            convert(self.source, self.output)

    def test_reject_conflicting_versions(self):
        self.write("tasks", [sample("r/1", "a", [("b", "B")]),
                             sample("r/2", "a", [("b", "changed")])])
        with self.assertRaisesRegex(ValueError, "Conflicting versions"):
            convert(self.source, self.output)
