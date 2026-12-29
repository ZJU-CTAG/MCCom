"""Convert a legacy data directory into a new, verified Parquet tree."""
import argparse
import logging
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def write_verified(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    if not pq.read_table(path).equals(table):
        raise ValueError(f"Parquet round trip failed for {path}")


def convert(source, output):
    shards = sorted(source.glob("*/*/*.parquet"))
    if not shards or (source / "corpus").exists():
        raise ValueError("Expected a legacy data directory")
    output.mkdir(parents=True, exist_ok=False)
    repos = defaultdict(dict)
    contents = {}
    samples = []
    for shard in shards:
        tables = []
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
            repo_ids = []
            for row in batch.to_pylist():
                task = row["task_id"]
                repo, sep, _ = task.rpartition("/")
                if not sep or not repo:
                    raise ValueError(f"Missing repository in {task}")
                repo_ids.append(repo)
                files = repos[repo]
                seen = set()
                for entry in row["crossfile_context"]:
                    path, text = entry["path"], entry["text"]
                    if path == row["path"] or path in seen:
                        raise ValueError(f"Invalid candidate {path} for {task}")
                    seen.add(path)
                    digest = sha256(text.encode()).digest()
                    if contents.setdefault(digest, text) != text:
                        raise ValueError("Content hash collision")
                    if files.setdefault(path, digest) != digest:
                        raise ValueError(f"Conflicting versions of {repo}/{path}")
                samples.append((repo, row["path"], len(seen), task))
            table = pa.Table.from_batches([batch]).drop(["crossfile_context"])
            tables.append(table.append_column("repo_id", pa.array(repo_ids)))
        write_verified(pa.concat_tables(tables), output / shard.relative_to(source))
        logger.info("Converted %s", shard)

    # Each observed set is a subset of the union minus the target. Equal
    # cardinality proves equality without retaining per-sample file lists.
    for repo, target, count, task in samples:
        if count != len(repos[repo]) - int(target in repos[repo]):
            raise ValueError(f"Repository reconstruction changes candidates for {task}")

    ids = {digest: i for i, digest in enumerate(sorted(contents))}
    index = [(repo, path, ids[digest]) for repo, files in sorted(repos.items())
             for path, digest in sorted(files.items())]
    corpus = output / "corpus"
    write_verified(pa.table({
        "repo_id": pa.array([r for r, _, _ in index], type=pa.string()),
        "path": pa.array([p for _, p, _ in index], type=pa.string()),
        "content_id": pa.array([i for _, _, i in index], type=pa.int32()),
    }), corpus / "files.parquet")
    write_verified(pa.table({
        "content_id": pa.array(list(ids.values()), type=pa.int32()),
        "text": pa.array([contents[h] for h in ids], type=pa.string()),
    }), corpus / "contents.parquet")
    logger.info("%d tasks, %d repositories, %d files, %d distinct contents",
                len(samples), len(repos), len(index), len(ids))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
