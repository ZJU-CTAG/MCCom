"""Read compact tasks and resolve their candidate files inside pool workers."""
from pathlib import Path

import pyarrow.parquet as pq


def load_corpus(root, repo_ids):
    index = pq.read_table(root / "files.parquet",
                          filters=[("repo_id", "in", sorted(repo_ids))])
    needed = set(index["content_id"].to_pylist())
    texts = {}
    for batch in pq.ParquetFile(root / "contents.parquet").iter_batches(256):
        for i, key in enumerate(batch.column("content_id").to_pylist()):
            if key in needed:
                texts[key] = batch.column("text")[i].as_py()
    repos = {repo: {} for repo in repo_ids}
    for entry in index.to_pylist():
        repos[entry["repo_id"]][entry["path"]] = texts[entry["content_id"]]
    return repos


def load_items(dataset_path):
    """Return lightweight pool tasks and a shared corpus. Accept legacy inputs too."""
    items = []
    repo_ids = set()
    roots = set()
    for name in dataset_path.split(","):
        path = Path(name)
        if path.suffix == ".parquet":
            rows = pq.read_table(path).to_pylist()
        elif path.suffix == ".json":
            import pandas as pd
            try:
                rows = pd.read_json(path).to_dict("records")
            except ValueError:
                rows = pd.read_json(path, lines=True).to_dict("records")
        else:
            raise ValueError(f"Unsupported dataset: {path}")
        for row in rows:
            if "crossfile_context" in row:
                context = row["crossfile_context"]
            else:
                context = row["repo_id"]
                repo_ids.add(context)
                roots.add(path.resolve().parents[2] / "corpus")
            items.append((row["task_id"], row["path"], row["left_context"],
                          row["right_context"], context, row["groundtruth"]))
    if len(roots) > 1:
        raise ValueError("All compact shards must share one corpus")
    return items, load_corpus(roots.pop(), repo_ids) if roots else {}


def candidate_files(corpus, context, target):
    if isinstance(context, str):
        for path, text in corpus[context].items():
            if path != target:
                yield path, text
    else:
        for entry in context:
            yield entry["path"], entry["text"]
