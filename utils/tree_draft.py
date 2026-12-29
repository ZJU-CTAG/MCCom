"""Request-local draft retrieval and batched verification of a token trie."""
import re

import torch

from utils.decoding_strategy import crop_cache
from utils.util import clean_python_code, get_stmt_draft

SPECIAL = {
    "else:",
    "try:",
    "except:",
    "break",
    "continue",
    "return",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
}


class DraftSource:
    """Match the cursor against earlier code, the suffix and retrieved snippets."""

    def __init__(self, prefix, suffix, related, multiline, tokenizer, encode):
        self.prefix = prefix
        self.suffix = suffix
        self.related = related
        self.multiline = multiline
        self.tokenizer = tokenizer
        self.encode = encode
        self.external = None

    def paths(self, committed, limit):
        prefix = self.prefix
        if committed:
            prefix += self.tokenizer.decode(committed, skip_special_tokens=True)
        left = clean_python_code(prefix)
        if not left:
            return []
        if self.external is None:
            self.external = [clean_python_code(x) for x in [self.suffix, *self.related]]

        # Prefer strict matches, then fill remaining slots with relaxed matches.
        anchor = left[-1].strip()
        inline = not left[-1].endswith("\n")
        width = 2 if inline or anchor in SPECIAL else 1
        tail = re.findall(r"\w+|[^\w\s]", anchor)[-3:]
        paths, fallback = [], []

        def add(code, pos):
            text = get_stmt_draft(pos, code, left[-1], self.multiline)
            if text:
                seq = self.encode(text)[:limit]
                if seq and seq not in paths:
                    paths.append(seq)

        for src, code in enumerate([left] + self.external):
            indices = range(len(code) - 2, -1, -1) if not src else range(len(code))
            for j in indices:
                pos = j if inline else j + 1
                if pos >= len(code) or (inline and pos == 0):
                    continue
                line = code[j].strip()
                matches = line.startswith(anchor) if inline else line == anchor
                exact = (
                    matches
                    and (src or j < len(left) - width)
                    and (
                        width == 1
                        or (
                            len(left) > 1
                            and j > 0
                            and code[j - 1].strip() == left[-2].strip()
                        )
                    )
                )
                if exact:
                    add(code, pos)
                    if len(paths) == 4:
                        return paths
                elif src or pos < len(left) - 1:
                    if matches or (
                        not inline
                        and len(tail) == 3
                        and line.endswith(anchor[-1])
                        and re.findall(r"\w+|[^\w\s]", line)[-3:] == tail
                    ):
                        fallback.append((code, pos))
        for code, pos in fallback:
            add(code, pos)
            if len(paths) == 4:
                break
        return paths


class Trie:
    """Node zero denotes the final seed token. Other indices address draft logits."""

    def __init__(self, paths):
        self.ids, self.parents, self.depth, self.edges = [], [0], [0], [{}]
        for path in paths:
            v = 0
            for t in path:
                if t not in self.edges[v]:
                    self.ids.append(t)
                    self.edges[v][t] = len(self.ids)
                    self.parents.append(v)
                    self.depth.append(self.depth[v] + 1)
                    self.edges.append({})
                v = self.edges[v][t]
        self.branched = any(len(e) > 1 for e in self.edges)

    def accepted_path(self, predictions):
        """Follow greedy predictions until the first correction or a leaf."""
        path = []
        node = 0
        while True:
            node = self.edges[node].get(predictions[node])
            if node is None:
                return path
            path.append(node)

    def attention(self, cached, seed, dtype, device):
        # The seed is the prompt or the last unprocessed correction.
        n = len(self.ids)
        size = seed + n
        mask = torch.full(
            (size, cached + size), torch.finfo(dtype).min, dtype=dtype, device=device
        )
        mask.triu_(diagonal=cached + 1)
        mask[seed:, cached + seed :] = torch.finfo(dtype).min
        rows, cols = [], []
        for i in range(1, n + 1):
            j = i
            while j:
                rows.append(seed + i - 1)
                cols.append(cached + seed + j - 1)
                j = self.parents[j]
        mask[torch.tensor(rows, device=device), torch.tensor(cols, device=device)] = 0
        pos = list(range(cached, cached + seed)) + [
            cached + seed - 1 + d for d in self.depth[1:]
        ]
        return dict(
            attention_mask=mask[None, None],
            position_ids=torch.tensor([pos], device=device),
        )


def retain(cache, prefix, path):
    """Compact accepted noncontiguous KV slots, preserving the common prefix."""
    if path != list(range(1, len(path) + 1)):
        layers = (
            zip(cache.key_cache, cache.value_cache)
            if hasattr(cache, "key_cache")
            else cache
        )
        ix = None
        for k, v in layers:
            if ix is None:
                ix = torch.tensor([prefix + i - 1 for i in path], device=k.device)
            for z in (k, v):
                z[:, :, prefix : prefix + len(path)].copy_(z.index_select(2, ix))
    return crop_cache(cache, prefix + len(path))
