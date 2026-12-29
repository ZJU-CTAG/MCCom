from utils.speculative import SpeculativeDecoding
from utils.tree_draft import DraftSource


class FirstSPDecoding(SpeculativeDecoding):
    """Local greedy decoding with repeated relaxed Top-4 tree verification."""

    def generate(
        self,
        prefix="",
        suffix="",
        relevant_str="",
        *,
        draft_suffix=None,
        related_code=(),
        **kwargs
    ):
        if self.without_sp or (
            draft_suffix is None
            and ("small_output" in kwargs or not (kwargs.get("prompt") or prefix))
        ):
            return self.verify_and_continue(prefix, suffix, relevant_str, **kwargs)

        prompt = kwargs.get("prompt", prefix)
        source = DraftSource(
            prompt,
            suffix if draft_suffix is None else draft_suffix,
            related_code,
            self.task not in ("repoeval_line", "repoeval_line_prefix"),
            self.tokenizer,
            self.prepare_draft_tokens,
        )
        return self.verify_and_continue(
            prefix, suffix, relevant_str, source=source, **kwargs
        )
