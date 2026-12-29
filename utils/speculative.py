import torch

from utils.eval_util import is_parse_valid
from utils.decoding_strategy import Decoding
from utils.tree_draft import Trie, retain
from utils.stopping_criteria import QWEN_STOP_IDS


class SpeculativeDecoding(Decoding):
    """Batch-one greedy verification shared by local and cloud generation."""
    check_draft_interior = True

    def __init__(self, model, model_type, tokenizer, max_new_tokens, device, parser,
                 without_sp=False, static_routing=False):
        super().__init__(model, model_type, tokenizer, max_new_tokens, device, parser, without_sp)
        self.skip_task_id = []
        self.confidence = {}
        self.static_routing = static_routing
        self.newlines = frozenset(self.NL_list)
        self.terminators = {self.tokenizer.eos_token_id}
        if model_type == "qwen":
            self.terminators.update(QWEN_STOP_IDS)

    def should_stop(self, token, ids, prompt):
        if token in self.terminators:
            return True
        if token not in self.newlines:
            return False
        if self.task in ("repoeval_line", "repoeval_line_prefix"):
            return True
        return is_parse_valid(self.parser, prompt + self.tokenizer.decode(ids, skip_special_tokens=True))

    def route(self, probabilities, task_id):
        confidence = torch.cat(probabilities).mean().item()
        self.confidence[task_id] = confidence
        if confidence < 0.8:
            self.skip_task_id.append(task_id)
            return True
        return False

    @torch.inference_mode()
    def verify_and_continue(self, prefix="", suffix="", relevant_str="", *, source=None, **kwargs):
        """Verify recurring local candidates or a single first-round cloud draft."""
        seed = self.context_tensor(relevant_str, prefix, suffix, kwargs)
        prompt = kwargs.get("prompt", prefix)
        initial = []
        if not self.without_sp and source is None and kwargs.get("flag") == "verified":
            initial = [self.prepare_draft_tokens(kwargs["small_output"])[:self.max_new_tokens]]

        cached, cache = 0, None
        ids, probabilities = [], []
        while len(ids) < self.max_new_tokens:
            remaining = self.max_new_tokens - len(ids)
            paths = initial if not ids else []
            if source is not None and not self.without_sp:
                paths = source.paths(ids, remaining)
            tree = Trie(paths)
            size = seed.size(1)
            inputs = seed
            if tree.ids:
                inputs = torch.cat((seed, seed.new_tensor([tree.ids])), dim=1)
            options = tree.attention(cached, size, self.model.dtype, seed.device) if tree.branched else {}
            logits, cache = self.verify_logits(inputs, len(tree.ids), past_key_values=cache, **options)
            predicted = logits.argmax(-1)
            values = predicted.tolist()
            path = tree.accepted_path(values)

            # Row zero predicts the first token. The final row predicts the
            # correction, which has no KV slot yet and seeds the next round.
            rows = [0, *path]
            correction = rows[-1]
            start = 0
            if not self.check_draft_interior and not ids:
                # Cloud drafts are already postprocessed. Check only their
                # accepted boundary and correction, with EOS taking precedence.
                if len(path) < remaining and values[correction] == self.tokenizer.eos_token_id:
                    return self.tokenizer.decode([values[i] for i in rows[:-1]], skip_special_tokens=True)
                start = max(0, len(path) - 1)

            for offset, row in enumerate(rows):
                token = values[row]
                ids.append(token)
                done = len(ids) == self.max_new_tokens or (
                    offset >= start and self.should_stop(token, ids, prompt)
                )
                # Accumulate only the chosen branch, across as many rounds as needed.
                if self.static_routing and len(ids) <= 3 and (
                    done or len(ids) == 3 or row == correction
                ):
                    scores = logits[rows[:offset + 1]].float()
                    probabilities.append(scores.softmax(-1).amax(-1))
                    del scores
                    if (done or len(ids) >= 3) and self.route(probabilities, kwargs["task_id"]):
                        return ""
                if done:
                    return self.tokenizer.decode(ids, skip_special_tokens=True)

            del logits
            if tree.ids:
                cache = retain(cache, cached + size, path)
            cached += size + len(path)
            seed = predicted[correction].view(1, 1)
        return ""
