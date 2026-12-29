import torch
from transformers import StoppingCriteriaList

from utils.speculative import SpeculativeDecoding
from utils.stopping_criteria import (
    PythonLineStoppingCriteria, PythonStatementStoppingCriteria, QwenStoppingCriteria,
)


class SPDecoding(SpeculativeDecoding):
    """Cloud verification or ordinary Hugging Face generation without a draft."""

    check_draft_interior = False

    @torch.no_grad()
    def generate(self, prefix="", suffix="", relevant_str="", **kwargs):
        if kwargs.get("flag") == "verified" and not self.without_sp:
            return self.verify_and_continue(prefix, suffix, relevant_str, **kwargs)

        origin_large_input_ids = self.context_tensor(relevant_str, prefix, suffix, kwargs)
        if self.task == "repoeval_line" or self.task == "repoeval_line_prefix":
            criteria_list = [PythonLineStoppingCriteria(self.tokenizer, origin_large_input_ids.shape[1], self.NL_list, self.model.device)]
        else:
            criteria_list = [PythonStatementStoppingCriteria(self.tokenizer, kwargs["prompt"], origin_large_input_ids.shape[1], self.parser, self.NL_list, self.model.device)]
        if self.model_type == "qwen":
            criteria_list.append(QwenStoppingCriteria(self.model.device))
        stopping_criteria = StoppingCriteriaList(criteria_list)

        attention_mask = torch.ones_like(origin_large_input_ids).to(self.device)
        outputs = self.model.generate(
            origin_large_input_ids,
            attention_mask=attention_mask,  # Add attention mask
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            do_sample=False,
            tokenizer=self.tokenizer,
            stopping_criteria=stopping_criteria
        )
        return self.tokenizer.decode(outputs[0, origin_large_input_ids.size(1):], skip_special_tokens=True)
