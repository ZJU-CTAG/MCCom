import inspect

import torch

class Decoding:
    def __init__(self, model, model_type, tokenizer, max_new_tokens, device, parser, without_sp=False):
        self.model = model
        forward = getattr(model, "forward", None)
        params = inspect.signature(forward).parameters if forward else {}
        self.keep_arg = next((k for k in ("logits_to_keep", "num_logits_to_keep")
                              if k in params), None)
        self.model_type = model_type
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.without_sp = without_sp
        
        self.parser = parser
        self.task = None
        self.token_mapping = {}
        if 'qwen' == model_type:
            self.token_mapping["prefix"] = "<|fim_prefix|>"
            self.token_mapping["middle"] = "<|fim_middle|>"
            self.token_mapping["suffix"] = "<|fim_suffix|>"
        elif 'deepseek' == model_type:
            self.token_mapping["prefix"] = '<｜fim▁begin｜>'
            self.token_mapping["middle"] = '<｜fim▁hole｜>'
            self.token_mapping["suffix"] = '<｜fim▁end｜>'
        elif "starcoder" == model_type:
            self.token_mapping["prefix"] = "<fim_prefix>"
            self.token_mapping["middle"] = "<fim_middle>"
            self.token_mapping["suffix"] = "<fim_suffix>"
        elif "opc" == model_type:
            self.token_mapping["prefix"] = "<PREFIX>"
            self.token_mapping["middle"] = "<MIDDLE>"
            self.token_mapping["suffix"] = "<SUFFIX>"
        elif "llama" == model_type:
            self.token_mapping["prefix"] = "▁<PRE>"
            self.token_mapping["middle"] = "▁<MID>"
            self.token_mapping["suffix"] = "▁<SUF>"

        self.NL_list = [id for _, id in tokenizer.vocab.items() if tokenizer.decode(id).endswith("\n")]
    
    def encode_infilling(self, s:str):
        # A special encoding specifically designed for CodeLlama
        if s == "":
            return []
        return self.tokenizer.encode("☺" + s)[3:]

    def decode_infilling(self, t:list[int]):
        # A special decoding specifically designed for CodeLlama
        return self.tokenizer.decode([self.tokenizer.convert_tokens_to_ids("☺")] + t, skip_special_tokens=True)[1:]
        
    def set_task(self,task):
        self.task = task
    
    def generate(self, prefix="", suffix="", relevant_str="", **kwargs):
        pass

    def verify_logits(self, inputs, draft_length, **options):
        # The prompt still fills the entire KV cache. Only its last token and
        # the draft have a use for vocabulary projections.
        count = draft_length + 1
        if self.keep_arg:
            options[self.keep_arg] = count
        output = self.model(inputs, use_cache=True, **options)
        return output.logits[0, -count:], output.past_key_values

    def context_tensor(self, relevant_str, prefix, suffix, kwargs):
        if "context_ids" in kwargs:
            return kwargs["context_ids"].to(self.device)
        return self.prepare_input(relevant_str, prefix, suffix,
                                  kwargs["task_id"].split("/")[0], kwargs["path"])

    def prepare_input(self, relevant_str, prefix, suffix, repo_name=None, path=None, draft=""):
        if self.model_type == "starcoder":
            context = f"{self.token_mapping['prefix']}{relevant_str}{prefix}{self.token_mapping['suffix']}{suffix}{self.token_mapping['middle']}{draft}"
            input_ids = self.tokenizer(context, return_tensors="pt").input_ids.to(self.device)
        elif self.model_type == "qwen":
            context = (
                f"<|repo_name|>{repo_name}\n"
                f"{relevant_str}<|file_sep|>{path}\n"
                f"{self.token_mapping['prefix']}{prefix}"
                f"{self.token_mapping['suffix']}{suffix}"
                f"{self.token_mapping['middle']}{draft}"
            )
            input_ids = self.tokenizer(context, return_tensors="pt").input_ids.to(self.device)
        elif self.model_type == "deepseek":
            context = f"{self.token_mapping['prefix']}{relevant_str}{prefix}{self.token_mapping['middle']}{suffix}{self.token_mapping['suffix']}{draft}"
            input_ids = self.tokenizer(context, return_tensors="pt").input_ids.to(self.device)
        elif self.model_type == "opc":
            context = f"{self.token_mapping['suffix']}{suffix}{self.token_mapping['prefix']}{relevant_str}{prefix}{self.token_mapping['middle']}{draft}"
            input_ids = self.tokenizer(context, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        elif self.model_type == "llama":
            input_ids = [
                [self.tokenizer.bos_token_id, self.tokenizer.prefix_id]
                + self.tokenizer.encode(f"{relevant_str}{prefix}", add_special_tokens=False)
                + [self.tokenizer.suffix_id] + self.encode_infilling(suffix) + [self.tokenizer.middle_id]
                + self.encode_infilling(draft)
            ]
            input_ids = torch.tensor(input_ids, dtype=torch.long).to(self.device)
            
        return input_ids
    
    def prepare_draft_tokens(self, draft):
        # Build the trie on CPU before moving the flattened nodes to the model.
        if self.model_type == "llama":
            return self.encode_infilling(draft)
        return self.tokenizer.encode(draft, add_special_tokens=False)


def crop_cache(cache, length):
    if hasattr(cache, "crop"):
        cache.crop(length)
        return cache
    if cache is None:
        return None
    return tuple((key[:, :, :length], value[:, :, :length]) for key, value in cache)
