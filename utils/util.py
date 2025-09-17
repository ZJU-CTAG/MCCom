import tiktoken
import re
import rank_bm25
import pickle
import torch
from typing import List, Dict
from transformers import PreTrainedTokenizer
from functools import lru_cache

global_encoder = None

class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 input_ids:List[int],
                 attention_mask:List[int],
                 target_ids:List[int]
    ):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.target_ids = target_ids

class Example:
    def __init__(self, task_id:str, path:str, prefix:str, suffix:str, middle:str, 
                relevant_codes:List["CodeBlock"], small_pred:str=None, correct:bool=None, 
                full_line_relevant_codes:List["CodeBlock"]=None, resort_relevant_codes:List["CodeBlock"]=None, 
                repocoder_relevant_codes:List["CodeBlock"]=None) -> None:
        self.task_id = task_id
        self.path = path
        self.prefix = prefix
        self.suffix = suffix
        self.middle = middle
        self.relevant_codes = relevant_codes
        self.small_pred = small_pred
        self.correct = correct
        self.resort_relevant_codes = resort_relevant_codes
        self.full_line_relevant_codes = full_line_relevant_codes
        self.repocoder_relevant_codes = repocoder_relevant_codes

class CodeBlock(object):
    def __init__(self, file_path:str, code_content:str):
        """
        Represents a block of code.
        :param file_path: The path to the code file.
        :param code_content: The content of the code block.
        """
        self.file_path:str = file_path
        self.code_content:str = code_content
            
    def __str__(self):
        return f"#{self.file_path}\n{self.code_content}"
    
    def __eq__(self, value):
        assert type(value) == CodeBlock
        if self.file_path == value.file_path and self.code_content == value.code_content:
            return True
        else:
            return False


def load_dataset(datasetname:str, tokenizer_name:str, k:int) -> List[Example]:
    """
    Loads a dataset.
    :param datasetname: The name of the dataset to load.
    :return: The loaded dataset.
    """
    file_name = f"{datasetname}-{tokenizer_name}-{k}.pkl"
    with open(f"preprocessed/{file_name}", 'rb') as f:
        dataset = pickle.load(f)
    
    return dataset

def load_dataset_from_path(path:str) -> List[Example]:
    with open(path, 'rb') as f:
        dataset = pickle.load(f)
    
    return dataset

@lru_cache(maxsize=50000)
def split_sentence(code:str) -> List[str]:
    global global_encoder
    if global_encoder is None:
        global_encoder = tiktoken.get_encoding("cl100k_base")
    tokens = global_encoder.encode(code, disallowed_special=())
    return tokens

def bm25_retrieve(query_str:str, candidate_str:List[str], k:int):
    if k == 0 or len(candidate_str) == 0:
        return []
    tokenized_corpus = [split_sentence(doc) for doc in candidate_str]
    bm25_model = rank_bm25.BM25Okapi(tokenized_corpus)
    query = split_sentence(query_str)
    doc_scores = bm25_model.get_scores(query)
    return doc_scores

def direct_relevant_contexts(related_code:List[CodeBlock], tokenizer:PreTrainedTokenizer, cross_file_budget:int, args) -> Dict[str, List[int]]:
    retrieval_string = ""
    for x in related_code:
        file_path = x.file_path
        code_content = x.code_content
        if args.model_type == "qwen":
            cur_retrieval_string = f"<|file_sep|>{file_path}\n{code_content}" if code_content.endswith("\n") else f"<|file_sep|>{file_path}\n{code_content}\n"
        else:
            cur_retrieval_string = f"#{file_path}\n{code_content}" if code_content.endswith("\n") else f"#{file_path}\n{code_content}\n"
        retrieval_string += cur_retrieval_string
    
    if retrieval_string != "":
        retrieval_result = tokenizer(retrieval_string, add_special_tokens=False)
        return {
            "input_ids": retrieval_result["input_ids"][:cross_file_budget],
            "attention_mask": retrieval_result["attention_mask"][:cross_file_budget]
        }
    else:
        return {
            "input_ids": [],
            "attention_mask": []
        }

def Qwen_truncation(prediction:str):
    markers = ["<|fim_pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|file_sep|>"]
    for marker in markers:
        index = prediction.find(marker)
        if index != -1:
            prediction = prediction[:index]
    return prediction

def clean_python_code(code: str):
    """
    Clean the Python code by removing comment lines, empty lines, and lines containing multiline strings, 
    then return the valid code lines separated by lines, preserving `\n`.
    """
    lines = code.splitlines(keepends=True)
    cleaned_lines = []

    in_multiline_string = False
    multiline_delim = None

    for line in lines:
        stripped = line.strip()

        # skip empty line
        if not stripped:
            continue

        # check whether entering or exiting a multi-line string
        triple_quotes = re.findall(r"'''|\"\"\"", line)

        if in_multiline_string:
            # If currently within a multi-line string
            if multiline_delim and multiline_delim in triple_quotes:
                quote_count = triple_quotes.count(multiline_delim)
                if quote_count % 2 == 1:
                    in_multiline_string = False
                    multiline_delim = None
            continue  # do not retain the content of multi-line strings

        else:
            if triple_quotes:
                # Determine the start of a multi-line string and check whether it is fully closed
                counts = {q: triple_quotes.count(q) for q in set(triple_quotes)}
                for delim, count in counts.items():
                    if count % 2 == 1:
                        in_multiline_string = True
                        multiline_delim = delim
                        break
                # skip multi-line string
                continue

        # skip comment
        if stripped.startswith("#"):
            continue

        cleaned_lines.append(line)

    return cleaned_lines

def get_indents(s: str):
    lines = s.split("\n")
    result = []
    # Use the indentation of the first line as the baseline
    base_indent = len(lines[0]) - len(lines[0].lstrip(" "))
    for line in lines:
        indent = len(line) - len(line.lstrip(" "))
        result.append(indent - base_indent)
    return result

def match(target, lines: list[str], num: int, prefix_match: bool, r: bool = False) -> int:
    """
    Find the position where the target appears in the lines.
    - target: the string or tuple to be matched
    - lines: list of text lines
    - num: 1 or 2, indicating the pattern length
    - prefix_match: whether to perform prefix matching
    - r: whether to search in reverse
    Returns the matched line number (starting from 1), returns -1 if not found
    """
    total_lines = len(lines)
    indices = range(total_lines - num + 1)
    if r:
        indices = reversed(indices)

    for i in indices:
        if num == 1:
            pattern = lines[i].strip()
            idx = i + (1 if not prefix_match else 0)
            if (not prefix_match and pattern == target) or (prefix_match and pattern.startswith(target)):
                return idx
        elif num == 2:
            pattern = (lines[i].strip(), lines[i + 1].strip())
            idx = i + (2 if not prefix_match else 1)
            if (not prefix_match and pattern == target) or (
                prefix_match and pattern[0] == target[0] and pattern[1].startswith(target[1])
            ):
                return idx

    return -1

def get_draft_from_context(prefix:str, suffix:str, related_code:list[str]):
    prefix_lines = clean_python_code(prefix)
    if not prefix_lines:
        return -1, None, None

    # Determine the number of lines that need to be matched
    if (prefix_lines[-1].strip() in ("else:", "try:", "except:", "break", "continue", "return", "(", ")", "[", "]", "{", "}") or 
        not prefix_lines[-1].endswith("\n")):
        match_num = 2
        if len(prefix_lines) < 2:
            return -1, None, None
        target = (prefix_lines[-2].strip(), prefix_lines[-1].strip())
    else:
        match_num = 1
        target = prefix_lines[-1].strip()
    
    prefix_match = not prefix_lines[-1].endswith("\n")

    idx = match(target, prefix_lines[:-match_num], match_num, prefix_match, True)
    if idx == -1:
        for b in [suffix] + related_code:
            clean_lines = clean_python_code(b)
            idx = match(target, clean_lines, match_num, prefix_match)
            if idx != -1 and idx < len(clean_lines):
                return idx, clean_lines, prefix_lines[-1]
    else:
        return idx, prefix_lines, prefix_lines[-1]
    
    if match_num == 1 or not prefix_match:
        return -1, None, None
    
    return -1, None, None

def get_stmt_draft(idx:int, lines:list[str], prefix_last_lines:str, multi_line:bool=True):
    if multi_line:
        stack = []
        cur_idx = idx
        for c in lines[cur_idx]:
            if c in ["{", "[", "("]:
                stack.append(c)
            if c in ["}", "]", ")"]:
                if len(stack) > 0:
                    stack.pop()
        cur_idx += 1
        while(cur_idx - idx < 10 and cur_idx < len(lines) and (len(stack) != 0 or lines[cur_idx].strip().endswith(","))):
            for c in lines[cur_idx]:
                if c in ["{", "[", "("]:
                    stack.append(c)
                if c in ["}", "]", ")"]:
                    if len(stack) > 0:
                        stack.pop()
                    else:
                        cur_idx += 1
                        break
            cur_idx += 1
        draft = "".join(lines[idx:cur_idx])
    else:
        draft = lines[idx]
        cur_idx = idx + 1
    
    indents = get_indents(draft)
    prev_indent = len(lines[idx - 1]) - len(lines[idx - 1].lstrip())
    cur_indent = len(lines[idx]) - len(lines[idx].lstrip())
    prefix_indent = len(prefix_last_lines) - len(prefix_last_lines.lstrip())
    shift = prefix_indent + cur_indent - prev_indent
    reindented = [
        " " * (shift + i) + line.lstrip()
        for i, line in zip(indents, draft.splitlines(keepends=True))
    ]
    
    if not prefix_last_lines.endswith("\n"):
        draft = reindented[0].lstrip()[len(prefix_last_lines.strip()):] + "".join(reindented[1:])
    else:
        draft = "".join(reindented)
    
    return draft

@torch.no_grad()
def greedy_generate(model, tokenizer, input_ids, max_new_tokens, past_key_values, stopping_criteria):
    model.eval()

    generated = input_ids.clone()
    next_token = input_ids
    eos_token_id = tokenizer.eos_token_id

    for _ in range(max_new_tokens):
        if past_key_values is None:
            outputs = model(next_token, use_cache=True, past_key_values=past_key_values)
        else:
            outputs = model(next_token, use_cache=True, past_key_values=past_key_values)
        next_token_logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values

        # greedy search
        next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        generated = torch.cat([generated, next_token], dim=-1)

        # stopping criteria
        if (next_token == eos_token_id).any() or stopping_criteria(generated, next_token_logits):
            break

    return tokenizer.decode(generated[0], skip_special_tokens=True)


def split_into_smaller_blocks(code_block, window_length):
    """
    Split large blocks of code into smaller ones, each containing no more than 12 non-empty lines.
    """
    smaller_blocks = []
    # Split the code by spaces, then reassemble it into blocks.
    mini_blocks = []
    current_block = [] 
    for line in code_block.code_content.splitlines(): 
        if line.strip() == '':  
            if current_block: 
                mini_blocks.append(current_block)
                current_block = []
        else:
            current_block.append(line)
    if current_block: 
        mini_blocks.append(current_block)

    max_len = window_length
    temp_mini_blocks = []
    for mini_block in mini_blocks:
        if len(mini_block) > max_len:
            for idx in range(0, len(mini_block), max_len):
                temp_mini_blocks.append(mini_block[idx: idx+max_len])
        else:
            temp_mini_blocks.append(mini_block)
    mini_blocks = temp_mini_blocks

    current_content = []
    total_lines = 0  
    for block in mini_blocks:
        if total_lines >= 5000:  
            break  
        if len(current_content) + len(block) <= window_length:  
            current_content.extend(block)
            total_lines += len(block)  
        else:  
            if current_content:  
                smaller_blocks.append(CodeBlock(code_block.file_path, '\n'.join(current_content)))
            current_content = block  
            total_lines += len(block)  
    if current_content:  
        smaller_blocks.append(CodeBlock(code_block.file_path, '\n'.join(current_content)))
        
    return smaller_blocks