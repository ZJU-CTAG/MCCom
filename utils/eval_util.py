import re
import timeout_decorator
import json
import tree_sitter_python as tspython
from nltk.tokenize import RegexpTokenizer
from tree_sitter import Language, Parser

IDENTIFIER_REGEX = re.compile('[_a-zA-Z][_a-zA-Z0-9]*')
REGEX_TEXT = ("(?<=[a-z0-9])(?=[A-Z])|"
              "(?<=[A-Z0-9])(?=[A-Z][a-z])|"
              "(?<=[0-9])(?=[a-zA-Z])|"
              "(?<=[A-Za-z])(?=[0-9])|"
              "(?<=[@$.'\"])(?=[a-zA-Z0-9])|"
              "(?<=[a-zA-Z0-9])(?=[@$.'\"])|"
              "_|\\s+")
string_pattern = r'"([^"\\]*(\\.[^"\\]*)*)"|\'([^\'\\]*(\\.[^\'\\]*)*)\''

code_tokenizer = RegexpTokenizer(r'\w+')

parser = None

@timeout_decorator.timeout(5)
def get_ast(parser, code):
    assert isinstance(code, str) or isinstance(code, bytes)
    if isinstance(code, str):
        code = bytes(code, "utf8")
    try:
        tree = parser.parse(code)
        return tree
    except Exception as e:
        return None

def is_parse_valid(parser, code):
    def syntax_error(node):
        if node.type == "ERROR":
            return True
        try:
            for child in node.children:
                if syntax_error(child):
                    return True
        except RecursionError as err:
            return True

        return False

    tree = get_ast(parser, code)
    if tree is not None:
        return not syntax_error(tree.root_node)
    return False

def get_python_one_statement(prompt: str, completion: str, parser):
    lines = completion.splitlines(keepends=True)  # preserve line breaks
    buffer = ''

    for _, line in enumerate(lines):
        buffer += line
        code = prompt + buffer

        if not is_parse_valid(parser, code):
            continue

        # one line has been completed and the syntax is valid
        return buffer.rstrip()

    return completion.rstrip()


def postprocess_code_lines(prompt, completion, parser, lang):
    try:
        if lang == "python":
            return get_python_one_statement(prompt, completion, parser)
    except Exception as e:
        return completion

def remove_comments(code):
    code = re.sub(r'#.*', '', code)
    return code

def process_example_inline(lang, parser, pred, groundtruth, prefix):
    prediction = postprocess_code_lines(prefix, pred, parser, lang)
    prediction = remove_comments(prediction)
    target = groundtruth
    target = remove_comments(target)
    gt_lines = [l.strip() for l in target.split("\n") if l.strip()]
    pred_lines = [l.strip() for l in prediction.split("\n") if l.strip()][:len(gt_lines)]
    em_label = pred_lines == gt_lines or re.sub(r"\s+", "", prediction) == re.sub(r"\s+", "", target)
    return prediction, em_label

def process_examples(lang, parser, args):
    sample = args

    prediction = postprocess_code_lines(sample["prefix"], sample["pred"], parser, lang)
    prediction = remove_comments(prediction)

    target = sample["ground_truth"]

    target = remove_comments(target)
    gt_lines = [l.strip().lower() for l in target.split("\n") if l.strip()]
    pred_lines = [l.strip().lower() for l in prediction.split("\n") if l.strip()][:len(gt_lines)]
    # If they are identical except for whitespace, they can also be considered an exact match.
    em_label = int(pred_lines == gt_lines or re.sub(r"\s+", "", prediction) == re.sub(r"\s+", "", target))
    
    trunc_s = {
        "task_id": sample["task_id"],
        "pred": prediction,
        "target": target,
        "time":sample['time']
    }
    return trunc_s, em_label

