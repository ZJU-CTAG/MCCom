import io
import tokenize

import editdistance
import timeout_decorator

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
        # Tree-sitter already flags all subtrees containing syntax errors.
        # Missing nodes alone were allowed by the original stopping rule.
        if not node.has_error:
            return False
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
        return buffer.rstrip("\r\n")

    return completion.rstrip("\r\n")


def postprocess_code_lines(prompt, completion, parser, lang):
    try:
        if lang == "python":
            return get_python_one_statement(prompt, completion, parser)
    except Exception as e:
        return completion


def python_tokens(code):
    """Ignore layout spaces, keeping literal text, comments and block structure."""
    # Preserve a trailing explicit line continuation on a partial line.
    continuation = code.endswith("\\")
    if continuation:
        code += "\n"
    tokens = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type in (tokenize.NL, tokenize.ENDMARKER):
                continue
            if token.type == tokenize.ERRORTOKEN:
                return None
            value = "" if token.type in (tokenize.INDENT, tokenize.NEWLINE) else token.string
            tokens.append((token.type, value))
    except tokenize.TokenError as error:
        # RepoEval-Line can end inside an open parenthesis.
        if error.args[0] != "EOF in multi-line statement":
            return None
    except (IndentationError, SyntaxError):
        return None
    if continuation:
        tokens.append((tokenize.OP, "\\"))
    return tokens


def exact_match(prefix, prediction, target):
    # A suffix may begin inside a string or identifier. Tokenize in context.
    if prediction == target:
        return True
    expected = python_tokens(prefix + target)
    return expected is not None and expected == python_tokens(prefix + prediction)


def edit_similarity(prediction, target):
    """Normalized Levenshtein similarity on a 0–100 scale."""
    length = max(len(prediction), len(target))
    if not length:
        return 100.0
    return 100.0 * (1 - editdistance.eval(prediction, target) / length)


def process_examples(lang, parser, sample):
    prediction = postprocess_code_lines(sample["prefix"], sample["pred"], parser, lang)
    target = sample["ground_truth"].rstrip("\r\n")
    return {
        "task_id": sample["task_id"],
        "pred": prediction,
        "target": target,
        "time": sample["time"],
    }, int(exact_match(sample["prefix"], prediction, target))
