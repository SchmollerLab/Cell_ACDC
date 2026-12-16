"""Shared input-token detection, safety check and evaluation
(`eval_equation`) of pandas measurement equations."""

import ast
import functools
import keyword
import tokenize
from io import StringIO

import pandas as pd

# Functions that equations may call: the per-cell functions of
# `timepoint_predictors.CELL_FUNCTIONS` (checked by
# test_safe_functions_include_the_cell_functions) and the math functions
# of pandas eval (`pandas.core.computation.ops.MATHOPS`).
SAFE_FUNCTIONS = frozenset({
    'MIN', 'MAX', 'MEAN', 'AVERAGE', 'MEDIAN', 'SUM', 'STD', 'FIRST', 'LAST',
    'COUNT', 'NUNIQUE', 'DIFF', 'SHIFT', 'any', 'all', 'ANY', 'ALL',
    'abs', 'sqrt', 'exp', 'expm1', 'log', 'log10', 'log1p', 'floor', 'ceil',
    'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan', 'arctan2',
    'sinh', 'cosh', 'tanh', 'arcsinh', 'arccosh', 'arctanh',
})

_SAFE_FUNCTIONS_UPPER = {name.upper() for name in SAFE_FUNCTIONS}

_SAFE_NODES = (
    ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare,
    ast.Call, ast.keyword, ast.Name, ast.Constant, ast.List, ast.Tuple,
    ast.Load, ast.boolop, ast.operator, ast.unaryop, ast.cmpop,
)


class UnsafeEquationError(ValueError):
    """An equation that pandas eval could use to run code (see
    check_equation)."""


def _equation_tokens(equation: str, offsets: list[int]) -> list:
    """Tokens of ``equation`` up to the first tokenizer error.

    Live editing can leave an incomplete expression (evaluation reports
    it). Python >= 3.12 also stops at backtick-quoted names with a number
    followed by letters or ``_`` at their start or after punctuation
    (```561_mean```, ```GFP-488_mean```; 3.10/3.11 split them): the
    content of such a name is masked with ``_`` (same offsets) and
    tokenizing goes on, so the names after it are found too (evaluation
    then reports the unparseable name). ``offsets`` are the character
    offsets of the lines of ``equation``.
    """
    masked = equation
    while True:
        tokens = []
        try:
            tokens.extend(tokenize.generate_tokens(StringIO(masked).readline))
            return tokens
        except (tokenize.TokenError, IndentationError):
            pass
        quotes = [token for token in tokens if token.string == '`']
        if len(quotes) % 2 == 0:
            return tokens
        row, col = quotes[-1].start
        start = offsets[row-1] + col
        end = masked.find('`', start+1)
        content = masked[start+1:end]
        if end < 0 or '\n' in content or not content.strip('_'):
            return tokens
        masked = masked[:start+1] + '_'*len(content) + masked[end:]


def equation_variable_spans(equation: str) -> list[tuple[str, int, int]]:
    """Find input tokens without matching string literals or function names."""
    offsets = [0]
    for line in equation.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    tokens = _equation_tokens(equation, offsets)
    spans = []
    quoted_start = None
    for i, token in enumerate(tokens):
        start = offsets[token.start[0]-1] + token.start[1]
        end = offsets[token.end[0]-1] + token.end[1]
        if token.string == '`':
            if quoted_start is None:
                quoted_start = start
            else:
                spans.append((equation[quoted_start+1:start], quoted_start, end))
                quoted_start = None
        elif quoted_start is None and token.type == tokenize.NAME:
            previous = tokens[i-1].string if i else ''
            following = tokens[i+1].string if i+1 < len(tokens) else ''
            if (
                not keyword.iskeyword(token.string)
                and previous != '.' and following != '('
            ):
                spans.append((token.string, start, end))
    return spans


def _is_safe_function(name: str) -> bool:
    # Any case and the legacy MEAN_OTHER(x) form: predictors rewrite
    # mean(x_other) and MEAN_OTHER(x) before evaluation
    # (`timepoint_predictors.OtherCellMeasurements.prepare_inputs`)
    name = name.upper()
    return (
        name in _SAFE_FUNCTIONS_UPPER
        or name.removesuffix('_OTHER') in _SAFE_FUNCTIONS_UPPER
    )


@functools.lru_cache(maxsize=4096)
def _unsafe_reason(equation: str) -> str:
    """Why ``equation`` is refused by check_equation(), '' if allowed."""
    if not equation.strip():
        # pandas reports empty equations
        return ''
    if len([line for line in equation.splitlines() if line.strip()]) > 1:
        # pandas evaluates every line as a separate expression
        return 'it must be written on one line'
    parts = []
    last = 0
    for name, start, end in equation_variable_spans(equation):
        if equation[start] == '`':
            # Quoted names are column names for pandas
            parts.extend((equation[last:start], '_quoted_name'))
            last = end
    parts.append(equation[last:])
    try:
        tree = ast.parse(''.join(parts).strip(), mode='eval')
    except (SyntaxError, ValueError) as err:
        if '@' in equation:
            return '"@" (Python variables) is not allowed'
        return f'it is not a valid expression ({getattr(err, "msg", err)})'
    for node in ast.walk(tree):
        if isinstance(node, ast.MatMult):
            return '"@" (Python variables) is not allowed'
        if isinstance(node, ast.Attribute):
            return f'attribute access (".{node.attr}") is not allowed'
        if isinstance(node, ast.Subscript):
            return 'indexing with [...] is not allowed'
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            return f'"{node.id}" is not allowed (name starting with "__")'
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name)
                and _is_safe_function(node.func.id)):
            name = getattr(node.func, 'id', ast.unparse(node.func))
            return f'"{name}" is not a supported function'
        if not isinstance(node, _SAFE_NODES):
            return f'{type(node).__name__} expressions are not allowed'
    return ''


def check_equation(equation: str) -> None:
    """Raise UnsafeEquationError if ``equation`` can do more than compute
    with columns, numbers, text, lists, operators and SAFE_FUNCTIONS (any
    case, also the legacy ``MEAN_OTHER(x)`` form).

    pandas ``eval``/``query`` resolve ``@name`` (and pandas' internal
    ``__pd_eval_local_`` names) in the caller's namespace and allow
    attribute access and calls of any callable they reach (e.g.
    ``MIN.__globals__``), so equations read from files (configurations,
    ini files) could run programs. Call this before every evaluation of
    an equation. Backtick-quoted names are column names and always
    allowed.
    """
    reason = _unsafe_reason(equation)
    if reason:
        raise UnsafeEquationError(
            f'The equation "{equation}" is not allowed: {reason}.'
        )


def eval_equation(df, equation: str):
    """``df.eval(equation)`` after check_equation(), also with
    backtick-quoted names that pandas cannot parse (Python >= 3.12: a
    number followed by a letter or ``_`` right after a space or
    punctuation, e.g. ```Input 1_mean``` of the workflow GUI's channels):
    quoted names are evaluated as plain aliases of their columns.

    Raises:
        UnsafeEquationError: See check_equation().
        pandas.errors.UndefinedVariableError: A name is not a column of
            ``df`` (also a quoted one, as pandas reports it).
    """
    check_equation(equation)
    aliases = {}
    for name, start, end in reversed(equation_variable_spans(equation)):
        if equation[start] != '`':
            continue
        if name not in df.columns:
            raise pd.errors.UndefinedVariableError(name)
        alias = aliases.setdefault(name, f'_quoted_name_{len(aliases)}')
        equation = equation[:start] + alias + equation[end:]
    # Resolvers, not `assign`: it would copy the whole table
    return df.eval(equation, resolvers=(
        {alias: df[name] for name, alias in aliases.items()},
    ))
