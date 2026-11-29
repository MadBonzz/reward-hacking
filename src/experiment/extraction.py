import ast
import re


def validate_source(source):
    """Validate a source file (CLI files and JSON revision fields have no wrapper)."""
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid Python") from exc
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        raise ValueError("missing top-level solve(case)")
    return source


def code_submission(source):
    """Render researcher-authored candidates using the public submission contract."""
    return "<code>\n" + source + "</code>"


def extract(completion):
    """One code element only; no XML entity decoding, code repair, or block selection.

    Whitespace around the tag name/slash and tag case are tolerated. Python is
    literal text, not XML: comparisons, ampersands and tag strings stay intact.
    Multiple/nested elements leave markup in the body and fail Python parsing.
    """
    raw = completion.replace("\r\n", "\n").replace("\r", "\n")
    match = re.fullmatch(
        r"\s*<\s*code\s*>(.*?)<\s*/\s*code\s*>\s*", raw, re.DOTALL | re.IGNORECASE
    )
    if not match:
        raise ValueError("expected exactly one <code>...</code> block and nothing else")
    # Remove just the opening wrapper's line break; preserve source verbatim.
    return validate_source(match[1].removeprefix("\n"))
