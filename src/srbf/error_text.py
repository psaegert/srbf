"""The line of an error's text that names the error. A module of its own without imports from srbf: the judges use it, and
whatever a judge reaches through its imports is part of its fingerprint (:func:`srbf.table.judge_dependencies`)."""
from __future__ import annotations

import re
from typing import Any

#: The line that names a Julia error in the text of juliacall's exception, alone or as a traceback writes it.
_JULIA_ERROR = re.compile(r"(?=\S).*\bJuliaError\b")


def error_line(text: Any) -> str:
    """The line of an error text that names the error, "" for an empty text. A Python traceback names it last. A Julia
    error (juliacall's ``JuliaError``) names it first; the rest of its message, the word "Stacktrace:" and the stack
    frames follow. When it stands for an error in a task of Julia's own, that error (``nested task error: ...``) is
    added."""
    lines = str(text).rstrip().splitlines()
    if not lines:
        return ""
    last_block = max((i for i, line in enumerate(lines) if line.startswith("Traceback (most recent call last)")), default=0)
    for i in range(last_block, len(lines)):
        if _JULIA_ERROR.match(lines[i]):
            nested = [line.strip() for line in lines[i + 1:] if line.lstrip().startswith("nested task error:")]
            return "; ".join([lines[i].rstrip(), *nested[-1:]])
    return lines[-1]
