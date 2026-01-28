import typing

# Patch pydantic v1 ForwardRef evaluation for Python 3.12
import pydantic.typing as ptyping


def _patched_evaluate_forwardref(type_, globalns, localns=None):
    if isinstance(type_, typing.ForwardRef):
        return type_._evaluate(globalns, localns, recursive_guard=set())
    return type_


ptyping.evaluate_forwardref = _patched_evaluate_forwardref

from backend.app.main import app  # noqa: E402
