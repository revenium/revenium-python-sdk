"""The package keeps importing on Python 3.8, the floor ``requires-python`` declares, while CI only runs 3.10+.

``str.removeprefix`` and ``str.removesuffix`` arrived in Python 3.9; the package carries 3.8 backports of both in
``revenium_middleware._metering._utils``.
"""
import ast
from pathlib import Path

import revenium_middleware

PYTHON_39_STRING_METHODS = {"removeprefix", "removesuffix"}


def _method_calls_python_38_lacks(source: Path):
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in PYTHON_39_STRING_METHODS):
            yield f"{source}:{node.lineno}: .{node.func.attr}()"


def test_the_package_calls_no_string_method_python_38_lacks():
    package = Path(revenium_middleware.__file__).parent

    offenders = [call for source in sorted(package.rglob("*.py")) for call in _method_calls_python_38_lacks(source)]

    assert offenders == []
