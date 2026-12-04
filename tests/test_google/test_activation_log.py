"""
Copyright (c) 2025 Revenium, Inc.
SPDX-License-Identifier: MIT
"""

"""
The Google integration's startup line names only the libraries whose metering loaded.

Each case imports ``revenium_middleware.google`` in a fresh interpreter, with
``sys.modules`` set up so that google-genai, vertexai or their middleware is
present, absent or failing. vertexai is never installed: a stub module stands
in for it.
"""

import os
import subprocess
import sys
import textwrap

import pytest

PROBE = textwrap.dedent("""
    import logging, sys, types

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(name)s|%(message)s")

    def stub_vertexai():
        sys.modules["vertexai"] = types.ModuleType("vertexai")

    def stub_vertex_middleware():
        package = types.ModuleType("revenium_middleware.google.vertex_ai")
        package.middleware = types.ModuleType("revenium_middleware.google.vertex_ai.middleware")
        sys.modules["revenium_middleware.google.vertex_ai"] = package

    case = sys.argv[1]
    if case == "google-genai only":
        sys.modules["vertexai"] = None
    elif case == "vertexai only":
        sys.modules["google.genai"] = None
        stub_vertexai()
        stub_vertex_middleware()
    elif case == "both":
        stub_vertexai()
        stub_vertex_middleware()
    elif case == "neither":
        sys.modules["google.genai"] = None
        sys.modules["vertexai"] = None
    elif case == "google-genai middleware fails":
        sys.modules["vertexai"] = None
        sys.modules["revenium_middleware.google.google_ai.middleware"] = None
    elif case == "vertexai middleware fails":
        sys.modules["google.genai"] = None
        stub_vertexai()
        sys.modules["revenium_middleware.google.vertex_ai.middleware"] = None
    else:
        raise SystemExit("unknown case " + case)

    import revenium_middleware.google  # noqa: F401
""")

ACTIVATION_PREFIX = "revenium_middleware.google|Revenium middleware activated for: "


def _log_lines(case):
    env = {k: v for k, v in os.environ.items() if not k.startswith("REVENIUM_")}
    env["REVENIUM_METERING_API_KEY"] = "hak_test_dummy_key_for_ci_testing_only"
    completed = subprocess.run([sys.executable, "-c", PROBE, case], capture_output=True, text=True, timeout=120,
                               env=env)
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout.splitlines()


@pytest.mark.parametrize("case, expected, absent_line", [
    ("google-genai only", "google_ai", None),
    ("vertexai only", "vertex_ai", None),
    ("both", "google_ai, vertex_ai", None),
    ("neither", "none", None),
    ("google-genai middleware fails", "none", "revenium_middleware.google|Google AI SDK middleware activated"),
    ("vertexai middleware fails", "none", "revenium_middleware.google|Vertex AI SDK middleware activated"),
])
def test_the_activation_line_names_the_libraries_it_wrapped(case, expected, absent_line):
    lines = _log_lines(case)

    assert [line for line in lines if line.startswith(ACTIVATION_PREFIX)] == [ACTIVATION_PREFIX + expected]
    if absent_line:
        assert absent_line not in lines
