"""LangChain streams keep the job they were created in even when the customer's
process already holds a Runnable class that refuses the SDK's wrap (BACK-6236).

Run in a fresh interpreter: the class must exist before the SDK is imported.
"""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("wrapt")

SEALED_CLASS_IMPORTED_FIRST = r"""
import contextvars
import json

from langchain_core.runnables import Runnable, RunnableLambda


class RefusesNewMethods(type(Runnable)):
    def __setattr__(cls, name, value):
        if not name.startswith("_"):
            raise TypeError("this class is sealed")
        super().__setattr__(name, value)


class Sealed(Runnable, metaclass=RefusesNewMethods):
    def invoke(self, input, config=None, **kwargs):
        return input

    def stream(self, input, config=None, **kwargs):
        yield input


import revenium_middleware  # noqa: E402
from revenium_middleware import JobContext  # noqa: E402
from revenium_middleware._core.context import get_agentic_job_fields  # noqa: E402


def job_of_the_call(_input):
    return (get_agentic_job_fields() or {}).get("agenticJobId")


def returned_unread_from_a_job():
    with JobContext("job-A"):
        return RunnableLambda(job_of_the_call).stream("hi")


print(json.dumps({
    "job seen by the call": list(contextvars.copy_context().run(returned_unread_from_a_job)),
    "sealed class still streams": list(Sealed().stream("ok")),
}))
"""


def test_a_sealed_runnable_class_loaded_before_the_sdk_does_not_stop_other_streams_keeping_their_job():
    env = {**os.environ, "REVENIUM_METERING_API_KEY": "hak_stub_stream_context_install",
           "REVENIUM_METERING_BASE_URL": "http://127.0.0.1:9", "LITELLM_MODE": "PRODUCTION"}
    completed = subprocess.run([sys.executable, "-c", SEALED_CLASS_IMPORTED_FIRST], capture_output=True, text=True,
                               env=env, timeout=120)

    assert completed.returncode == 0, completed.stderr[-4000:]
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {
        "job seen by the call": ["job-A"], "sealed class still streams": ["ok"]}
