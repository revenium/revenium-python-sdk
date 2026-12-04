"""A LangChain install that cannot meter says so, naming the package and the
install command (BACK-4011).

Runs in a subprocess because wrapt is already imported in the test process.
"""
import gc
import subprocess
import sys
import textwrap
import weakref

INSTALL_COMMAND = 'pip install "revenium-python-sdk[langchain]"'


def _build_handlers_without(package):
    script = textwrap.dedent(f"""
        import logging
        import sys
        sys.modules[{package!r}] = None
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
        from revenium_middleware.openai.langchain.unified_handler import UnifiedReveniumCallbackHandler
        UnifiedReveniumCallbackHandler()
        UnifiedReveniumCallbackHandler()
    """)
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert finished.returncode == 0, finished.stderr
    return (finished.stdout + finished.stderr).splitlines()


def test_a_missing_package_is_named_with_the_install_command():
    lines = _build_handlers_without("wrapt")
    named = [line for line in lines if "ERROR" in line and "wrapt" in line and INSTALL_COMMAND in line]
    assert len(named) == 1, "\n".join(lines)


def test_an_openai_without_the_responses_api_still_meters_through_the_callback():
    """BACK-4267: on an openai release older than the Responses API the middleware
    import failed, so direct calls logged metering as off and the callback sent nothing."""
    script = textwrap.dedent("""
        import logging
        import sys
        import openai
        sys.modules["openai.resources.responses"] = None
        sys.modules["openai.types.responses"] = None
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
        import revenium_middleware.openai
        from revenium_middleware._core.patch_registry import is_patched
        from revenium_middleware.openai.langchain.unified_handler import UnifiedReveniumCallbackHandler
        print("callback_meters", UnifiedReveniumCallbackHandler()._OperationType is not None)
        print("chat_patched", is_patched("openai.resources.chat.completions.Completions.create"))
        print("responses_patched", is_patched("openai.resources.responses.Responses.create"))
    """)
    finished = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    output = finished.stdout + finished.stderr

    assert finished.returncode == 0, output
    assert "callback_meters True" in finished.stdout, output
    assert "chat_patched True" in finished.stdout, output
    assert "responses_patched False" in finished.stdout, output
    assert "Metering will NOT be active for OpenAI calls" not in output
    assert "Revenium LangChain metering is off" not in output


class _CallerState:
    pass


def _first_langchain_check_from_a_caller():
    from revenium_middleware.openai.langchain import _utils

    state = _CallerState()
    _utils._check_langchain_cached()
    return weakref.ref(state)


def test_a_missing_langchain_does_not_keep_the_first_callers_frames(monkeypatch):
    """BACK-4336: the cached ImportError must not pin the first caller's frames
    (and the stream it was metering) for the life of the process."""
    from revenium_middleware.openai.langchain import _utils

    monkeypatch.setattr(_utils, "_langchain_check_cache", None)
    monkeypatch.setitem(sys.modules, "langchain", None)

    caller_state = _first_langchain_check_from_a_caller()
    gc.collect()

    assert _utils._langchain_check_cache[0] is False
    assert caller_state() is None
