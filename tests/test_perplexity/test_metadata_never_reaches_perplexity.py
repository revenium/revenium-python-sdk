"""Revenium metadata never reaches Perplexity, in either form the README offers (BACK-4369).

Callers pass Revenium metadata as ``usage_metadata=`` or as
``extra_body={"usage_metadata": ...}``. On every Perplexity entry point the
SDK sees, the request Perplexity receives must hold neither, and a recorded
call must carry the metadata for its record and its spending-cap check.

Each import configuration runs once, in a fresh interpreter, with every
scenario below; the tests read its outcomes. Perplexity is an httpx
MockTransport that keeps every request body. Every request a Perplexity-bound client sends is checked, named or not.
"""
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

from entry_points.caps import breached_rule, scoped

SUBSCRIBER_EMAIL = "jane.doe@example.com"
SUBSCRIBER_ID = "sub-4369"
CREDENTIAL_VALUE = "made-up-credential-4369"
ORGANIZATION = "AcmeCorp4369"

PERPLEXITY_ONLY = "perplexity_only"
PERPLEXITY_FIRST = "perplexity_first"
OPENAI_FIRST = "openai_first"
OPENAI_ONLY = "openai_only"
IMPORTS = {
    PERPLEXITY_ONLY: ["revenium_middleware.perplexity"],
    PERPLEXITY_FIRST: ["revenium_middleware.perplexity", "revenium_middleware.openai"],
    OPENAI_FIRST: ["revenium_middleware.openai", "revenium_middleware.perplexity"],
    OPENAI_ONLY: ["revenium_middleware.openai"],
}
BOTH_ORDERS = [PERPLEXITY_FIRST, OPENAI_FIRST]
WITH_THE_PERPLEXITY_INTEGRATION = [PERPLEXITY_ONLY, PERPLEXITY_FIRST, OPENAI_FIRST]
WITH_THE_OPENAI_INTEGRATION = [PERPLEXITY_FIRST, OPENAI_FIRST, OPENAI_ONLY]

OPENAI_CLIENT_CALLS = (
    "responses_create", "async_responses_create", "responses_stream_true", "responses_stream_helper",
    "async_responses_stream_helper", "responses_parse", "async_responses_parse", "responses_raw",
    "async_responses_raw", "embeddings", "async_embeddings", "chat_create", "chat_parse", "async_chat_parse",
)
NATIVE_UNMETERED_CALLS = (
    "native_search", "async_native_search", "native_embeddings", "async_native_embeddings",
    "native_contextualized_embeddings", "async_native_contextualized_embeddings",
    "native_async_chat", "async_native_async_chat", "native_browser_session", "async_native_browser_session",
)
NATIVE_CALLS = ("native_chat", "async_native_chat", "native_responses", "async_native_responses") + \
    NATIVE_UNMETERED_CALLS
UNWRAPPED_OPENAI_CLIENT_CALLS = (
    "beta_responses_create", "async_beta_responses_create", "responses_compact", "async_responses_compact",
    "responses_input_tokens_count", "async_responses_input_tokens_count", "legacy_completions_create",
    "async_legacy_completions_create",
)
DEFINED_SINCE_OPENAI_2 = (
    "beta_responses_create", "async_beta_responses_create", "responses_compact", "async_responses_compact",
    "responses_input_tokens_count", "async_responses_input_tokens_count",
)
RAW_OPENAI_CLIENT_CALLS = ("raw_post", "async_raw_post")
GATEWAY_CHAT_CALLS = ("gateway_chat_create", "gateway_async_chat_create")
GATEWAY_EMBEDDINGS_CALLS = ("gateway_embeddings", "gateway_async_embeddings")
GATEWAY_CALLS = GATEWAY_CHAT_CALLS + GATEWAY_EMBEDDINGS_CALLS
RAW_NATIVE_CALLS = ("native_raw_post", "async_native_raw_post")
ABSENT = "absent"
PERPLEXITY_INTEGRATION_LOADED = "perplexity_integration_loaded"
FORMS = ("keyword", "extra_body")
OPENAI_ONLY_CALLS = ("responses_create", "responses_parse", "chat_parse", "embeddings")
RECORDED_RESPONSES_CALLS = ("responses_create", "async_responses_create", "responses_stream_true")
# The OpenAI client's stream() helpers take no extra keywords; only the openai
# integration wraps them, so without it the keyword form is refused before any request.
REFUSED_WITHOUT_THE_OPENAI_INTEGRATION = {"responses_stream_helper", "async_responses_stream_helper"}

_PROBE = textwrap.dedent("""
    import asyncio, copy, importlib, inspect, json, sys
    from unittest.mock import MagicMock, patch

    import httpx
    import pytest

    from entry_points.caps import record_cap_checks, seed_rules
    from entry_points.perplexity_cost import (
        ANSWER, PERPLEXITY_BASE_URL, PERPLEXITY_MODEL, _CHAT_BODY, _RESPONSES_BODY, _sse,
    )

    OPENAI_BASE_URL = "https://api.openai.com/v1"
    GATEWAY_BASE_URL = "https://llm-gw.example.com/perplexity/v1"
    PERPLEXITY_INTEGRATION_LOADED = "perplexity_integration_loaded"
    SETUP = json.loads(sys.argv[1])
    META = SETUP["metadata"]
    BODIES = []


    def _responses_events():
        in_progress = {**_RESPONSES_BODY, "status": "in_progress", "output": [], "usage": None}
        message = {"type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": []}
        empty_text = {"type": "output_text", "text": "", "annotations": []}
        return _sse([
            {"type": "response.created", "sequence_number": 0, "response": in_progress},
            {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": message},
            {"type": "response.content_part.added", "sequence_number": 2, "item_id": "msg_1", "output_index": 0,
             "content_index": 0, "part": empty_text},
            {"type": "response.output_text.delta", "sequence_number": 3, "item_id": "msg_1", "output_index": 0,
             "content_index": 0, "delta": ANSWER},
            {"type": "response.completed", "sequence_number": 4, "response": _RESPONSES_BODY},
        ])


    EMBEDDINGS_BODY = {"object": "list", "model": "pplx-embed-v1-0.6b",
                       "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                       "usage": {"prompt_tokens": 2, "total_tokens": 2}}
    OTHER_BODY = {"id": "x", "results": [], "status": "CREATED", "model": PERPLEXITY_MODEL, "created_at": 1760000000}


    def handler(request):
        body = request.content.decode() if request.content else ""
        BODIES.append(body)
        path = request.url.path
        if path.endswith("/responses"):
            if json.loads(body or "{}").get("stream"):
                return httpx.Response(200, content=_responses_events(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=_RESPONSES_BODY)
        if path.endswith("/chat/completions") and "/async/" not in path:
            return httpx.Response(200, json=_CHAT_BODY)
        if path.endswith("/embeddings"):
            return httpx.Response(200, json=EMBEDDINGS_BODY)
        return httpx.Response(200, json=OTHER_BODY)


    def openai_client(base_url=PERPLEXITY_BASE_URL):
        import openai
        return openai.OpenAI(base_url=base_url, api_key="stub", max_retries=0,
                             http_client=httpx.Client(transport=httpx.MockTransport(handler)))


    def async_openai_client(base_url=PERPLEXITY_BASE_URL):
        import openai
        return openai.AsyncOpenAI(base_url=base_url, api_key="stub", max_retries=0,
                                  http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


    def native_client():
        import perplexity
        return perplexity.Perplexity(api_key="stub", max_retries=0,
                                     http_client=httpx.Client(transport=httpx.MockTransport(handler)))


    def async_native_client():
        import perplexity
        return perplexity.AsyncPerplexity(api_key="stub", max_retries=0,
                                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


    MESSAGES = [{"role": "user", "content": "hi"}]
    RESPONSES = {"model": PERPLEXITY_MODEL, "input": "hi"}
    CHAT = {"model": PERPLEXITY_MODEL, "messages": MESSAGES}
    EMBEDDINGS = {"model": "pplx-embed-v1-0.6b", "input": "hi"}
    CONTEXTUALIZED = {"model": "pplx-embed-context-v1-0.6b", "input": [["hi"]]}
    ASYNC_CHAT = {"request": CHAT}


    def run(coroutine):
        return asyncio.run(coroutine)


    ABSENT = "absent"


    def settled(result):
        return run(result) if inspect.iscoroutine(result) else result


    def call_if_defined(client, path, **kwargs):
        method = client
        for name in path.split("."):
            method = getattr(method, name, None)
            if method is None:
                return ABSENT
        return settled(method(**kwargs))


    def raw_post(client, metadata):
        options = {"extra_json": metadata["extra_body"]} if "extra_body" in metadata else {}
        return settled(client.post("/anything", cast_to=httpx.Response, body={"model": PERPLEXITY_MODEL},
                                   options=options))


    def sync_stream_helper(**metadata):
        with openai_client().responses.stream(**RESPONSES, **metadata) as stream:
            list(stream)


    async def async_stream_helper(**metadata):
        async with async_openai_client().responses.stream(**RESPONSES, **metadata) as stream:
            [event async for event in stream]


    CALLS = {
        "responses_create": lambda m: openai_client().responses.create(**RESPONSES, **m),
        "async_responses_create": lambda m: run(async_openai_client().responses.create(**RESPONSES, **m)),
        "responses_stream_true": lambda m: list(openai_client().responses.create(stream=True, **RESPONSES, **m)),
        "responses_stream_helper": lambda m: sync_stream_helper(**m),
        "async_responses_stream_helper": lambda m: run(async_stream_helper(**m)),
        "responses_parse": lambda m: openai_client().responses.parse(**RESPONSES, **m),
        "async_responses_parse": lambda m: run(async_openai_client().responses.parse(**RESPONSES, **m)),
        "responses_raw": lambda m: openai_client().responses.with_raw_response.create(**RESPONSES, **m).parse(),
        "async_responses_raw": lambda m: run(
            async_openai_client().responses.with_raw_response.create(**RESPONSES, **m)),
        "embeddings": lambda m: openai_client().embeddings.create(**EMBEDDINGS, **m),
        "async_embeddings": lambda m: run(async_openai_client().embeddings.create(**EMBEDDINGS, **m)),
        "chat_create": lambda m: openai_client().chat.completions.create(**CHAT, **m),
        "chat_parse": lambda m: openai_client().chat.completions.parse(**CHAT, **m),
        "async_chat_parse": lambda m: run(async_openai_client().chat.completions.parse(**CHAT, **m)),
        "native_chat": lambda m: native_client().chat.completions.create(**CHAT, **m),
        "async_native_chat": lambda m: run(async_native_client().chat.completions.create(**CHAT, **m)),
        "native_responses": lambda m: native_client().responses.create(**RESPONSES, **m),
        "async_native_responses": lambda m: run(async_native_client().responses.create(**RESPONSES, **m)),
        "native_search": lambda m: native_client().search.create(query="hi", **m),
        "async_native_search": lambda m: run(async_native_client().search.create(query="hi", **m)),
        "native_embeddings": lambda m: native_client().embeddings.create(**EMBEDDINGS, **m),
        "async_native_embeddings": lambda m: run(async_native_client().embeddings.create(**EMBEDDINGS, **m)),
        "native_contextualized_embeddings": lambda m: native_client().contextualized_embeddings.create(
            **CONTEXTUALIZED, **m),
        "async_native_contextualized_embeddings": lambda m: run(
            async_native_client().contextualized_embeddings.create(**CONTEXTUALIZED, **m)),
        "native_async_chat": lambda m: native_client().async_.chat.completions.create(**ASYNC_CHAT, **m),
        "async_native_async_chat": lambda m: run(
            async_native_client().async_.chat.completions.create(**ASYNC_CHAT, **m)),
        "native_browser_session": lambda m: native_client().browser.sessions.create(**m),
        "async_native_browser_session": lambda m: run(async_native_client().browser.sessions.create(**m)),
        "plain_openai_responses_create": lambda m: openai_client("https://api.openai.com/v1").responses.create(
            **RESPONSES, **m),
        "beta_responses_create": lambda m: call_if_defined(openai_client(), "beta.responses.create", **RESPONSES, **m),
        "async_beta_responses_create": lambda m: call_if_defined(
            async_openai_client(), "beta.responses.create", **RESPONSES, **m),
        "responses_compact": lambda m: call_if_defined(openai_client(), "responses.compact", **RESPONSES, **m),
        "async_responses_compact": lambda m: call_if_defined(
            async_openai_client(), "responses.compact", **RESPONSES, **m),
        "responses_input_tokens_count": lambda m: call_if_defined(
            openai_client(), "responses.input_tokens.count", **RESPONSES, **m),
        "async_responses_input_tokens_count": lambda m: call_if_defined(
            async_openai_client(), "responses.input_tokens.count", **RESPONSES, **m),
        "legacy_completions_create": lambda m: call_if_defined(
            openai_client(), "completions.create", model=PERPLEXITY_MODEL, prompt="hi", **m),
        "async_legacy_completions_create": lambda m: call_if_defined(
            async_openai_client(), "completions.create", model=PERPLEXITY_MODEL, prompt="hi", **m),
        "raw_post": lambda m: raw_post(openai_client(), m),
        "async_raw_post": lambda m: raw_post(async_openai_client(), m),
        "native_raw_post": lambda m: raw_post(native_client(), m),
        "async_native_raw_post": lambda m: raw_post(async_native_client(), m),
        "plain_openai_raw_post": lambda m: raw_post(openai_client(OPENAI_BASE_URL), m),
        "gateway_chat_create": lambda m: openai_client(GATEWAY_BASE_URL).chat.completions.create(**CHAT, **m),
        "gateway_async_chat_create": lambda m: run(
            async_openai_client(GATEWAY_BASE_URL).chat.completions.create(**CHAT, **m)),
        "gateway_embeddings": lambda m: openai_client(GATEWAY_BASE_URL).embeddings.create(**EMBEDDINGS, **m),
        "gateway_async_embeddings": lambda m: run(
            async_openai_client(GATEWAY_BASE_URL).embeddings.create(**EMBEDDINGS, **m)),
    }


    def metadata_kwargs(form, metadata):
        if form == "keyword":
            return {"usage_metadata": copy.deepcopy(metadata)}
        return {"extra_body": {"usage_metadata": copy.deepcopy(metadata)}}


    def record_of(entry):
        subscriber = entry.kwargs.get("subscriber") or {}
        if not isinstance(subscriber, dict):
            subscriber = {key: getattr(subscriber, key, None) for key in ("id", "email")}
        return {"provider": entry.kwargs.get("provider"), "organization_name": entry.kwargs.get("organization_name"),
                "subscriber_id": subscriber.get("id"), "subscriber_email": subscriber.get("email")}


    monkeypatch = pytest.MonkeyPatch()
    checks = record_cap_checks(monkeypatch)
    recorder = MagicMock()
    with patch("revenium_middleware._core.metering.client", recorder):
        for module in SETUP["imports"]:
            importlib.import_module(module)
        from revenium_middleware._core.metering_pool import wait_until_idle

        sent = recorder.ai.create_completion.call_args_list
        outcomes = {}
        for scenario in SETUP["scenarios"]:
            scope = pytest.MonkeyPatch()
            scope.delenv("REVENIUM_CIRCUIT_BREAKER_ENABLED", raising=False)
            scope.delenv("REVENIUM_SELECTIVE_METERING", raising=False)
            if scenario["rules"]:
                seed_rules(scope, *scenario["rules"])
            if scenario["selective"]:
                scope.setenv("REVENIUM_SELECTIVE_METERING", "true")
            records_before, checks_before, bodies_before = len(sent), len(checks), len(BODIES)
            errors = []
            shared = scenario.get("shared_kwargs")
            for kwargs in ([shared] * scenario["repeat"] if shared is not None
                           else [metadata_kwargs(scenario["form"], META)] * scenario["repeat"]):
                try:
                    result = CALLS[scenario["call"]](kwargs)
                    errors.append(ABSENT if result is ABSENT else None)
                except Exception as exc:
                    errors.append(type(exc).__name__)
            wait_until_idle(10.0)
            scope.undo()
            outcomes[scenario["name"]] = {
                "errors": errors,
                "bodies": BODIES[bodies_before:],
                "records": [record_of(entry) for entry in sent[records_before:]],
                "cap_checks": len(checks) - checks_before,
                "shared_kwargs_after": shared,
            }
    outcomes[PERPLEXITY_INTEGRATION_LOADED] = "revenium_middleware.perplexity" in sys.modules
    print(json.dumps(outcomes))
""")

METADATA = {
    "subscriber": {"id": SUBSCRIBER_ID, "email": SUBSCRIBER_EMAIL,
                   "credential": {"name": "prod-key", "value": CREDENTIAL_VALUE}},
    "organizationName": ORGANIZATION,
}
WITHOUT_METADATA = {"search_mode": "web"}
BREACHED_FOR_THE_SUBSCRIBER = breached_rule(4369, scoped("SUBSCRIBER", "IS", SUBSCRIBER_EMAIL))
ALLOWING = breached_rule(4369, scoped("AGENT", "IS", "nobody"))


def _scenario(name, call, form="extra_body", rules=(), selective=False, repeat=1, **extra):
    return {"name": name, "call": call, "form": form, "rules": list(rules), "selective": selective,
            "repeat": repeat, **extra}


def _scenarios():
    scenarios = [_scenario(f"leak:{form}:{call}", call, form)
                 for form in FORMS for call in OPENAI_CLIENT_CALLS + NATIVE_CALLS]
    scenarios += [_scenario(f"cap:{call}", call, rules=[BREACHED_FOR_THE_SUBSCRIBER])
                  for call in RECORDED_RESPONSES_CALLS]
    scenarios += [_scenario(f"selective_cap:{call}", call, rules=[BREACHED_FOR_THE_SUBSCRIBER], selective=True)
                  for call in ("responses_create", "responses_parse", "embeddings")]
    scenarios += [_scenario(f"selective:{call}", call, selective=True) for call in ("responses_create", "embeddings")]
    scenarios += [_scenario(f"native_guard:{call}", call, rules=[ALLOWING]) for call in NATIVE_UNMETERED_CALLS]
    scenarios.append(_scenario("plain_openai", "plain_openai_responses_create"))
    conflicting = {"usage_metadata": {"organizationName": "K"},
                   "extra_body": {"usage_metadata": {**METADATA, "organizationName": "E"}}}
    scenarios.append(_scenario("keyword_wins:create", "responses_create", shared_kwargs=conflicting))
    scenarios.append(_scenario("keyword_wins:stream_helper", "responses_stream_helper", shared_kwargs=conflicting))
    scenarios.append(_scenario("reused_extra_body", "responses_create", repeat=2,
                               shared_kwargs={"extra_body": {"usage_metadata": METADATA}}))
    scenarios += [_scenario(f"leak:extra_body:{call}", call) for call in UNWRAPPED_OPENAI_CLIENT_CALLS]
    scenarios += [_scenario(f"raw:{call}", call, shared_kwargs={"extra_body": {"usage_metadata": METADATA}})
                  for call in RAW_OPENAI_CLIENT_CALLS + RAW_NATIVE_CALLS + ("plain_openai_raw_post",)]
    scenarios += [_scenario(f"raw_without_metadata:{call}", call, shared_kwargs={"extra_body": WITHOUT_METADATA})
                  for call in RAW_OPENAI_CLIENT_CALLS + RAW_NATIVE_CALLS]
    scenarios += [_scenario(f"gateway:{call}", call) for call in GATEWAY_CALLS]
    scenarios += [_scenario(f"gateway_cap:{call}", call, rules=[BREACHED_FOR_THE_SUBSCRIBER]) for call in GATEWAY_CALLS]
    return scenarios


def _run_probe(config):
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1]),
           "REVENIUM_METERING_API_KEY": "hak_test_perplexity_metadata",
           "REVENIUM_METERING_BASE_URL": "http://127.0.0.1:9"}
    setup = json.dumps({"imports": IMPORTS[config], "metadata": METADATA, "scenarios": _scenarios()})
    completed = subprocess.run([sys.executable, "-c", _PROBE, setup],
                               capture_output=True, text=True, timeout=600, env=env)
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


_OUTCOMES = {}


@pytest.fixture(scope="module")
def outcomes():
    def of(config):
        if config not in _OUTCOMES:
            _OUTCOMES[config] = _run_probe(config)
        return _OUTCOMES[config]
    return of


def _leaks(body):
    return [marker for marker in ("usage_metadata", SUBSCRIBER_EMAIL, CREDENTIAL_VALUE) if marker in body]


def _assert_clean(outcome, label):
    assert outcome["bodies"], f"{label}: no request reached Perplexity"
    for body in outcome["bodies"]:
        assert _leaks(body) == [], f"{label} sent {_leaks(body)} to Perplexity"


def _assert_recorded_with_the_subscriber(outcome, label, organization=ORGANIZATION):
    assert outcome["errors"] == [None] * len(outcome["errors"]), label
    assert len(outcome["records"]) == len(outcome["errors"]), label
    for record in outcome["records"]:
        assert record["subscriber_email"] == SUBSCRIBER_EMAIL, label
        assert record["subscriber_id"] == SUBSCRIBER_ID, label
        assert record["organization_name"] == organization, label


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("config", WITH_THE_PERPLEXITY_INTEGRATION)
def test_no_perplexity_request_carries_revenium_metadata(outcomes, config, form):
    result = outcomes(config)

    for call in OPENAI_CLIENT_CALLS + NATIVE_CALLS:
        outcome = result[f"leak:{form}:{call}"]
        label = f"{config} {form} {call}"
        if form == "keyword" and config == PERPLEXITY_ONLY and call in REFUSED_WITHOUT_THE_OPENAI_INTEGRATION:
            assert outcome["errors"] == ["TypeError"], label
            assert outcome["bodies"] == [], label
            continue
        assert outcome["errors"] == [None], f"{label}: {outcome['errors']}"
        _assert_clean(outcome, label)


@pytest.mark.parametrize("form", ["extra_body"])
def test_openai_only_perplexity_bound_calls_carry_no_revenium_metadata(outcomes, form):
    result = outcomes(OPENAI_ONLY)

    for call in OPENAI_ONLY_CALLS:
        outcome = result[f"leak:{form}:{call}"]
        assert outcome["errors"] == [None], call
        _assert_clean(outcome, call)


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_responses_call_with_metadata_in_extra_body_is_recorded_with_its_subscriber_and_organization(
        outcomes, config):
    result = outcomes(config)

    for call in RECORDED_RESPONSES_CALLS:
        outcome = result[f"leak:extra_body:{call}"]
        _assert_recorded_with_the_subscriber(outcome, call)
        assert [record["provider"] for record in outcome["records"]] == ["PERPLEXITY"], call


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_breached_subscriber_cap_refuses_a_responses_call_with_metadata_in_extra_body(outcomes, config):
    result = outcomes(config)

    for call in RECORDED_RESPONSES_CALLS:
        outcome = result[f"cap:{call}"]
        assert outcome["errors"] == ["BudgetExceededError"], call
        assert outcome["records"] == [], call
        assert outcome["bodies"] == [], call


@pytest.mark.parametrize("config", WITH_THE_OPENAI_INTEGRATION)
def test_a_breached_subscriber_cap_refuses_a_selectively_unmetered_responses_call_with_metadata_in_extra_body(
        outcomes, config):
    result = outcomes(config)

    for call in ("responses_create", "responses_parse", "embeddings"):
        outcome = result[f"selective_cap:{call}"]
        assert outcome["errors"] == ["BudgetExceededError"], call
        assert outcome["records"] == [], call
        assert outcome["bodies"] == [], call


@pytest.mark.parametrize("config", BOTH_ORDERS)
def test_openai_client_embeddings_to_perplexity_record_the_extra_body_subscriber(outcomes, config):
    result = outcomes(config)

    for call in ("embeddings", "async_embeddings"):
        _assert_recorded_with_the_subscriber(result[f"leak:extra_body:{call}"], call)


@pytest.mark.parametrize("config", BOTH_ORDERS)
def test_selectively_unmetered_perplexity_calls_carry_no_revenium_metadata(outcomes, config):
    result = outcomes(config)

    for call in ("responses_create", "embeddings"):
        outcome = result[f"selective:{call}"]
        assert outcome["errors"] == [None], call
        assert outcome["records"] == [], call
        _assert_clean(outcome, call)


@pytest.mark.parametrize("config", list(IMPORTS))
def test_keyword_metadata_wins_over_extra_body_on_perplexity_responses(outcomes, config):
    result = outcomes(config)

    scenarios = ["keyword_wins:create"]
    if config != PERPLEXITY_ONLY:
        scenarios.append("keyword_wins:stream_helper")
    for scenario in scenarios:
        outcome = result[scenario]
        _assert_recorded_with_the_subscriber(outcome, scenario, organization="K")
        _assert_clean(outcome, scenario)


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_reused_extra_body_dict_keeps_its_metadata_across_perplexity_responses_calls(outcomes, config):
    outcome = outcomes(config)["reused_extra_body"]

    _assert_recorded_with_the_subscriber(outcome, "reused_extra_body")
    assert len(outcome["records"]) == 2
    _assert_clean(outcome, "reused_extra_body")
    assert outcome["shared_kwargs_after"] == {"extra_body": {"usage_metadata": METADATA}}


def test_native_calls_the_sdk_does_not_meter_send_no_record(outcomes):
    result = outcomes(PERPLEXITY_ONLY)

    for call in NATIVE_UNMETERED_CALLS:
        outcome = result[f"native_guard:{call}"]
        assert outcome["errors"] == [None], call
        assert outcome["records"] == [], call
        assert outcome["cap_checks"] == 0, call


def test_a_native_client_with_only_the_openai_integration_sends_no_revenium_metadata(outcomes):
    result = outcomes(OPENAI_ONLY)

    assert result[PERPLEXITY_INTEGRATION_LOADED] is False
    for call in NATIVE_CALLS:
        outcome = result[f"leak:extra_body:{call}"]
        assert outcome["errors"] == [None], f"{call}: {outcome['errors']}"
        _assert_clean(outcome, call)
        assert outcome["records"] == [], call
        assert outcome["cap_checks"] == 0, call

        refused = result[f"leak:keyword:{call}"]
        assert refused["errors"] == ["TypeError"], call
        assert refused["bodies"] == [], call


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_plain_openai_responses_call_keeps_extra_body_untouched(outcomes, config):
    outcome = outcomes(config)["plain_openai"]

    assert outcome["errors"] == [None]
    assert [json.loads(body) for body in outcome["bodies"]] == [
        {"model": "sonar", "input": "hi", "usage_metadata": METADATA}]


def _installed_openai_major():
    import openai
    return int(openai.__version__.split(".")[0])


@pytest.mark.parametrize("config", list(IMPORTS))
def test_unwrapped_perplexity_bound_openai_calls_send_no_revenium_metadata(outcomes, config):
    result = outcomes(config)

    for call in UNWRAPPED_OPENAI_CLIENT_CALLS:
        outcome = result[f"leak:extra_body:{call}"]
        label = f"{config} {call}"
        if outcome["errors"] == [ABSENT]:
            assert call not in DEFINED_SINCE_OPENAI_2 or _installed_openai_major() < 2, \
                f"{label}: the openai under test should define this call"
            continue
        _assert_clean(outcome, label)


@pytest.mark.parametrize("config", list(IMPORTS))
def test_any_request_a_perplexity_client_sends_carries_no_revenium_metadata(outcomes, config):
    result = outcomes(config)

    for call in RAW_OPENAI_CLIENT_CALLS + RAW_NATIVE_CALLS:
        outcome = result[f"raw:{call}"]
        label = f"{config} {call}"
        assert outcome["errors"] == [None], f"{label}: {outcome['errors']}"
        _assert_clean(outcome, label)
        assert outcome["shared_kwargs_after"] == {"extra_body": {"usage_metadata": METADATA}}, label


@pytest.mark.parametrize("config", WITH_THE_PERPLEXITY_INTEGRATION)
def test_a_native_request_without_revenium_metadata_goes_out_as_it_would_without_the_sdk(outcomes, config):
    without_the_perplexity_integration = outcomes(OPENAI_ONLY)
    result = outcomes(config)

    for call in RAW_NATIVE_CALLS:
        scenario = f"raw_without_metadata:{call}"
        assert result[scenario]["errors"] == [None], call
        assert result[scenario]["bodies"] == without_the_perplexity_integration[scenario]["bodies"], call
        assert [json.loads(body) for body in result[scenario]["bodies"]] == [
            {"model": "sonar", **WITHOUT_METADATA}], call


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_perplexity_bound_raw_post_without_revenium_metadata_keeps_its_extra_body(outcomes, config):
    result = outcomes(config)

    for call in RAW_OPENAI_CLIENT_CALLS:
        outcome = result[f"raw_without_metadata:{call}"]
        assert outcome["errors"] == [None], call
        assert [json.loads(body) for body in outcome["bodies"]] == [{"model": "sonar", **WITHOUT_METADATA}], call


@pytest.mark.parametrize("config", list(IMPORTS))
def test_a_plain_openai_raw_post_keeps_extra_body_untouched(outcomes, config):
    outcome = outcomes(config)["raw:plain_openai_raw_post"]

    assert outcome["errors"] == [None]
    assert [json.loads(body) for body in outcome["bodies"]] == [{"model": "sonar", "usage_metadata": METADATA}]


@pytest.mark.parametrize("config", WITH_THE_OPENAI_INTEGRATION)
def test_a_gateway_path_naming_perplexity_records_the_extra_body_subscriber_under_openai(outcomes, config):
    """The OpenAI integration meters such a client as OpenAI's, and its transport strips the metadata the call
    carries in ``extra_body``, so the integration reads it there before the strip."""
    result = outcomes(config)

    for call in GATEWAY_CALLS:
        outcome = result[f"gateway:{call}"]
        _assert_recorded_with_the_subscriber(outcome, call)
        assert [record["provider"] for record in outcome["records"]] == ["OPENAI"], call
        _assert_clean(outcome, call)


@pytest.mark.parametrize("config", WITH_THE_OPENAI_INTEGRATION)
def test_a_breached_subscriber_cap_refuses_a_gateway_call_with_metadata_in_extra_body(outcomes, config):
    result = outcomes(config)

    for call in GATEWAY_CALLS:
        outcome = result[f"gateway_cap:{call}"]
        assert outcome["errors"] == ["BudgetExceededError"], call
        assert outcome["records"] == [], call
        assert outcome["bodies"] == [], call


def test_with_only_the_perplexity_integration_a_gateway_chat_call_records_the_extra_body_subscriber(outcomes):
    result = outcomes(PERPLEXITY_ONLY)

    for call in GATEWAY_CHAT_CALLS:
        outcome = result[f"gateway:{call}"]
        _assert_recorded_with_the_subscriber(outcome, call)
        assert [record["provider"] for record in outcome["records"]] == ["PERPLEXITY"], call
        _assert_clean(outcome, call)
        refused = result[f"gateway_cap:{call}"]
        assert (refused["errors"], refused["records"], refused["bodies"]) == (["BudgetExceededError"], [], []), call


def test_with_only_the_perplexity_integration_gateway_embeddings_send_no_metadata_and_no_record(outcomes):
    """Nothing meters an embeddings call there; its metadata is still kept off the request."""
    result = outcomes(PERPLEXITY_ONLY)

    for call in GATEWAY_EMBEDDINGS_CALLS:
        outcome = result[f"gateway:{call}"]
        assert outcome["errors"] == [None], call
        assert outcome["records"] == [], call
        _assert_clean(outcome, call)
