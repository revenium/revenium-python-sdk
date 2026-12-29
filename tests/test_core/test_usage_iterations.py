"""Pass records leave out the prompt and reply the main record already captured (BACK-4231).

With prompt capture on, a Claude call's main record stores the system prompt,
the input messages and the reply. An advisor or compaction pass record is a
copy of that record re-scoped to the pass, so without the clearing every such
call would store the prompt and reply once per pass.
"""
from types import SimpleNamespace

from revenium_middleware._core.usage_iterations import submit_iteration_records

CAPTURED_PROMPT = {
    "system_prompt": "SECRET SYSTEM",
    "input_messages": '[{"role": "user", "content": "hi"}]',
    "output_response": "REPLY",
    "prompts_truncated": False,
}
USAGE = {"iterations": [
    {"type": "message", "input_tokens": 10, "output_tokens": 5},
    {"type": "advisor_message", "model": "claude-opus-5", "input_tokens": 3, "output_tokens": 2},
    {"type": "compaction", "input_tokens": 4, "output_tokens": 1},
]}


def test_pass_records_leave_out_the_captured_prompt_and_reply():
    main_args = {"transaction_id": "msg_1", "model": "claude-sonnet-4-5", **CAPTURED_PROMPT}
    sent = []

    submit_iteration_records(lambda operation, payload, idempotency_key=None: sent.append(payload),
                             main_args, USAGE, None, "key-1")

    assert [record["operation_subtype"] for record in sent] == ["advisor_message", "compaction"]
    for record in sent:
        for field in CAPTURED_PROMPT:
            assert record[field] is None, (record["operation_subtype"], field)
    assert {field: main_args[field] for field in CAPTURED_PROMPT} == CAPTURED_PROMPT


PROVIDER_REPORTED_COST = {"input_token_cost": 0.00124, "output_token_cost": 2e-05, "total_cost": 0.00876}
TOKEN_PRICED = {"input_token_cost": None, "output_token_cost": None, "total_cost": None}


def _pass_records(main_args):
    sent = []
    submit_iteration_records(lambda operation, payload, idempotency_key=None: sent.append(payload),
                             main_args, USAGE, None, "key-1")
    return sent


def test_a_cost_the_provider_reported_is_stored_on_the_main_record_alone():
    """The provider's figure is the whole call's, so a pass record carrying it would count it again."""
    main_args = {"transaction_id": "msg_1", "model": "sonar", **PROVIDER_REPORTED_COST}

    passes = _pass_records(main_args)

    assert len(passes) == 2
    for record in passes:
        assert {field: record[field] for field in TOKEN_PRICED} == TOKEN_PRICED, record["operation_subtype"]
    assert sum(record["total_cost"] or 0 for record in [main_args, *passes]) == PROVIDER_REPORTED_COST["total_cost"]


def test_a_token_priced_call_gives_its_passes_the_same_fields_as_before():
    token_priced = _pass_records({"transaction_id": "msg_1", "model": "claude-sonnet-4-5", **TOKEN_PRICED})
    without_cost_fields = _pass_records({"transaction_id": "msg_1", "model": "claude-sonnet-4-5"})

    assert [{field: record[field] for field in TOKEN_PRICED} for record in token_priced] == [TOKEN_PRICED] * 2
    assert all(not set(TOKEN_PRICED) & set(record) for record in without_cost_fields)


ADVISOR_CALL = [
    {"type": "message", "input_tokens": 1021, "output_tokens": 26, "cache_read_input_tokens": 100},
    {"type": "advisor_message", "model": "claude-sonnet-5-5", "input_tokens": 2603, "output_tokens": 202,
     "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9},
    {"type": "message", "input_tokens": 1150, "output_tokens": 4},
]


def test_folded_totals_give_the_passes_and_the_tokens_to_take_out():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    passes, billed = passes_billed_apart(1021 + 2603 + 1150 + 100 + 7 + 9, 232, {"iterations": ADVISOR_CALL})

    assert passes == ADVISOR_CALL
    assert billed == IterationUsage(input_tokens=2603, output_tokens=202, cache_read_tokens=7,
                                    cache_creation_tokens=9)


def test_executor_only_totals_give_the_passes_and_nothing_to_take_out():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    passes, billed = passes_billed_apart(1021 + 1150 + 100, 30, ADVISOR_CALL)

    assert passes == ADVISOR_CALL
    assert billed == IterationUsage()


def test_unrecognised_totals_or_no_billed_pass_give_no_passes():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    no_billed_pass = [{"type": "message", "input_tokens": 2171, "output_tokens": 30}]
    assert passes_billed_apart(5000, 232, ADVISOR_CALL) == (None, IterationUsage())
    assert passes_billed_apart(2171, 30, no_billed_pass) == (None, IterationUsage())
    assert passes_billed_apart(2171, 30, {}) == (None, IterationUsage())


LITELLM_RAN_ITS_OWN_COMPACTION = {"iterations": (
    {"type": "compaction", "input_tokens": 1800, "output_tokens": 350},
    {"type": "message", "input_tokens": 7, "output_tokens": 3},
)}


def test_a_streams_tuple_of_passes_is_read_as_a_list_is():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    passes, billed = passes_billed_apart(4890, 232, SimpleNamespace(iterations=tuple(ADVISOR_CALL)))

    assert passes == tuple(ADVISOR_CALL)
    assert billed == IterationUsage(input_tokens=2603, output_tokens=202, cache_read_tokens=7,
                                    cache_creation_tokens=9)


def test_totals_that_leave_out_only_the_advisor_take_out_only_the_compaction():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    compaction = {"type": "compaction", "input_tokens": 1800, "output_tokens": 350, "cache_read_input_tokens": 5}
    call = [compaction, *ADVISOR_CALL]

    passes, billed = passes_billed_apart(4076, 380, call)

    assert passes == call
    assert billed == IterationUsage(input_tokens=1800, output_tokens=350, cache_read_tokens=5)


def test_an_advisor_that_names_no_model_is_taken_out_of_totals_that_hold_it():
    """LiteLLM 1.115 leaves an advisor out of its totals only when the pass names its model."""
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    call = [
        {"type": "message", "input_tokens": 1021, "output_tokens": 26},
        {"type": "advisor_message", "model": "claude-sonnet-5-5", "input_tokens": 2603, "output_tokens": 202},
        {"type": "advisor_message", "input_tokens": 500, "output_tokens": 40},
        {"type": "message", "input_tokens": 1150, "output_tokens": 4},
    ]

    passes, billed = passes_billed_apart(2671, 70, call)

    assert passes == call
    assert billed == IterationUsage(input_tokens=500, output_tokens=40)


def test_an_advisor_with_an_empty_model_name_is_left_in_totals_that_never_held_it():
    """LiteLLM asks whether the model is text, so an empty name counts as named."""
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    call = [
        {"type": "compaction", "input_tokens": 1800, "output_tokens": 350},
        {"type": "message", "input_tokens": 1021, "output_tokens": 26},
        {"type": "advisor_message", "model": "", "input_tokens": 500, "output_tokens": 40},
    ]

    passes, billed = passes_billed_apart(2821, 376, call)

    assert passes == call
    assert billed == IterationUsage(input_tokens=1800, output_tokens=350)


def test_a_compaction_litellm_ran_itself_is_not_billed_as_a_pass():
    from revenium_middleware._core.usage_iterations import IterationUsage, passes_billed_apart

    assert passes_billed_apart(7, 3, LITELLM_RAN_ITS_OWN_COMPACTION) == (None, IterationUsage())
