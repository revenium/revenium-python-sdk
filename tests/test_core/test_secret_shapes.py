"""The error-text cleaner and the captured-prompt masker hide the same secret shapes."""

import json
import time

import pytest

from revenium_middleware._core.log_sanitize import redact_error_text
from revenium_middleware._core.prompt_extraction import sanitize_credentials
from revenium_middleware._core.secret_shapes import SECRET_LABEL_ENDINGS
from secret_samples import CARD_GROUPS, PROMPT_REDACTED, SAMPLES


@pytest.mark.parametrize("sample", SAMPLES.values(), ids=SAMPLES.keys())
def test_error_cleaner_and_prompt_masker_hide_the_same_shapes(sample):
    assert redact_error_text(f"failed with {sample.value} today", 2048) == "failed with [REDACTED] today"
    assert sanitize_credentials(f"use {sample.value} today") == f"use {sample.prompt_masked} today"


def test_every_shared_shape_has_a_sample():
    from revenium_middleware._core.secret_shapes import SECRET_SHAPES

    sampled = {sample.shape for sample in SAMPLES.values()} - {"json_web_token"}
    assert sampled == {shape.name for shape in SECRET_SHAPES}


def test_both_maskers_use_the_one_shared_shape_list():
    from revenium_middleware._core import log_sanitize, prompt_extraction, secret_shapes

    assert log_sanitize.SECRET_SHAPES is secret_shapes.SECRET_SHAPES
    assert prompt_extraction.SECRET_SHAPES is secret_shapes.SECRET_SHAPES


CARD = "".join(CARD_GROUPS)
SPACED_CARD = " ".join(CARD_GROUPS)
CARD_IN_SENTENCES = {
    "plain_before_period": (f"Please use {CARD}.", "Please use {}."),
    "spaced_before_period": (f"{SPACED_CARD}.", "{}."),
    "plain_before_cvv": (f"card {CARD} 123 ok", "card {} 123 ok"),
    "plain_before_expiry": (f"card {CARD} 12/27 ok", "card {} 12/27 ok"),
    "spaced_before_expiry": (f"card {SPACED_CARD} 12/27 ok", "card {} 12/27 ok"),
    "spaced_before_cvv": (f"card {SPACED_CARD} 123 ok", "card {} 123 ok"),
}


@pytest.mark.parametrize("text, expected", CARD_IN_SENTENCES.values(), ids=CARD_IN_SENTENCES.keys())
def test_card_followed_by_a_period_expiry_or_cvv_is_hidden_by_both_maskers(text, expected):
    """BACK-4359: a sentence period, an expiry or a CVV after a card left the card readable."""
    assert redact_error_text(text, 2048) == expected.format("[REDACTED]")
    assert sanitize_credentials(text) == expected.format(PROMPT_REDACTED)


@pytest.mark.parametrize("text", [
    f"id 1.{CARD} kept",
    f"value {CARD}.5 kept",
    f"groups {SPACED_CARD} 1111 kept",
    f"groups 1111 {SPACED_CARD} kept",
])
def test_card_digits_inside_a_longer_number_are_kept_by_both_maskers(text):
    """BACK-4359: a decimal part or a further four-digit group still means a longer number, not a card."""
    assert redact_error_text(text, 2048) == text
    assert sanitize_credentials(text) == text


def test_url_password_with_an_empty_user_name_is_hidden_by_both_maskers():
    """BACK-4368: redis://:password@host kept its password."""
    secret = "FAKE" + "s3cretpass"
    text = f"connect redis://:{secret}@cache.internal:6379/0 failed"

    assert secret not in redact_error_text(text, 2048)
    assert sanitize_credentials(text) == f"connect redis://:{PROMPT_REDACTED}@cache.internal:6379/0 failed"


@pytest.mark.parametrize("control, escape", [("\n", "\\n"), ("\t", "\\t"), ("\r", "\\r")])
@pytest.mark.parametrize("sample", ["openai", "openai_project", "aws_access_key_id", "github_personal"])
def test_key_after_a_serialized_escape_is_hidden_by_both_maskers(control, escape, sample):
    """BACK-4359: in JSON-escaped or repr text a key on its own line follows a literal backslash escape."""
    value = SAMPLES[sample].value
    error_repr = repr(ValueError(f"bad config:{control}{value}"))

    assert escape + value in error_repr
    assert value not in redact_error_text(error_repr, 2048)
    assert sanitize_credentials(f"config:{escape}{value} done") == f"config:{escape}{SAMPLES[sample].prompt_masked} done"


@pytest.mark.parametrize("escape", ["\\n", "\\r", "\\t"])
def test_card_after_a_serialized_escape_is_hidden_by_both_maskers(escape):
    """BACK-4359: the letter of a literal backslash escape is not a card digit or letter run before the card."""
    assert CARD not in redact_error_text(f"config:{escape}{CARD} done", 2048)
    assert sanitize_credentials(f"config:{escape}{CARD} done") == f"config:{escape}{PROMPT_REDACTED} done"


BASIC_VALUE = "dXNlcjpwYXNzd29yZA=="


@pytest.mark.parametrize("escape", ["\\n", "\\r", "\\t"])
def test_basic_credentials_after_a_serialized_escape_are_hidden_by_both_maskers(escape):
    """BACK-4359: a Basic credential on its own line follows a literal backslash escape."""
    text = f"config:{escape}Basic {BASIC_VALUE} done"

    assert BASIC_VALUE not in redact_error_text(text, 2048)
    assert BASIC_VALUE not in sanitize_credentials(text)


@pytest.mark.parametrize("ending", SECRET_LABEL_ENDINGS)
def test_every_prompt_masker_label_ending_is_redacted_in_error_text(ending):
    """BACK-4359: the error cleaner draws its label names from the prompt masker's label endings."""
    secret = "FAKE" + "hunter2hunter2"
    for label in (ending, f"db_{ending}", ending.upper()):
        assert secret not in redact_error_text(f"rejected {label}={secret} today", 2048), label
        assert secret not in redact_error_text(f'rejected {{"{label}": "{secret}"}}', 2048), label


LONG_TEXT_LENGTH = 50000
LONG_TEXTS = {
    "pem_headers": ("-----BEGIN " + "PRIVATE KEY-----") * (LONG_TEXT_LENGTH // 27),
    "pem_body_without_end": "-----BEGIN " + "PRIVATE KEY-----\n" + "A" * LONG_TEXT_LENGTH,
    "pem_partial_headers": "-----BEGIN RSA " * (LONG_TEXT_LENGTH // 15),
    "escaped_line_starts": "\\nsk-" * (LONG_TEXT_LENGTH // 5),
    "card_groups_with_periods": "4111 1111 1111 1111." * (LONG_TEXT_LENGTH // 20),
    "url_starts_without_user": "://:" * (LONG_TEXT_LENGTH // 4),
}


@pytest.mark.parametrize("text", LONG_TEXTS.values(), ids=LONG_TEXTS.keys())
def test_shared_shapes_are_fast_on_long_text(text):
    from revenium_middleware._core.secret_shapes import SECRET_SHAPES, URL_USERINFO_PASSWORD, mask_secret_shapes

    started = time.perf_counter()
    mask_secret_shapes(text, SECRET_SHAPES, lambda kept: "")
    URL_USERINFO_PASSWORD.sub("", text)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5, elapsed


def test_card_number_stored_as_a_json_number_is_redacted():
    """BACK-4577: the Go SDK masks a card number held in a JSON number; Python kept it."""
    assert json.loads(sanitize_credentials('{"card": 4111111111111111, "qty": 2}')) == {
        "card": PROMPT_REDACTED, "qty": 2}
    assert json.loads(sanitize_credentials("[4111111111111111]")) == [PROMPT_REDACTED]
    assert json.loads(sanitize_credentials('{"card": 4111111111111111.0}')) == {"card": PROMPT_REDACTED}


@pytest.mark.parametrize("text", ['{"order": 4111111111111112}', '{"qty": 2, "price": 19.99}',
                                  '{"ratio": 4111111111111111.5}'])
def test_json_number_that_is_no_card_is_kept(text):
    assert sanitize_credentials(text) == text


@pytest.mark.parametrize("text, expected", [
    ("Authorization: token 0123456789abcdef0123456789abcdef01234567", "Authorization: token ***REDACTED***"),
    ("apikey abcdefghij1234567890extra", "apikey ***REDACTED***"),
    ('api_key "sk1234567890abcdefghijklmnop"', 'api_key "***REDACTED***"'),
    ("ACCESS_TOKEN_ abcdefghij1234567890extra", "ACCESS_TOKEN_ ***REDACTED***"),
    ("my github credentials 'abcdefghij1234567890extra' here", "my github credentials '***REDACTED***' here"),
    ("the session token sessionManagerRefreshHandlerV2", "the session token ***REDACTED***"),
])
def test_token_or_key_separated_only_by_a_space_or_quote_is_redacted(text, expected):
    """BACK-4577: ported from Go's TestSanitizeCredentials_MasksATokenOrKeySeparatedOnlyBySpace.

    An identifier of 20 or more characters after the word token is masked too,
    as in Go; that false positive is accepted.
    """
    assert sanitize_credentials(text) == expected


@pytest.mark.parametrize("text", [
    "password reset successful",
    "the access token expired",
    "secret ingredient is basil",
    "password abcdefghij1234567890extra",
    "the api key is short",
    "tokenizer abcdefghij1234567890extra",
    "FAL_KEY 0f1e2d3c-4b5a-6978-8a9b-0c1d2e3f4a5b",
])
def test_prose_or_a_label_that_needs_a_colon_is_kept(text):
    """BACK-4577: password labels still need ':' or '=', and a short value after key or token is kept."""
    assert sanitize_credentials(text) == text


def test_json_array_of_small_numbers_masks_as_fast_as_without_the_card_check(monkeypatch):
    """BACK-4577: the card check on JSON numbers must not slow a numeric prompt down."""
    from revenium_middleware._core import prompt_extraction
    from revenium_middleware._core.config import Config

    numbers = []
    while len(json.dumps(numbers)) < Config.MAX_PROMPT_LENGTH:
        numbers.append(len(numbers) % 1000)
    text = json.dumps(numbers)

    def best_of_five():
        timings = []
        for _ in range(5):
            started = time.perf_counter()
            sanitize_credentials(text)
            timings.append(time.perf_counter() - started)
        return min(timings)

    checked = best_of_five()
    monkeypatch.setattr(prompt_extraction, "_could_be_a_card_number", lambda text: False)
    unchecked = best_of_five()

    assert checked < 2 * unchecked, (checked, unchecked)


def test_spaced_label_pass_is_fast_on_repeated_secret_words():
    text = "token " * (200_000 // len("token "))
    started = time.perf_counter()
    sanitize_credentials(text)

    assert time.perf_counter() - started < 1.0
