"""A fake API key and the names of its parts that a text can give away."""

FAKE_KEY = "fake_key_notatenant_notasecret"
FAKE_KEY_PARTS = {"tenant part": "notatenant", "secret part": "notasecret"}
SCOPED_FAKE_KEY = "_".join(("rev", "sk", *FAKE_KEY_PARTS.values()))


def leaked_key_parts(text, parts=FAKE_KEY_PARTS):
    return [name for name, part in parts.items() if part in text]
