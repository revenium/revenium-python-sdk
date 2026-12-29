"""Bodies of a successful enforcement-rules reply that hold no list of rules, and a limit that refuses calls."""

NO_LIST_REPLIES = {
    "absent": {},
    "text": {"rules": "none"},
    "object": {"rules": {"1": {"ruleId": 1}}},
    "null": {"rules": None},
    "number": {"rules": 7},
}

OVER_LIMIT = {
    "ruleId": 1,
    "name": "limit-1",
    "threshold": 1.0,
    "currentValue": 2.5,
    "windowEnd": "2999-01-01T00:00:00Z",
    "action": "BLOCK",
    "breached": True,
    "shadowMode": False,
}
