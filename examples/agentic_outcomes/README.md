# Agentic Outcomes — Example Pack

## What you need

A **write-scope key** (`rev_sk_...`). Outcome reporting is a write operation, and metering keys (`rev_mk_`) return 403 on outcome calls by design. A team ID is optional when your account has one team; set `REVENIUM_TEAM_ID` when it has more.

Get your key at [revenium.readme.io](https://revenium.readme.io/).

## How it works

Three SDK calls per job:

```python
from revenium_middleware.agentic_outcomes import AgenticOutcomeClient, AgenticOutcomeSettings

client = AgenticOutcomeClient(AgenticOutcomeSettings(api_key="rev_sk_..."))

client.emit_completion({...})   # one per LLM call — see common.py for payload shape
client.emit_tool_event({...})   # one per tool step — see common.py for payload shape
client.report_outcome("job-id", {
    "outcomeType": "CONVERTED",
    "outcomeValue": 4200.00,
    "executionStatus": "SUCCESS",  # one of: SUCCESS, FAILED, CANCELLED
})
client.close()
```

If one of your tool steps stands for a person's time, register its tool first. See [People's time](#peoples-time).

## People's time

ROI shows a tool's cost as Human only when the tool's type is Human. Every other type counts as a tool cost. The type belongs to the registered tool, and a tool event cannot carry it. The first event for an unknown tool registers that tool as Custom, so register a tool for people's time before you send its first event:

```bash
curl -X POST https://api.revenium.ai/profitstream/v2/api/tools \
  -H "x-api-key: $REVENIUM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"teamId": "<your team id>", "toolId": "human_escalation", "name": "human_escalation", "toolType": "HUMAN", "enabled": true}'
```

The SDK has no method for this request. See the [Tools endpoints](https://revenium.readme.io/reference/get_tool).

The example scripts send this request for `human_escalation` before the first job, and stop without sending anything if it fails. For your own step, add `tool_type="HUMAN"` to its `ToolStep`.

- **Your account has more than one team:** set `REVENIUM_TEAM_ID` to the API key's team. Otherwise the tool can be registered in one team while its charges go to another.
- **You ran an older copy of these scripts:** your team already has `human_escalation` as Custom. The scripts leave it as it is and print a warning. Change its type to Human once, under **Billing & pricing > Cost Sources**, **Tools** tab. Charges already recorded keep the type they had.

## Economics, baselines and period facts

Job-type economics and period facts use the same write key as outcomes. Keep a
separate metering key only when your application also needs AI telemetry. If a
registered job type has `monetization.valuePerUnit`, that computed value wins
over `outcomeValue`; they are never summed.

```python
from revenium_middleware import (
    Baseline, JobTypeEconomics, PeriodFactEntry, create_baseline,
    report_period_facts, upsert_job_type_economics,
)

upsert_job_type_economics("claim", JobTypeEconomics(
    unit_metric_key="completed_claims", unit_label="claim",
    metrics=[
        {
            "key": "completed_claims", "type": "COUNT",
            "direction": "HIGHER_IS_BETTER", "aggregation": "SUM",
            "resolution": "PER_JOB",
        },
        {
            "key": "claims_processed", "type": "COUNT",
            "direction": "HIGHER_IS_BETTER", "aggregation": "SUM",
            "resolution": "PERIOD",
        },
    ],
    dimensions=[{"key": "region", "allowedValues": ["us", "ca"]}],
    monetization={
        "metricKey": "completed_claims", "valuePerUnit": 4.25,
        "currency": "USD", "category": "COST_AVOIDED", "basis": "REALIZED",
    },
))
create_baseline("claim", Baseline(
    effective_from="2026-08-01T00:00:00Z", cost_per_unit=4.25, currency="USD",
))
report_period_facts("claim", [PeriodFactEntry(
    period_start="2026-08-01T00:00:00Z", period_end="2026-09-01T00:00:00Z",
    dimension_key="region", dimension_value="us",
    key="claims_processed", value=1280,
)])
```

Job economics currency values must be USD. `effective_from` is the only
required field on a baseline. Omit baseline and fact attribution fields to use
the server defaults. Set them only when you need
an explicit override. Metric directions are `HIGHER_IS_BETTER`
or `LOWER_IS_BETTER`. Re-appending a fact for a period, dimension and key that
already has one supersedes it, and the server requires `reason=` when it
does.

The Job is created implicitly when the first metric for that `agenticJobId` is ingested. Call `client.create_job("job-id")` explicitly only when you need to register the agent run before any metric (e.g. long-running workflows where the outcome may report before any LLM call).

The SDK wraps these API calls:

| SDK method | API reference |
|---|---|
| `create_job` / `report_outcome` | [revenium.readme.io](https://revenium.readme.io/) |
| `emit_completion` | [Meter AI Completion](https://revenium.readme.io/reference/meter_ai_completion) |
| `emit_tool_event` | [Meter Tool Event](https://revenium.readme.io/reference/meter_tool_event) |

The example scripts wrap this in a simulation engine — configurable timing, failure rates, and outcome distributions — to generate realistic demo data. That's all they do.

## Run from the command line

The example scripts (`sales.py`, `coding.py`, `support.py`) live in this
[directory](https://github.com/revenium/revenium-python-sdk/tree/main/examples/agentic_outcomes),
not on PyPI. Clone the repo, install the SDK, then run the loader.

```bash
git clone https://github.com/revenium/revenium-python-sdk.git
cd revenium-python-sdk/examples/agentic_outcomes

pip install revenium-python-sdk

export REVENIUM_API_KEY=rev_sk_...
# export REVENIUM_API_BASE_URL=https://api.revenium.ai   # optional, the default
# export REVENIUM_TEAM_ID=...                            # optional with one team; set it if the account has more

# Recommended: load all three examples (sales + coding + support) in one go.
./load-demo.sh
```

`load-demo.sh` builds a local virtualenv on first run and emits all three example
workloads. To load just one: `./load-demo.sh sales` (or `coding`, `support`); `./load-demo.sh list`
shows the available examples.

The last line is the result, and it always gives the number of warnings and errors the SDK logged:

- `DONE.`: every example finished.
- `FAILED:`, on stderr, with exit code 1: it names each example that failed or did not finish, and the cause, such as `took too long and was stopped` or `stopped from outside by signal 9 before it finished`.

The loader shows only what the example scripts print themselves. SDK log lines and Python tracebacks are never shown, because they can contain your API key. To see them, run the example directly, as below.

The loader waits for an example's shutdown for as long as `REVENIUM_SHUTDOWN_TIMEOUT_SECONDS` allows (5 seconds by default), plus 5 seconds. If it then has to stop the example, the last line says so, because a warning logged later is not counted.

### Run one example directly

```bash
python sales.py --count 5
python coding.py --count 5
python support.py --count 5
```

Data appears in your Revenium dashboard within ~60 seconds. By default the AI calls and tool costs in the demo data are dated about 30 days ago, so choose "Last 12 months" as the date range to see them.

## Flags

| Flag | Effect |
|------|--------|
| `--count N` | Number of jobs to emit (default 5) |
| `--start-time ISO8601` | Backdate timestamps to spread data across a time window |

Full API docs: [revenium.readme.io](https://revenium.readme.io/)
