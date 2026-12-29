#!/usr/bin/env bash
# load-demo.sh — load the agentic-outcomes examples into Revenium with one command.
#
#   REVENIUM_API_KEY=<your_key> ./load-demo.sh            # all three: sales + coding + support
#   REVENIUM_API_KEY=<your_key> ./load-demo.sh sales      # just one
#   REVENIUM_API_KEY=<your_key> ./load-demo.sh coding support
#   ./load-demo.sh list                                   # show available examples
#
# Required env:  REVENIUM_API_KEY
# Optional env:  REVENIUM_TEAM_ID   REVENIUM_API_BASE_URL   COUNT=<n>
#                (set REVENIUM_TEAM_ID when the account has more than one team)
set -uo pipefail
export PYTHONUNBUFFERED=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- credentials: caller environment only. Your key is never printed. ---
if [ -z "${REVENIUM_API_KEY:-}" ]; then
  echo "FATAL: REVENIUM_API_KEY is not set. Export your Revenium API key and re-run:" >&2
  echo "       REVENIUM_API_KEY=<your_key> ./load-demo.sh" >&2
  exit 1
fi
export REVENIUM_API_KEY REVENIUM_METERING_API_KEY="$REVENIUM_API_KEY"
[ -n "${REVENIUM_TEAM_ID:-}" ] && export REVENIUM_TEAM_ID
[ -n "${REVENIUM_API_BASE_URL:-}" ] && export REVENIUM_API_BASE_URL

# --- venv: reuse existing, else build one alongside this script ---
VENV="$HERE/.venv"
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c "import revenium_middleware" 2>/dev/null; then
  PY="$VENV/bin/python"
else
  echo "Building venv at $VENV (one-time, ~1-2 min)..."
  python3 -m venv "$VENV" || { echo "FATAL: venv create failed" >&2; exit 1; }
  "$VENV/bin/pip" install -q revenium-python-sdk || { echo "FATAL: pip install failed" >&2; exit 1; }
  PY="$VENV/bin/python"
fi

cd "$HERE" || { echo "FATAL: cannot cd to $HERE" >&2; exit 1; }

# watchdog: metering lands before the SDK's at-exit hang on some platforms (notably macOS);
# wait for the run's done-sentinel, then reap the process so the script always returns.
FINISHED_LINE="Run finished."
RUN_SECONDS=180
# The SDK's exit drain takes at most REVENIUM_SHUTDOWN_TIMEOUT_SECONDS (5 when unset or not a
# number), and it then logs the records it could not send. Five more seconds let that arrive.
EXIT_GRACE_SECONDS="$(awk 'BEGIN {
  budget = ENVIRON["REVENIUM_SHUTDOWN_TIMEOUT_SECONDS"] + 0
  if (!(budget > 5)) budget = 5
  if (budget > 86400) budget = 86400
  printf "%d", budget + 5.999
}')"
# The prefix the SDK's ReadableFormatter writes for a warning or an error.
SDK_NOTICE='[0-9]{2}:[0-9]{2}:[0-9]{2} \[(WARN|ERROR)\] '
failed=""
stopped_in_shutdown=""
sdk_notices=0

wait_for_exit() {  # $1 pid  $2 seconds  $3 file  $4 text in it that ends the wait early (optional)
  local waited=0
  while [ "$waited" -lt "$2" ]; do
    kill -0 "$1" 2>/dev/null || return 0
    [ -n "${4:-}" ] && grep -q "$4" "$3" 2>/dev/null && return 1
    sleep 1
    waited=$((waited + 1))
  done
  ! kill -0 "$1" 2>/dev/null
}

# Prints a cause that never quotes stderr, where the SDK and Python can write the API key.
failure_cause() {  # $1 label  $2 exit status  $3 "yes" when the loader stopped it  $4 its stdout  $5 its stderr
  local reported; reported="$(sed -n 's/^ERROR: //p' "$4" | tail -n 1)"
  if [ -n "$reported" ]; then
    echo "${reported%.}"
  elif [ -n "$3" ]; then
    echo "took too long and was stopped"
  elif [ "$2" -eq 2 ] && grep -q "^$1\.py: error: " "$5"; then
    echo "COUNT must be a whole number, 1 or more"
  elif [ "$2" -gt 128 ]; then
    echo "stopped from outside by signal $(($2 - 128)) before it finished"
  else
    echo "exit status $2; to see the error, run $1.py directly, but its output can contain your API key"
  fi
}

run() {  # $1 label  $2 sentinel  rest: python script + args
  local label="$1" sentinel="$2"; shift 2
  local logs; logs="$(mktemp -d -t "revenium-load-$label.XXXXXX")" || { failed="$failed, $label (no temporary folder)"; return; }
  # Kept apart: the scripts print to stdout, the SDK's log lines and tracebacks go to stderr.
  # Only stdout is shown. Text on stderr can quote the API key on any of its lines.
  local out="$logs/stdout" err="$logs/stderr"
  echo ">> $label"
  "$PY" "$@" >"$out" 2>"$err" &
  local pid=$! stopped_by_loader=""
  wait_for_exit "$pid" "$RUN_SECONDS" "$out" "$sentinel"
  if ! wait_for_exit "$pid" "$EXIT_GRACE_SECONDS"; then
    kill -9 "$pid" 2>/dev/null && stopped_by_loader=yes
  fi
  wait "$pid" 2>/dev/null
  local status=$?
  if [ "$status" -eq 137 ] && [ -n "$stopped_by_loader" ] && grep -qxF "$FINISHED_LINE" "$out"; then
    status=0
    stopped_in_shutdown="$stopped_in_shutdown $label"
  fi
  [ "$status" -eq 0 ] || failed="$failed, $label ($(failure_cause "$label" "$status" "$stopped_by_loader" "$out" "$err"))"
  grep -E "^(Jobs:|Tickets:|Runtime:|Emitted|WARNING:|ERROR:|  - Job )" "$out" | sed 's/^/   /'
  local notices; notices="$(grep -cE "$SDK_NOTICE" "$err")"
  sdk_notices=$((sdk_notices + notices))
  [ "$notices" -eq 0 ] || echo "   WARNING: the SDK logged $notices warning(s) or error(s). They are not shown, because their text can contain your API key. If your account has more than one team, set REVENIUM_TEAM_ID."
  rm -rf "$logs"
}

do_sales()   { run sales   "Runtime:" sales.py   --count "${COUNT:-18}"; }
do_coding()  { run coding  "Runtime:" coding.py  --count "${COUNT:-28}"; }
do_support() { run support "Runtime:" support.py --count "${COUNT:-28}"; }

examples=("$@"); [ ${#examples[@]} -eq 0 ] && examples=("all")
[ "${examples[0]}" = "list" ] && { echo "examples: sales · coding · support | all (default = all three)"; exit 0; }

for e in "${examples[@]}"; do
  case "$e" in
    all|sales|coding|support) ;;
    *)
      echo "Valid examples: sales coding support all list" >&2
      echo "FAILED: unknown example name." >&2
      exit 1 ;;
  esac
done

echo "Loading [${examples[*]}] into Revenium ..."
for e in "${examples[@]}"; do
  case "$e" in
    all)     do_sales; do_coding; do_support ;;
    sales)   do_sales ;;
    coding)  do_coding ;;
    support) do_support ;;
  esac
done
notice_count="SDK warnings and errors: $sdk_notices."
if [ -n "$stopped_in_shutdown" ]; then
  notice_count="$notice_count Stopped while shutting down:$stopped_in_shutdown. A warning logged after that is not counted."
fi
if [ -n "$failed" ]; then
  echo "FAILED: ${failed#, }. The data of these examples in Revenium is missing or incomplete. $notice_count" >&2
  exit 1
fi
echo 'The AI calls and tool costs in the demo data are dated about 30 days ago. Choose "Last 12 months" as the date range to see them.'
echo "DONE. Open your Revenium dashboard and refresh to see the metered jobs. $notice_count"
