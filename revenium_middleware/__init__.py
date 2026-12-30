"""
Revenium Middleware — the economic system of record for AI usage.

This package provides core metering functionality and provider-specific
middleware for deeply attributed AI usage metrics.
"""
import os
import sys
import logging
import re


class ReadableFormatter(logging.Formatter):
    """
    Custom formatter that improves readability of log messages.
    - Adds visual separators for important events
    - Uses colors if terminal supports them
    - Keeps messages clean and scannable
    """

    # ANSI color codes
    COLORS = {
        'RESET': '\033[0m',
        'BOLD': '\033[1m',
        'DIM': '\033[2m',
        'GREEN': '\033[92m',
        'YELLOW': '\033[93m',
        'BLUE': '\033[94m',
        'CYAN': '\033[96m',
        'RED': '\033[91m',
    }

    # Box drawing characters
    SEPARATOR = "─" * 70

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_colors = self._supports_color()

    def _supports_color(self):
        """Check if terminal supports ANSI colors."""
        return hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()

    def _colorize(self, text, color):
        """Apply color to text if terminal supports it."""
        if self.use_colors and color in self.COLORS:
            return f"{self.COLORS[color]}{text}{self.COLORS['RESET']}"
        return text

    def _truncate_long_objects(self, message, max_length=200):
        """Truncate very long object representations to keep logs readable."""
        # Check if message contains object representations
        if '(' in message and ')' in message and len(message) > max_length:
            # Look for patterns like "ClassName(field=value, ...)"
            # Match object representations
            pattern = r'(\w+)\(([^)]{100,})\)'

            def replacer(match):
                class_name = match.group(1)
                content = match.group(2)
                # Truncate the content
                if len(content) > 150:
                    truncated = content[:150] + "..."
                    return f"{class_name}({truncated})"
                return match.group(0)

            message = re.sub(pattern, replacer, message)

        return message

    def format(self, record):
        # Format the base message
        message = record.getMessage()

        # Truncate very long object representations in DEBUG logs
        if record.levelname == 'DEBUG':
            message = self._truncate_long_objects(message)

        # Add visual enhancements for key events
        # Check log level first to ensure it takes precedence
        if record.levelname == 'ERROR':
            message = self._colorize(f"[ERROR] {message}", 'RED')
        elif record.levelname == 'WARNING':
            message = self._colorize(f"[WARNING] {message}", 'YELLOW')
        elif "SUCCESS" in message or "successful" in message.lower():
            message = self._colorize(f"[SUCCESS] {message}", 'GREEN')
        elif "FAILURE" in message:
            message = self._colorize(f"[ERROR] {message}", 'RED')
        elif "Shutdown complete" in message:
            # Make shutdown completion more visible
            separator = self._colorize(self.SEPARATOR, 'GREEN')
            success_msg = self._colorize(
                "[COMPLETE] All operations finished successfully", 'GREEN'
            )
            message = f"\n{separator}\n{success_msg}\n{separator}"
        elif "Shutdown initiated" in message:
            separator = self._colorize(self.SEPARATOR, 'CYAN')
            shutdown_msg = self._colorize('[SHUTDOWN] ' + message, 'CYAN')
            message = f"\n{separator}\n{shutdown_msg}"

        # Format timestamp and level
        if record.levelname == 'DEBUG':
            level = self._colorize('DEBUG', 'DIM')
        elif record.levelname == 'INFO':
            level = self._colorize('INFO', 'BLUE')
        elif record.levelname == 'WARNING':
            level = self._colorize('WARN', 'YELLOW')
        elif record.levelname == 'ERROR':
            level = self._colorize('ERROR', 'RED')
        else:
            level = record.levelname

        # Build the final log message
        timestamp = self.formatTime(record, '%H:%M:%S')
        return f"{timestamp} [{level}] {message}"


# Set up logger
logger = logging.getLogger("revenium_middleware")

_LOG_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.FATAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARN,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}


def _level_from_environment() -> int:
    """The package log level REVENIUM_DEBUG and REVENIUM_LOG_LEVEL ask for; the one place they are parsed."""
    if os.environ.get("REVENIUM_DEBUG", "").strip().lower() in ("true", "1", "yes"):
        return logging.DEBUG
    log_level = os.environ.get("REVENIUM_LOG_LEVEL", "INFO").strip().upper()
    if log_level in _LOG_LEVELS:
        return _LOG_LEVELS[log_level]
    logger.warning(f"Invalid log level: {log_level}, defaulting to INFO")
    return logging.INFO


logger.setLevel(_level_from_environment())


def _application_logs_nothing(record: logging.LogRecord) -> bool:
    """Whether ``record`` would reach no handler of the application's, the only time the SDK prints it."""
    return not (logger.propagate and logging.root.handlers)


# Python's guidance is that a library leaves output to the application. A
# script that never configures logging has always seen the SDK's lines from
# this handler, so it stays, standing down once the application adds a root
# handler, which would otherwise print every line a second time.
if not logger.handlers and not logging.root.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(ReadableFormatter())
    handler.addFilter(_application_logs_nothing)
    logger.addHandler(handler)

logger.propagate = True

# Re-export everything from _core for backward compatibility.
# Existing imports like `from revenium_middleware import client` keep working.
from ._core import (  # noqa: E402
    client,
    flush_metering,
    get_buffer_stats,
    get_client,
    initialize_metering,
    metering_key,
    run_async_in_thread,
    shutdown_event,
    revenium_meter,
    revenium_metadata,
    track_usage,
    is_inside_decorated_function,
    get_function_metadata,
    set_decorated_context,
    clear_decorated_context,
    get_injected_metadata,
    set_injected_metadata,
    clear_injected_metadata,
    merge_metadata,
    idempotency_key,
    get_idempotency_key,
    set_idempotency_key,
    carry_context,
    is_selective_metering_enabled,
)

# Metering error visibility (BACK-778): status counters + failure callbacks
from ._core.metering_status import (  # noqa: E402
    MeteringErrorEvent,
    MeteringStatus,
    get_metering_status,
    on_metering_error,
    remove_metering_error_callback,
    reset_metering_status,
)

# Re-export tool metering utilities from the in-package metering module (BACK-2151)
from ._metering import meter_tool, report_tool_call, configure  # noqa: E402

# Agentic-outcome client (used by examples/agentic_outcomes/ pack)
from .agentic_outcomes import AgenticOutcomeClient, AgenticOutcomeSettings  # noqa: E402

# Public job-context surface (BACK-777)
from .job_context import JobContext  # noqa: E402
from .job_history import (  # noqa: E402
    JobOutcomeAmendment, get_conversion_funnel, get_job,
    get_job_cost_breakdown, get_job_cost_composition, get_job_cost_detail,
    get_job_roi, get_job_roi_totals, get_job_transactions,
    get_job_transactions_page, get_job_type_unit_economics, get_job_types,
    get_outcome_history, iter_job_transactions, list_job_outcome_metrics,
    list_job_roi_trends, list_job_roi_types, list_job_roi_by_type,
    list_job_type_unit_economics, list_jobs, list_top_jobs_by_value,
)
from .job_type_economics import (  # noqa: E402
    Baseline, BaselineProvenance, BaselineThroughputPeriod,
    BaselineThroughputScope, JobTypeEconomics, JobTypeMetricDirection,
    JobTypeMonetizationBasis, JobTypeMonetizationCategory,
    OutcomeMetricProvenance, PeriodFactEntry,
    create_baseline, get_job_type_economics, list_baselines,
    report_period_facts, upsert_job_type_economics,
)
from ._core.exceptions import (  # noqa: E402
    BudgetExceededError,
    OutcomeAlreadyReportedError,
    OutcomeAmendConflictError,
    OutcomeNotReportedError,
    OutcomeReportingError,
    ReveniumCostLimitExceeded,
)
from ._core.langchain_stream_context import install_langchain_stream_context  # noqa: E402

install_langchain_stream_context()

__all__ = [
    # Metering exports
    "client",
    "flush_metering",
    "get_buffer_stats",
    "get_client",
    "initialize_metering",
    "metering_key",
    "run_async_in_thread",
    "shutdown_event",
    # Decorator exports
    "revenium_meter",
    "revenium_metadata",
    "track_usage",
    # Context management exports
    "is_inside_decorated_function",
    "get_function_metadata",
    "set_decorated_context",
    "clear_decorated_context",
    "get_injected_metadata",
    "set_injected_metadata",
    "clear_injected_metadata",
    "merge_metadata",
    "idempotency_key",
    "get_idempotency_key",
    "set_idempotency_key",
    "carry_context",
    # Config exports
    "is_selective_metering_enabled",
    # Spending-cap refusal, raised by every provider middleware
    "BudgetExceededError",
    "ReveniumCostLimitExceeded",
    # Metering error visibility exports (BACK-778)
    "MeteringErrorEvent",
    "MeteringStatus",
    "get_metering_status",
    "on_metering_error",
    "remove_metering_error_callback",
    "reset_metering_status",
    # Tool metering exports
    "meter_tool",
    "report_tool_call",
    "configure",
    # Agentic-outcome exports
    "AgenticOutcomeClient",
    "AgenticOutcomeSettings",
    # Job-context exports (BACK-777)
    "JobContext",
    "OutcomeReportingError",
    "OutcomeAlreadyReportedError",
    # Outcome amendment / history exports (BACK-777 Phase 3)
    "get_outcome_history",
    "list_job_outcome_metrics",
    "JobOutcomeAmendment",
    # Job reads (BACK-4033)
    "list_jobs",
    "get_job",
    "get_job_types",
    "get_job_roi",
    "get_job_transactions",
    "get_conversion_funnel",
    # A large job's transactions, page by page (FRONT-4528)
    "get_job_transactions_page",
    "iter_job_transactions",
    # What a list of jobs cost, and one job call by call (BACK-8436)
    "get_job_cost_breakdown",
    "get_job_cost_detail",
    # ROI across a team's jobs, and what a job type's unit of work cost (BACK-8437)
    "get_job_roi_totals",
    "list_job_roi_by_type",
    "list_job_roi_trends",
    "list_top_jobs_by_value",
    "get_job_cost_composition",
    "list_job_roi_types",
    "get_job_type_unit_economics",
    "list_job_type_unit_economics",
    "OutcomeNotReportedError",
    "OutcomeAmendConflictError",
    "PeriodFactEntry",
    "Baseline",
    "BaselineProvenance",
    "BaselineThroughputPeriod",
    "BaselineThroughputScope",
    "JobTypeEconomics",
    "JobTypeMetricDirection",
    "JobTypeMonetizationBasis",
    "JobTypeMonetizationCategory",
    "OutcomeMetricProvenance",
    "report_period_facts",
    "get_job_type_economics",
    "upsert_job_type_economics",
    "create_baseline",
    "list_baselines",
]
