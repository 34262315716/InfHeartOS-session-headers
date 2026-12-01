"""Immutable presentation of reported accounting and independent context estimates."""
from __future__ import annotations

from ...gui.components.token_usage import FooterLabel, TokenContextView, TokenMetric, TokenUsageView
from ....i18n import _T
from ....i18n.locales import active_locale
from ..usage import ContextSnapshot, Metric, UsageSummary, UsageTotal


def count_label(total: UsageTotal, *, legacy: bool = False) -> str:
    if total.value is None:
        return "—"
    return ("≥ " if legacy or not total.complete else "") + f"{total.value:,}"


def _significant(value: float) -> str:
    """Three significant digits without a trailing zero: 1.62, 16.2, 162."""
    digits = 2 if value < 10 else 1 if value < 100 else 0
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def compact_count(value: int, locale: str) -> str:
    """Counts in each language's own short form: 1.62M, 162万, 162만."""
    if value < 1000:
        return str(value)
    if locale in {"zh_HANS", "ja_JP", "ko_KR"}:
        man, oku = ("万", "亿") if locale == "zh_HANS" else ("万", "億") if locale == "ja_JP" else ("만", "억")
        if value >= 100_000_000:
            return _significant(value / 100_000_000) + oku
        if value >= 10_000:
            return _significant(value / 10_000) + man
        return f"{value:,}"
    for size, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1000, "k")):
        if value >= size:
            return _significant(value / size) + suffix
    return str(value)


def _short_count(total: UsageTotal, *, legacy: bool, locale: str = "en_US") -> str:
    if total.value is None:
        return "—"
    prefix = "≥ " if legacy or not total.complete else ""
    return prefix + compact_count(total.value, locale)


def session_footer(summary: UsageSummary) -> FooterLabel:
    return FooterLabel(_T("This conversation"),
                       _short_count(summary.metric("total"), legacy=summary.legacy_unknown, locale=active_locale()),
                       "tok")


def context_footer(context: ContextSnapshot) -> FooterLabel:
    ratio = context.estimated_tokens / context.window if context.estimated_tokens is not None and context.window else None
    return FooterLabel(_T("Context"), f"{ratio:.0%}" if ratio is not None else "—")


def session_footer_label(summary: UsageSummary) -> str:
    return session_footer(summary).text()


def context_footer_label(context: ContextSnapshot) -> str:
    return context_footer(context).text()


def usage_view(summary: UsageSummary, *, session: bool = False) -> TokenUsageView:
    legacy = session and summary.legacy_unknown

    def label(name: Metric) -> str:
        if name == "output" and not session and summary.metric(name).value is None and summary.estimated_output:
            return f"≈ {summary.estimated_output:,}"
        return count_label(summary.metric(name), legacy=legacy)

    speed = (f"{summary.average_tokens_per_second:.1f} tok/s" if summary.average_tokens_per_second is not None else
             f"≈ {summary.estimated_tokens_per_second:.1f} tok/s" if summary.estimated_tokens_per_second is not None else "— tok/s")
    if summary.live is not None:
        rate = summary.live.live_tokens_per_second
        speed = f"≈ {rate:.1f} tok/s" if rate is not None else "— tok/s"
    coverage = _T("Reported usage: {known}/{requests} requests").format(known=summary.reported, requests=summary.requests)
    notes = [_T("Cache read/write are included in input; reasoning is included in output.")]
    if legacy:
        notes.append(_T("Earlier usage was not recorded. Totals cover known requests only."))
    if summary.derived_totals:
        notes.append(_T("Totals use reported input + output where the provider omitted total tokens."))
    if summary.maintenance_requests:
        notes.append(_T("Context summaries: {count} requests").format(count=summary.maintenance_requests))
    if summary.auxiliary_requests:
        notes.append(_T("Auxiliary requests: {count}").format(count=summary.auxiliary_requests))
    if summary.subagent_requests:
        notes.append(_T("Subtask requests: {count}").format(count=summary.subagent_requests))
    notes.append(_T("≈ estimates visible text and reasoning summaries locally; it excludes tool arguments and is not billed usage."))
    notes.append(_T("Average = reported output / model request time, including first-token wait; excludes client tools, approvals and retry backoff."))
    ratio = "—" if summary.cache_ratio is None else f"{summary.cache_ratio:.1%}"
    known_note = _T("Included in input")
    unknown_note = _T("Provider has not fully reported usage")
    ratio_note = _T("Known pairs: {count}/{requests}").format(count=summary.cache_pairs, requests=summary.requests)
    total, incoming, outgoing, read = (summary.metric(name) for name in ("total", "input", "output", "cache_read"))
    stack = None
    # A split bar needs complete, comparable subsets; missing cache data is not zero.
    if (total.complete and incoming.complete and outgoing.complete and read.complete
            and total.value and incoming.value is not None and outgoing.value is not None
            and read.value is not None and 0 <= read.value <= incoming.value):
        denominator = incoming.value + outgoing.value
        if denominator:
            stack = read.value / denominator, (incoming.value - read.value) / denominator, outgoing.value / denominator
    timing = (_T("Model request time") + f" {summary.seconds:.1f} s" if summary.requests else "")
    if summary.metric("reasoning").value is not None:
        timing += "  ·  " + _T("Reasoning") + " " + label("reasoning") + " tok"
    return TokenUsageView(
        compact=session_footer_label(summary) if session else speed,
        footer=session_footer(summary) if session else FooterLabel(),
        title=_T("Session usage") if session else _T("Reply usage"),
        metrics=(
            TokenMetric(_T("Input"), label("input"), _T("Includes cached input")),
            TokenMetric(_T("Output"), label("output"), _T("Local output estimate") if outgoing.value is None else _T("Includes reported reasoning")),
            TokenMetric(_T("Cache read"), label("cache_read"), known_note if read.complete else unknown_note, "accent"),
            TokenMetric(_T("Cache write"), label("cache_write"), known_note if summary.metric("cache_write").complete else unknown_note),
            TokenMetric(_T("Input cache read ratio"), ratio, ratio_note),
            TokenMetric(_T("Total"), label("total"), _T("Input + output"))),
        notes=tuple(notes), speed=speed, speed_kind=_T("Live") if summary.live else _T("Average") if summary.average_tokens_per_second is not None else _T("Estimate") if summary.estimated_tokens_per_second is not None else "", input_value=label("input"),
        output_value=label("output"), total_value=label("total"),
        request_label=coverage if session else f"{summary.reported}/{summary.requests} " + _T("requests reported"),
        coverage=coverage, cache_ratio=ratio, stack=stack, timing=timing, live=summary.live is not None,
        speed_note=_T("Rate includes first-output wait and excludes client tool waiting."),
        rows=(TokenMetric(_T("Input"), label("input"), marker="accent"),
              TokenMetric(_T("Cache read"), label("cache_read"), nested=True),
              TokenMetric(_T("Cache write"), label("cache_write"), nested=True),
              TokenMetric(_T("Output"), label("output"), marker="success"),
              TokenMetric(_T("Reasoning"), label("reasoning"), nested=True)))


def context_view(context: ContextSnapshot, *, busy: bool, can_compact: bool,
                 status: str, error: str = "") -> TokenContextView:
    ratio = context.estimated_tokens / context.window if context.estimated_tokens is not None and context.window else None
    budget = context.input_budget / context.window if context.window else None
    sources = {"fallback": "Default fallback", "configured": "Configured model window", "catalog": "Model capability catalog",
               "model": "Model metadata"}
    status_labels = {"running": "Compacting context…", "completed": "Context compacted; original messages preserved.",
                     "unchanged": "No earlier context is eligible for compaction.", "cancelled": "Compaction cancelled.",
                     "failed": "Context compaction failed."}
    state = _T(status_labels[status]) + (" " + error if error else "") if status in status_labels else ""
    return TokenContextView(
        compact=context_footer_label(context), footer=context_footer(context), ratio=ratio,
        metrics=(TokenMetric(_T("Automatic compaction"), _T("Enabled") if context.threshold else _T("Disabled"),
                             tone="success" if context.threshold else "text"),
            TokenMetric(_T("Auto-compaction threshold"), f"{context.threshold:.0%} · {int(context.window * context.threshold):,} tok" if context.threshold and context.window else "—"),
            TokenMetric(_T("Effective input budget"), f"≈ {context.input_budget:,} tok" if context.window else "—"),
            TokenMetric(_T("Reserved output"), f"{context.reserved_output:,} tok" if context.window else "—")),
        notes=(_T("Local heuristic estimate of the next request, including system, history, tools and media. Cached tokens still occupy context."),
               _T("Context is independent of cumulative usage. Manual compaction also works when automatic compaction is disabled."),
               _T(sources.get(context.window_source, "Model metadata")) + " · " + context.model_key,
               _T("Tool definitions") + f" ≈ {context.tool_tokens:,} tok"),
        busy=busy, can_compact=can_compact, status=state,
        current=f"≈ {context.estimated_tokens:,}" if context.estimated_tokens is not None else "—",
        window=f"{context.window:,}" if context.window else "—", budget_ratio=budget,
        budget_label=_T("Effective budget") + (f" ≈ {budget:.0%}" if budget is not None else " —"),
        title=_T("Session context"), command_hint=_T("Original messages are preserved; summary usage is included."))
