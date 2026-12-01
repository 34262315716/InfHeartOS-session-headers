"""Local gallery fixtures. Reusable components never import this module."""
from __future__ import annotations

from .....i18n import _T
from .chart import ChartSpec, SeriesPoint
from .metric import MetricSpec
from .progress import ProgressSpec, ProgressStep
from .table import TableCell, TableColumn, TableFilter, TableRow, TableSpec


def metrics() -> tuple[MetricSpec, ...]:
    return (
        MetricSpec(_T('Completed Tasks'), "28", "/ 32", _T('Completion Rate'), "87.5%", "check"),
        MetricSpec(_T('Official Chat Usage'), "1,260", "CP", _T('Official chats only'), glyph="gem"),
        MetricSpec(_T('Average Chat Response'), "18.6", "s", _T('vs. last week'), "↓ 2.4 s", "timer"),
    )


def chart() -> ChartSpec:
    return ChartSpec(_T('Official Chat Usage'), "1,260", "CP", _T('This Week'), _T('Daily Usage'),
                     tuple(SeriesPoint(label, value) for label, value in zip(
                         ("09.30", "10.01", "10.02", "10.03", "10.04", "10.05", "10.06"),
                         (120, 160, 90, 230, 180, 210, 270))), _T('Sep 30 — Oct 6'))


def progress(paused: bool) -> ProgressSpec:
    return ProgressSpec(_T('Ruins Hall'), _T('Lighting Variations · Image Generation'), .64,
                        "paused" if paused else "running",
                        (ProgressStep(_T('Prepare'), "complete"), ProgressStep(_T('Submit'), "complete"),
                         ProgressStep(_T('Generate'), "current"), ProgressStep(_T('Result'))),
                        _T('Progress saved') if paused else _T('Elapsed 1 min 16 sec'),
                        _T('Resume Task') if paused else _T('Pause Task'))


def table(paused: bool) -> TableSpec:
    status_names = {"running": _T('Running'), "paused": _T('Paused'), "done": _T('Completed'),
                    "failed": _T('Failed'), "queued": _T('Queued')}
    fixtures = (
        ("IMG-028", _T('Ruins Hall · Lighting Variations'), _T('Image'), "paused" if paused else "running", 76, "image",
         _T('Paused · Progress saved at 64% · 3 reference assets') if paused else _T('Processing generated results · 64% · 3 reference assets')),
        ("LLM-027", _T('Material Naming and Grouping'), "AGENT", "done", 28, "sparkles",
         _T('Completed · Official chat usage 42 CP · 12 materials')),
        ("MDL-026", _T('Mechanical Core · Structure Draft'), "3D", "done", 154, "box",
         _T('Completed · 1 model asset · Generation cost recorded separately')),
        ("IMG-025", _T('Mossy Stone Wall · Material Variations'), _T('Image'), "failed", 31, "image",
         _T('Connection lost · No result yet · Check task details')),
        ("LLM-024", _T('Scene Organization'), "AGENT", "queued", 0, "workflow",
         _T('Waiting · Personal API · Excluded from official CP')),
    )
    rows = tuple(TableRow(key, (TableCell(name, name, glyph), TableCell(kind, kind),
                                   TableCell(status_names[status], status, tone=status),
                                   TableCell(f"{seconds} s" if seconds else "—", seconds)),
                               status, detail, name)
                 for key, name, kind, status, seconds, glyph, detail in fixtures)
    return TableSpec(_T('Task History'), (
        TableColumn("task", _T('Task'), 4.2, 180), TableColumn("type", _T('Type'), 1.5, 62),
        TableColumn("status", _T('Status'), 2.2, 105),
        TableColumn("duration", _T('Duration'), 2.1, 73, "right", True)), rows,
        (TableFilter("all", _T('All Tasks')),) + tuple(TableFilter(key, status_names[key])
            for key in ("done", "running", "paused", "queued", "failed")),
        _T('Status'), _T('Click a task to view details'))
