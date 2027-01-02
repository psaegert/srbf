"""What a result file holds besides its predictions: how many problems have an answer, and why the others have none.

``srbf run`` prints this report for every run as it ends and ``srbf status`` for every run of a config
(:func:`report_rows`, :func:`format_report`); ``srbf status`` also puts the unanswered share of every budget side by
side (:func:`budget_table`). The numbers are shown and never judged: whether 37 failures after 7 at the smaller budget
are the method's behaviour or a fault of the campaign is for the person who reads them.
"""
from __future__ import annotations

import re
import signal
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from srbf.error_text import error_line
from srbf.process_death import format_bytes, killed_for_memory, over_memory

#: The classes of a failure (:data:`srbf.benchmark.ERROR_CLASSES`) in the order the report names them, those that call
#: for a rerun first; and the name of a failure whose file was written before srbf recorded a class.
CLASS_ORDER = ("infra", "timeout", "method")
NO_CLASS = "class not recorded"

#: What an out-of-memory error reads like when the method raises it itself: Python's, numpy's, PyTorch's and CUDA's,
#: JAX's, Julia's, C++'s and the C library's.
OUT_OF_MEMORY = re.compile(r"MemoryError|OutOfMemory|out of memory|bad_alloc|RESOURCE_EXHAUSTED|"
                           r"(?:Unable|Cannot|failed) to allocate|Cannot allocate memory", re.IGNORECASE)


#: The signals that end a process from outside, and what is known of their sender. A process that crashes by itself ends
#: on another one (a segmentation fault, an abort): its error text names it.
SENT = {int(signal.SIGKILL): "cause unknown", int(signal.SIGTERM): "SIGTERM, asked to stop by another process",
        int(signal.SIGINT): "SIGINT, interrupted from the terminal or by another process",
        int(signal.SIGHUP): "SIGHUP, its terminal or session was closed",
        int(signal.SIGXCPU): "SIGXCPU, it reached its limit of CPU time"}


#: How a problem can end whose first fit hung and that was therefore fitted again, in the order the reports name them.
HUNG = ("answered at the second try", "failed at the second try", "hung twice")


def hung(hangs: Any, answered: bool) -> str | None:
    """Which of :data:`HUNG` a row is, from its ``worker_hangs`` and whether it has an answer; None when no fit of it
    hung."""
    if not hangs:
        return None
    return HUNG[0] if answered else HUNG[2] if hangs > 1 else HUNG[1]


def hung_line(counts: Mapping[str, int]) -> str:
    """The problems whose fit hung (:data:`HUNG` -> how many) as a text."""
    return (f"{sum(counts.values())} hung and were fitted again: "
            + ", ".join(f"{counts[how]} {how}" for how in HUNG if counts.get(how)))


@dataclass
class ResultReport:
    """The rows of one result file by outcome. ``failed`` counts the unanswered problems by class. The next four count
    again, among them, the deaths and memory errors that can be told apart: the fits srbf ended because they held more
    memory and temporary files than a fit may use, by that limit, the processes the system killed for memory
    by the limit they ran under (None: no limit found), those that another signal ended which a process does not send
    itself (:data:`SENT`, and signal 9 for no known cause), and the out-of-memory errors the method raised itself.
    ``hung`` counts the problems whose fit hung and that were fitted again, answered or not, by how that ended
    (:data:`HUNG`). ``no_values`` counts, among the answered problems, those whose answer the method's own prediction failed
    for, by its error. ``texts`` counts each distinct (class, error text)."""
    rows: int = 0
    answered: int = 0
    placeholders: int = 0
    failed: Counter[str] = field(default_factory=Counter)
    over_memory: Counter[int] = field(default_factory=Counter)
    killed_for_memory: Counter[int | None] = field(default_factory=Counter)
    killed: Counter[int] = field(default_factory=Counter)
    out_of_memory: int = 0
    hung: Counter[str] = field(default_factory=Counter)
    no_values: Counter[str] = field(default_factory=Counter)
    texts: Counter[tuple[str, str]] = field(default_factory=Counter)

    @property
    def unanswered(self) -> int:
        """The problems that were posed and have no answer."""
        return sum(self.failed.values())

    @property
    def missed(self) -> int:
        """The problems that have no answer, or one that the method's own prediction gave no values for."""
        return self.unanswered + sum(self.no_values.values())

    @property
    def posed(self) -> int:
        """The problems that were posed: every row but the placeholders."""
        return self.rows - self.placeholders


def _first_line(text: Any) -> str:
    lines = str(text or "").strip().splitlines()
    return lines[0].strip() if lines else "no error text"


def report_rows(snapshot: Mapping[str, Any]) -> ResultReport:
    """The report of a result file's columns (``__meta__`` may be among them). Reads files of every srbf version: a
    column an older one did not write counts as empty."""
    columns = {key: values for key, values in snapshot.items() if key != "__meta__"}
    report = ResultReport(rows=max((len(values) for values in columns.values()), default=0))

    placeholder, success, errors, classes, details, deaths, hangs, unpredicted = (
        columns.get(name) or [None] * report.rows
        for name in ("placeholder", "prediction_success", "error", "error_class", "error_detail", "worker_death",
                     "worker_hangs", "prediction_error"))
    for i in range(report.rows):
        if placeholder[i]:
            report.placeholders += 1
            continue
        answered = bool(success[i] if "prediction_success" in columns else errors[i] is None)
        if how := hung(hangs[i], answered):
            report.hung[how] += 1
        if answered:
            report.answered += 1
            if unpredicted[i]:
                report.no_values[error_line(str(unpredicted[i]))] += 1
            continue
        kind = str(classes[i] or NO_CLASS)
        report.failed[kind] += 1
        report.texts[(kind, _first_line(errors[i]))] += 1
        death = deaths[i]
        if isinstance(death, Mapping) and death.get("signal") in SENT:
            if over_memory(death):
                report.over_memory[int(death["memory_limit"])] += 1
            elif killed_for_memory(death):
                report.killed_for_memory[death.get("memory_limit")] += 1
            else:
                report.killed[int(death["signal"])] += 1
        elif kind in ("method", NO_CLASS) and OUT_OF_MEMORY.search(f"{errors[i]}\n{details[i] or ''}"):
            report.out_of_memory += 1
    return report


def _shorten(text: str, width: int) -> str:
    return text if len(text) <= width else text[:width - 3].rstrip() + "..."


def format_report(report: ResultReport, *, max_texts: int = 10, width: int = 100) -> list[str]:
    """The report as lines of text: the counts, the problems fitted again after a hang, the deaths and memory errors told
    apart, and each distinct error text with its count, the most frequent first within a class. Beyond ``max_texts`` the
    last line says how many texts and rows were left out; a text longer than ``width`` is cut and ends in three dots."""
    placeholders = f", {report.placeholders} placeholders (never posed)" if report.placeholders else ""
    again = [f"  {hung_line(report.hung)}"] if report.hung else []
    texts = sorted(report.no_values.items(), key=lambda item: (-item[1], item[0]))
    missing = [f"  {sum(report.no_values.values())} of the answers have no values: the method's own prediction failed for them"
               ] if texts else []
    missing += [f"  {count:>5} x {_shorten(text, width)}" for text, count in texts[:max_texts]]
    if texts[max_texts:]:
        missing.append(f"  and {len(texts) - max_texts} more error texts on {sum(n for _, n in texts[max_texts:])} rows")
    if not report.unanswered:
        return [f"{report.rows} rows: {report.answered} answered, 0 without an answer{placeholders}", *again, *missing]
    order = [*(kind for kind in CLASS_ORDER if report.failed[kind]),
             *sorted(kind for kind in report.failed if kind not in CLASS_ORDER)]
    classes = ", ".join(f"{kind} {report.failed[kind]}" for kind in order)
    lines = [f"{report.rows} rows: {report.answered} answered, {report.unanswered} without an answer "
             f"({classes}){placeholders}", *again]
    for allowed, count in sorted(report.over_memory.items()):
        lines.append(f"  {count} ended by srbf: the fit held more memory and temporary files than the {format_bytes(allowed)} it may use")
    for limit, count in sorted(report.killed_for_memory.items(), key=lambda item: (item[0] is None, item[0] or 0)):
        under = "no memory limit found" if limit is None else f"under a memory limit of {format_bytes(limit)}"
        lines.append(f"  {count} killed by the system for memory, {under}")
    for number, count in sorted(report.killed.items()):
        lines.append(f"  {count} killed by signal {number}, {SENT[number]}")
    if report.out_of_memory:
        lines.append(f"  {report.out_of_memory} out-of-memory errors that the method raised itself")
    failures = sorted(report.texts.items(), key=lambda item: (order.index(item[0][0]), -item[1], item[0][1]))
    for (kind, text), count in failures[:max_texts]:
        lines.append(f"  {count:>5} x {kind}: {_shorten(text, width)}")
    left_out = failures[max_texts:]
    if left_out:
        lines.append(f"  and {len(left_out)} more error texts on {sum(count for _, count in left_out)} rows")
    return lines + missing


def _budget_axis(labels: Sequence[Mapping[str, Any]]) -> str | None:
    """The sweep axis whose values are budgets: ``ladder`` where the runs carry it, else the first axis whose values are
    all numbers. None when there is none, or when it has one value."""
    axes = list(dict.fromkeys(key for label in labels for key in label if key != "experiment"))
    for axis in sorted(axes, key=lambda name: name != "ladder"):
        values = [label.get(axis) for label in labels]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            return axis if len(set(values)) > 1 else None
    return None


def budget_table(runs: Sequence[tuple[Mapping[str, Any], ResultReport]]) -> list[str]:
    """The problems without an answer, or without values for it, of every run (its labels and its report), the budgets of a
    sweep side by side: one line per experiment that has any, and one for all experiments that hold rows at every budget
    (where several do), so that its columns count the same experiments. Empty without a budget axis, or when there is no
    such problem."""
    axis = _budget_axis([labels for labels, _ in runs])
    if axis is None or not any(report.missed for _, report in runs):
        return []
    budgets = sorted({labels[axis] for labels, _ in runs})
    cells: dict[str, dict[Any, ResultReport]] = {}
    for labels, report in runs:
        name = ", ".join(str(value) if key == "experiment" else f"{key}={value}"
                         for key, value in labels.items() if key != axis) or "run"
        if report.rows:
            cells.setdefault(name, {})[labels[axis]] = report

    def cell(reports: Sequence[ResultReport]) -> str:
        posed, missed = sum(r.posed for r in reports), sum(r.missed for r in reports)
        return f"{missed}/{posed} {100 * missed / posed:.1f} %" if posed else "none posed"

    lines = [[name, *(cell([row[b]]) if b in row else "no rows" for b in budgets)]
             for name, row in cells.items() if any(report.missed for report in row.values())]
    whole = [row for row in cells.values() if len(row) == len(budgets)]
    if len(whole) > 1:
        lines.append([f"all {len(whole)} with rows at every budget",
                      *(cell([row[b] for row in whole]) for b in budgets)])
    header = ["run (info only)", *(f"{axis}={budget} \u2193" for budget in budgets)]
    widths = [max(len(line[i]) for line in [header, *lines]) for i in range(len(header))]
    out = ["Problems without an answer, or without values for it, by budget: count / problems posed so far, share (\u2193 lower is better)"]
    out += ["  ".join(text.ljust(w) if i == 0 else text.rjust(w) for i, (text, w) in enumerate(zip(line, widths)))
            for line in [header, *lines]]
    answered = len(cells) - sum(1 for row in cells.values() if any(report.missed for report in row.values()))
    if answered:
        out.append(f"{answered} more with an answer and its values for every problem posed so far")
    return out


__all__ = ["CLASS_ORDER", "HUNG", "NO_CLASS", "OUT_OF_MEMORY", "ResultReport", "budget_table", "format_report", "hung",
           "hung_line", "report_rows"]
