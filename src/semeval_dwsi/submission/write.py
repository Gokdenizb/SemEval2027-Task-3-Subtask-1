"""
Write Subtask 1a and Subtask 1b submission tables.

The official column headers have not been published. Track 1a emits a
tab-separated file with usage_id and a comma-separated sense list.
Track 1b emits a tab-separated file with language, target, and
change_score (and optionally per-period JSD values). The header row can
be turned off in the config when the scorer rejects it.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

from semeval_dwsi.data.schema import Assignment
from semeval_dwsi.dynamics.change import WordChange, rank_changes_by_language


def write_submission(
    path: Path | str, assignments: Sequence[Assignment], header: bool
) -> None:
    """
    Write one row per usage.

    Inputs:
        path: Destination TSV. Parent directories are created.
        assignments: Sense tuples in the order they should appear.
        header: When true, the first row is "usage_id\\tsenses".

    Outputs:
        None. The file contains one usage id and its sense ids. Multiple
        senses are joined with commas and no spaces.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        # writer uses a tab delimiter. Sense ids contain no comma or tab,
        # so the sense cell stays a single field.
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        if header:
            writer.writerow(["usage_id", "senses"])
        for assignment in assignments:
            _reject_unsafe_sense_id(assignment)
            writer.writerow([assignment.usage_id, ",".join(assignment.senses)])


def read_submission(
    path: Path | str, header: bool
) -> list[tuple[str, tuple[str, ...]]]:
    """
    Read a submission written by write_submission.

    Inputs:
        path: TSV path.
        header: When true, the first row is skipped as a header.

    Outputs:
        Pairs of usage id and sense-id tuple, in file order.
    """
    rows: list[tuple[str, tuple[str, ...]]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        # reader splits on tabs. The sense cell is then split on commas.
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if header and line_number == 1:
                continue
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 2:
                raise ValueError(f"{path}:{line_number}: expected two columns.")
            senses = tuple(part for part in row[1].split(",") if part)
            if not senses:
                raise ValueError(f"{path}:{line_number}: missing sense ids.")
            rows.append((row[0], senses))
    return rows


def format_assignment_summary(assignments: Sequence[Assignment]) -> str:
    """
    Summarize how many senses were induced for each target word.

    Inputs:
        assignments: Predictions, possibly covering several words.

    Outputs:
        One tab-separated line per word, in first-seen order, with the
        usage count and the number of distinct sense ids.
    """
    grouped: dict[tuple[str, str], list[Assignment]] = {}
    order: list[tuple[str, str]] = []
    for assignment in assignments:
        key = (assignment.language, assignment.target)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(assignment)
    lines = []
    for language, target in order:
        rows = grouped[(language, target)]
        senses = {sense for row in rows for sense in row.senses}
        lines.append(f"{language}\t{target}\tusages={len(rows)}\tsenses={len(senses)}")
    return "\n".join(lines)


def _reject_unsafe_sense_id(assignment: Assignment) -> None:
    """
    Reject a sense id that would break the TSV cell.

    Inputs:
        assignment: One prediction.

    Outputs:
        None. The function returns when every id is a non-empty token
        without a comma, a tab, or a newline.
    """
    if not assignment.senses:
        raise ValueError(f"{assignment.usage_id} has no sense id.")
    for sense in assignment.senses:
        if not sense or any(character in sense for character in ",\t\n\r"):
            raise ValueError(f"{assignment.usage_id} has an unsafe sense id {sense!r}.")


def write_dynamics_submission(
    path: Path | str,
    changes: Sequence[WordChange],
    header: bool,
    *,
    include_period_jsds: bool = False,
) -> None:
    """
    Write Subtask 1b word-level semantic change scores, ranked per language.

    Inputs:
        path: Destination TSV. Parent directories are created.
        changes: WordChange records covering one or more languages.
        header: When true, writes the TSV column header row.
        include_period_jsds: When true, appends a fourth column containing
            the comma-separated consecutive-period JSD sequence ("na" for
            skipped pairs).

    Outputs:
        None. Words are grouped by language (alphabetical) and ordered from
        highest to lowest change_score within each language.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ranked = rank_changes_by_language(changes)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        if header:
            columns = ["language", "target", "change_score"]
            if include_period_jsds:
                columns.append("period_jsds")
            writer.writerow(columns)
        for language, items in ranked.items():
            for entry in items:
                row = [language, entry.target, f"{entry.change_score:.6f}"]
                if include_period_jsds:
                    jsd_text = ",".join(
                        "na" if value is None else f"{value:.6f}"
                        for value in entry.period_jsds
                    )
                    row.append(jsd_text)
                writer.writerow(row)


def read_dynamics_submission(
    path: Path | str, header: bool
) -> list[tuple[str, str, float]]:
    """
    Read a Subtask 1b TSV written by write_dynamics_submission.

    Inputs:
        path: TSV path.
        header: When true, the first row is skipped as a header.

    Outputs:
        List of (language, target, change_score) tuples in file order.
    """
    rows: list[tuple[str, str, float]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if header and line_number == 1:
                continue
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) < 3:
                raise ValueError(
                    f"{path}:{line_number}: expected at least three columns."
                )
            rows.append((row[0], row[1], float(row[2])))
    return rows


def format_dynamics_summary(changes: Sequence[WordChange]) -> str:
    """
    Summarize ranked Subtask 1b change scores per language.

    Inputs:
        changes: WordChange records.

    Outputs:
        Multiline tab-separated summary ordered by language and descending
        change_score.
    """
    ranked = rank_changes_by_language(changes)
    lines = ["language\trank\ttarget\tchange_score\tusages\tsenses\tactive_periods"]
    for language, items in ranked.items():
        for rank, entry in enumerate(items, start=1):
            lines.append(
                f"{language}\t{rank}\t{entry.target}\t{entry.change_score:.6f}\t"
                f"{entry.n_usages}\t{entry.n_senses}\t{entry.n_active_periods}"
            )
    return "\n".join(lines)


def write_official_subtask1_jsonl(
    path: Path | str, assignments: Sequence[Assignment]
) -> None:
    """
    Write one language's official SemEval-2027 Task 3 Subtask 1 JSONL file.

    Inputs:
        path: Destination JSONL path (e.g., SV_subtask1.jsonl).
        assignments: Sense assignments for that language.

    Outputs:
        None. Writes one JSON object per line with keys "word",
        "sentence_id", and "label" (list of distinct integer cluster IDs),
        matching ChangeIsKey/semeval2027-task3 evaluation_utils.py.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for assignment in assignments:
            labels = _integer_sense_ids(assignment)
            record = {
                "word": assignment.target,
                "sentence_id": assignment.usage_id,
                "label": labels,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_official_subtask1_zip(
    path: Path | str, assignments: Sequence[Assignment]
) -> list[str]:
    """
    Write an official Codabench submission ZIP for SemEval-2027 Task 3 Subtask 1.

    Inputs:
        path: Destination .zip path.
        assignments: Sense assignments across one or more languages.

    Outputs:
        List of archive member names written at the ZIP root (e.g.
        ["SV_subtask1.jsonl"]). Both Subtask 1a and Subtask 1b are scored
        from this single archive by the official evaluator.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    by_language: dict[str, list[Assignment]] = {}
    for item in assignments:
        by_language.setdefault(item.language.upper(), []).append(item)

    written: list[str] = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for lang_code in sorted(by_language.keys()):
            member = f"{lang_code}_subtask1.jsonl"
            lines = []
            for assignment in by_language[lang_code]:
                record = {
                    "word": assignment.target,
                    "sentence_id": assignment.usage_id,
                    "label": _integer_sense_ids(assignment),
                }
                lines.append(json.dumps(record, ensure_ascii=False))
            archive.writestr(member, ("\n".join(lines) + "\n").encode("utf-8"))
            written.append(member)
    return written


def _integer_sense_ids(assignment: Assignment) -> list[int]:
    """Convert sense id strings to distinct integer labels for official JSONL."""
    if not assignment.senses:
        raise ValueError(f"{assignment.usage_id} has no sense id.")
    result: list[int] = []
    seen: set[int] = set()
    for sense in assignment.senses:
        try:
            value = int(sense)
        except ValueError as exc:
            raise ValueError(
                f"{assignment.usage_id} has non-integer sense id {sense!r}; "
                "official SemEval-2027 JSONL requires integer labels."
            ) from exc
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
