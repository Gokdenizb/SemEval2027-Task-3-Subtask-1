"""
Write the Subtask 1a submission table.

The official column header has not been published. This writer emits a
tab-separated file with usage_id and a comma-separated sense list. The
header row can be turned off in the config when the scorer rejects it.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from semeval_dwsi.data.schema import Assignment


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
