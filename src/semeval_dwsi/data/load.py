"""
Read Subtask 1a usage files into Usage records.

This is the only module that knows column names. The official SemEval
column layout is not in this repository. The aliases accept the fields
named in the task description and the tab-separated word-usage tables
used by the Diachronic Word Usage Graph resources: lemma, date,
identifier, context, and character indexes. TSV files are split on tabs,
and quotation marks stay part of the sentence. CSV files use ordinary
quoting. JSON Lines is the format of data/examples/mouse.jsonl.

Character indexes are exclusive-end Python slices into the context.
When indexes_target_sentence is present, the stored sentence is that
slice and the target offsets are shifted into it.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

from semeval_dwsi.data.schema import Usage
from semeval_dwsi.data.targets import TargetSpanError, span_from_whitespace_token

logger = logging.getLogger(__name__)


class UsageFileError(ValueError):
    """A usage file or a gold file cannot be turned into Usage records."""


# First matching alias wins, so an explicit gold_senses column beats a
# generic senses column when both are present.
_ALIASES: dict[str, tuple[str, ...]] = {
    "usage_id": ("usage_id", "sentence_id", "identifier", "id", "usage"),
    "language": ("language", "lang"),
    "target": ("target", "target_word", "lemma", "word"),
    "sentence": ("sentence", "context", "text", "usage_text"),
    "year": ("year", "date", "publication_year"),
    "char_start": ("char_start", "start", "target_start"),
    "char_end": ("char_end", "end", "target_end"),
    "char_span": (
        "indexes_target_token",
        "target_span",
        "span",
        "char_span",
    ),
    "sentence_span": ("indexes_target_sentence", "sentence_span"),
    "target_token_index": ("target_token_index", "token_index"),
    "gold_senses": (
        "gold_senses",
        "gold",
        "gold_label",
        "label",
        "labels",
        "sense",
        "senses",
        "cluster",
    ),
    "definition": ("definition", "gloss", "sense_definition"),
    "grouping": ("grouping", "period_label", "period", "time_period", "bin"),
}

_LANGUAGE_ALIASES = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "sv": "sv",
    "swe": "sv",
    "swedish": "sv",
    "it": "it",
    "ita": "it",
    "italian": "it",
    "es": "es",
    "spa": "es",
    "spanish": "es",
    "nl": "nl",
    "nld": "nl",
    "dut": "nl",
    "dutch": "nl",
    "ru": "ru",
    "rus": "ru",
    "russian": "ru",
}

_SKIP_FILE_NAMES = {
    "judgments.csv",
    "judgments.tsv",
    "senses.csv",
    "senses.tsv",
    "judgments_senses.csv",
    "judgments_senses.tsv",
    "annotators.csv",
    "annotators.tsv",
}

_DATA_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv"}


def load_usages(
    path: Path | str, default_language: str | None = None
) -> list[Usage]:
    """
    Read usages from a file or a directory of files.

    Inputs:
        path: A JSONL, JSON, CSV, or TSV file, or a directory that
            contains them. Directories are searched recursively.
            Judgment and sense-inventory files are skipped by name.
        default_language: Language used when a row has no language
            column and no parent folder names a known language.

    Outputs:
        Usage records in file order. gold_senses is None when the row
        has no gold column.

    Raises:
        UsageFileError: The path is missing, a requested file has no
            usage columns, or two rows share a usage id.
    """
    source = Path(path)
    if not source.exists():
        raise UsageFileError(f"Usage path does not exist: {source}")
    if source.is_file():
        usages = _load_file(
            source,
            default_language,
            strict=True,
            language_hint=language_from_path(source),
        )
    elif source.is_dir():
        usages = _load_directory(source, default_language)
    else:
        raise UsageFileError(f"Usage path is neither a file nor a directory: {source}")
    _reject_duplicate_ids(usages)
    return usages


def attach_gold(usages: list[Usage], gold_path: Path | str) -> list[Usage]:
    """
    Copy adjudicated sense labels onto usages.

    Inputs:
        usages: Records already loaded from the usage files.
        gold_path: JSONL, CSV, or TSV with one row per usage id and a
            gold-sense cell. The file does not need the sentence or the
            year. This is the adjudicated label, not one row per annotator.
            Extra ids in the gold file are ignored.

    Outputs:
        A new list in the same order. A usage missing from the gold file
        keeps gold_senses None and is not scored.

    Raises:
        UsageFileError: The gold file has duplicate ids or matches no usage.
    """
    from dataclasses import replace

    gold_by_id = _read_gold_labels(Path(gold_path))
    if not gold_by_id:
        raise UsageFileError(
            "The gold file has no sense labels. Expected a column such as gold_senses."
        )
    attached = []
    matched = 0
    for usage in usages:
        labels = gold_by_id.get(usage.usage_id)
        if labels is None:
            attached.append(usage)
            continue
        matched += 1
        attached.append(replace(usage, gold_senses=labels))
    if matched == 0:
        raise UsageFileError(
            "The gold file did not match any loaded usage id. "
            "Check that both files use the same identifier column."
        )
    # The log reports how many development labels were joined. Scoring
    # uses only those rows; unlabeled rows can still affect cluster cuts.
    logger.info("Attached gold senses to %d of %d usages.", matched, len(usages))
    return attached


def _read_gold_labels(path: Path) -> dict[str, tuple[str, ...]]:
    """
    Read adjudicated sense labels without requiring a full usage row.

    Inputs:
        path: JSONL, JSON, CSV, or TSV containing a usage id and a sense cell.

    Outputs:
        Usage id to the sense tuple. Rows with an empty sense cell are omitted.

    Raises:
        UsageFileError: An id is repeated or the file cannot be parsed.
    """
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        rows = _read_json_records(path)
    elif suffix == ".csv":
        rows = _read_delimited(path, delimiter=",", quoted=True)
    elif suffix == ".tsv":
        rows = _read_delimited(path, delimiter="\t", quoted=False)
    else:
        raise UsageFileError(f"Unsupported gold file type: {path.name}")
    labels: dict[str, tuple[str, ...]] = {}
    for line_number, row in rows:
        fields = _canonicalize(row)
        usage_id = _required_text(fields, "usage_id", f"{path}:{line_number}")
        if usage_id in labels:
            raise UsageFileError(f"Duplicate usage id in the gold file: {usage_id}.")
        senses = _parse_senses(fields.get("gold_senses"))
        if senses:
            labels[usage_id] = senses
    return labels


def normalize_language(value: str) -> str:
    """
    Map a language name onto a short code when the name is known.

    Inputs:
        value: A code or a name such as "Swedish" or "en".

    Outputs:
        A known code (en, sv, it, es, nl, ru) or the lower-cased input
        when the name is not in the task's language list.
    """
    key = value.strip().casefold().replace("_", "-")
    if key in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[key]
    head = key.split("-", 1)[0]
    if head in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[head]
    return key


def _load_directory(source: Path, default_language: str | None) -> list[Usage]:
    """
    Load every usage file under a directory.

    Inputs:
        source: Directory root.
        default_language: Language applied when a file does not name one.

    Outputs:
        Usage records from the files that have usage columns. Files that
        do not look like usage tables are skipped with a warning.
    """
    files = [
        path
        for path in source.rglob("*")
        if path.is_file()
        and path.suffix.lower() in _DATA_SUFFIXES
        and path.name.lower() not in _SKIP_FILE_NAMES
    ]
    if not files:
        raise UsageFileError(f"No usage files found under {source}.")
    usages: list[Usage] = []
    for path in sorted(files):
        hint = language_from_path(path)
        try:
            usages.extend(
                _load_file(
                    path,
                    default_language,
                    strict=False,
                    language_hint=hint,
                )
            )
        except UsageFileError as exc:
            logger.warning("Skipping %s: %s", path, exc)
    if not usages:
        raise UsageFileError(f"No usable usage rows found under {source}.")
    return usages


def language_from_path(path: Path) -> str | None:
    """
    Infer a language from the nearest parent folder name.

    Inputs:
        path: A usage file path such as data/raw/swedish/mouse/uses.tsv.

    Outputs:
        A language code, or None when no parent folder is a known language.
    """
    for parent in path.parents:
        normalized = _LANGUAGE_ALIASES.get(parent.name.casefold())
        if normalized:
            return normalized
    return None


def _load_file(
    path: Path,
    default_language: str | None,
    strict: bool,
    language_hint: str | None,
) -> list[Usage]:
    """
    Load one file.

    Inputs:
        path: JSON, JSONL, CSV, or TSV path.
        default_language: Explicit language from the config or the CLI.
        strict: When true, a missing column is an error. When false, the
            caller is loading a directory and may skip the file.
        language_hint: Language inferred from a parent folder.

    Outputs:
        Usage records from this file.
    """
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        rows = _read_json_records(path)
    elif suffix == ".csv":
        rows = _read_delimited(path, delimiter=",", quoted=True)
    elif suffix == ".tsv":
        rows = _read_delimited(path, delimiter="\t", quoted=False)
    else:
        raise UsageFileError(f"Unsupported usage file type: {path.name}")
    usages = [
        _usage_from_row(row, path, line_number, default_language, language_hint)
        for line_number, row in rows
    ]
    if not usages and strict:
        raise UsageFileError(f"{path} contains no usage rows.")
    if not usages:
        raise UsageFileError(f"{path} contains no usage rows.")
    return usages


def _read_json_records(path: Path) -> list[tuple[int, dict]]:
    """
    Read a JSON array or a JSON Lines file.

    Inputs:
        path: Text file. A leading "[" selects a JSON array. Otherwise
            each non-empty line is one JSON object.

    Outputs:
        Pairs of line number and object. Array items use their position
        starting at 1 as the line number.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise UsageFileError(f"Could not read {path}: {exc}") from exc
    if text.lstrip().startswith("["):
        # json.loads reads the whole array into Python objects.
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise UsageFileError(f"{path}: {exc}") from exc
        if not isinstance(payload, list):
            raise UsageFileError(f"{path} must contain a list of usage objects.")
        return _indexed_objects(payload, path)
    records = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise UsageFileError(f"{path}:{line_number}: {exc}") from exc
        if not isinstance(item, dict):
            raise UsageFileError(f"{path}:{line_number}: each JSON value must be an object.")
        records.append((line_number, item))
    return records


def _indexed_objects(payload: list, path: Path) -> list[tuple[int, dict]]:
    """
    Number the objects in a JSON array.

    Inputs:
        payload: Decoded JSON list.
        path: File name used in errors.

    Outputs:
        Pairs of 1-based index and object.
    """
    records = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise UsageFileError(f"{path}:{index}: each JSON value must be an object.")
        records.append((index, item))
    return records


def _read_delimited(
    path: Path, delimiter: str, quoted: bool
) -> list[tuple[int, dict]]:
    """
    Read a CSV or a tab-separated usage table.

    Inputs:
        path: Table path.
        delimiter: Field separator.
        quoted: When true, quotation marks are CSV syntax. When false,
            the file is split on the delimiter and quotation marks remain
            characters in the sentence. Word-usage TSV files use the
            second convention.

    Outputs:
        Pairs of line number and a mapping of original header to cell.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise UsageFileError(f"Could not read {path}: {exc}") from exc
    lines = text.splitlines()
    if not lines:
        raise UsageFileError(f"{path} is empty.")
    if quoted:
        return _read_quoted_csv(path, delimiter)
    header = lines[0].split(delimiter)
    records = []
    for line_number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        cells = line.split(delimiter)
        if len(cells) != len(header):
            raise UsageFileError(
                f"{path}:{line_number}: expected {len(header)} columns and found "
                f"{len(cells)}. A tab inside a sentence causes this in a TSV file."
            )
        records.append((line_number, dict(zip(header, cells))))
    return records


def _read_quoted_csv(path: Path, delimiter: str) -> list[tuple[int, dict]]:
    """
    Read a CSV in which quotation marks are syntax.

    Inputs:
        path: CSV path.
        delimiter: Field separator.

    Outputs:
        Pairs of line number and a mapping of header to cell.
    """
    records = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        # DictReader maps each data line through the header. Quoted commas
        # stay inside the sentence cell.
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            raise UsageFileError(f"{path} has no header.")
        for line_number, row in enumerate(reader, start=2):
            if row is None:
                continue
            if all(value in (None, "") for value in row.values()):
                continue
            records.append((line_number, dict(row)))
    return records


def _usage_from_row(
    row: dict,
    path: Path,
    line_number: int,
    default_language: str | None,
    language_hint: str | None,
) -> Usage:
    """
    Convert one mapping into a Usage.

    Inputs:
        row: Header or JSON keys to cell values.
        path: Source path, included in errors.
        line_number: Location of the row.
        default_language: Language from the CLI or config.
        language_hint: Language inferred from a folder name.

    Outputs:
        One Usage. The definition cell is stored and not interpreted.
    """
    fields = _canonicalize(row)
    location = f"{path}:{line_number}"
    usage_id = _required_text(fields, "usage_id", location)
    target = _required_text(fields, "target", location)
    sentence = fields.get("sentence")
    if not isinstance(sentence, str) or not sentence.strip():
        raise UsageFileError(f"{location}: missing sentence.")
    language = _resolve_language(fields.get("language"), default_language, language_hint)
    if language is None:
        raise UsageFileError(
            f"{location}: missing language. Add a language column, a language "
            "folder, or default_language in the config."
        )
    year = _parse_year(fields.get("year"), usage_id)
    char_start, char_end, token_index = _target_location(fields, usage_id)
    if (
        fields.get("sentence_span") is not None
        and char_start is None
        and token_index is not None
    ):
        # The token index addresses the original context. Convert it to
        # character offsets before the sentence window shifts the text.
        try:
            char_start, char_end = span_from_whitespace_token(
                sentence, token_index, usage_id
            )
        except TargetSpanError as exc:
            raise UsageFileError(str(exc)) from exc
        token_index = None
    sentence, char_start, char_end = _crop_sentence(
        sentence, fields.get("sentence_span"), char_start, char_end, usage_id
    )
    if char_start is not None:
        token_index = None
    definition = fields.get("definition")
    grouping = fields.get("grouping")
    return Usage(
        usage_id=usage_id,
        language=normalize_language(str(language)),
        target=str(target).strip(),
        sentence=sentence,
        year=year,
        char_start=char_start,
        char_end=char_end,
        target_token_index=token_index,
        gold_senses=_parse_senses(fields.get("gold_senses")),
        definition=str(definition).strip() if isinstance(definition, str) and definition.strip() else None,
        grouping=str(grouping).strip() if isinstance(grouping, str) and grouping.strip() else None,
    )


def _canonicalize(row: dict) -> dict[str, object]:
    """
    Rename known columns to the internal field names.

    Inputs:
        row: Original keys and values. Unknown columns are ignored so an
            official file can carry extra metadata.

    Outputs:
        A mapping whose keys are the names in _ALIASES. The first alias
        listed for a field wins when several of its columns are present.
    """
    lowered: dict[str, object] = {}
    for key, value in row.items():
        if key is None:
            continue
        lowered.setdefault(str(key).strip().lower(), value)
    found: dict[str, object] = {}
    for canonical, aliases in _ALIASES.items():
        for alias in aliases:
            value = lowered.get(alias)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            found[canonical] = value
            break
    return found


def _required_text(fields: dict[str, object], key: str, location: str) -> str:
    """
    Read a required text cell.

    Inputs:
        fields: Canonical row.
        key: Field name.
        location: File and line used in the error.

    Outputs:
        The stripped text.
    """
    value = fields.get(key)
    if value is None or not str(value).strip():
        aliases = ", ".join(_ALIASES[key])
        raise UsageFileError(f"{location}: missing {key}. Accepted columns: {aliases}.")
    return str(value).strip()


def _resolve_language(
    column_value: object,
    default_language: str | None,
    language_hint: str | None,
) -> str | None:
    """
    Choose the language of a row.

    Inputs:
        column_value: Cell from the file, if any.
        default_language: Explicit override from the config or CLI.
        language_hint: Folder-name inference.

    Outputs:
        The language text to normalize, or None when every source is empty.
        The column wins, then the explicit override, then the folder.
    """
    if column_value is not None and str(column_value).strip():
        return str(column_value)
    if default_language:
        return default_language
    return language_hint


def _parse_year(value: object, usage_id: str) -> int:
    """
    Read a publication year.

    Inputs:
        value: An integer year or a date string. A range such as
            "1880-1890" uses the starting year.
        usage_id: Row id used in the error.

    Outputs:
        The year as an integer.
    """
    if isinstance(value, bool) or value is None:
        raise UsageFileError(f"{usage_id}: missing publication year.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise UsageFileError(f"{usage_id}: publication year {value!r} is not a whole year.")
        return int(value)
    text = str(value).strip()
    # A leading signed year is enough. The rest may be a month, a day, or
    # the end of a range.
    match = re.fullmatch(r"(-?\d{1,4})(?:[./-].*)?", text)
    if match is None:
        raise UsageFileError(f"{usage_id}: could not read a year from {value!r}.")
    return int(match.group(1))


def _target_location(
    fields: dict[str, object], usage_id: str
) -> tuple[int | None, int | None, int | None]:
    """
    Read the target location cells before sentence cropping.

    Inputs:
        fields: Canonical row.
        usage_id: Row id used in the error.

    Outputs:
        char_start, char_end, and a whitespace token index. The index is
        set only when the span cell is a single integer and no character
        span was given. Offsets still refer to the original context.
    """
    start = _optional_int(fields.get("char_start"), usage_id, "char_start")
    end = _optional_int(fields.get("char_end"), usage_id, "char_end")
    if (start is None) != (end is None):
        raise UsageFileError(f"{usage_id}: char_start and char_end must be supplied together.")
    token_index = _optional_int(
        fields.get("target_token_index"), usage_id, "target_token_index"
    )
    span_value = fields.get("char_span")
    if start is None and span_value is not None:
        span_start, span_end, span_token = _parse_flexible_span(span_value, usage_id)
        start, end = span_start, span_end
        if token_index is None:
            token_index = span_token
    return start, end, token_index


def _parse_flexible_span(
    value: object, usage_id: str
) -> tuple[int | None, int | None, int | None]:
    """
    Parse a character span or a token index from one cell.

    Inputs:
        value: "start:end", or a single token index.
        usage_id: Row id used in the error.

    Outputs:
        start, end, token_index. Exactly one of the span or the token
        index is filled.
    """
    text = str(value).strip()
    if ":" in text:
        left, right = text.split(":", 1)
        try:
            return int(left), int(right), None
        except ValueError as exc:
            raise UsageFileError(
                f"{usage_id}: target span {value!r} must look like 12:20."
            ) from exc
    try:
        return None, None, int(text)
    except ValueError as exc:
        raise UsageFileError(
            f"{usage_id}: target span {value!r} must look like 12:20 or a token index."
        ) from exc


def _crop_sentence(
    context: str,
    sentence_span: object,
    token_start: int | None,
    token_end: int | None,
    usage_id: str,
) -> tuple[str, int | None, int | None]:
    """
    Restrict a context to the marked sentence and shift the target.

    Inputs:
        context: Full context cell.
        sentence_span: Optional "start:end" character span of the sentence
            inside the context. Absent means the context is already the
            sentence.
        token_start: Target start in the original context, if known.
        token_end: Target end in the original context, if known.
        usage_id: Row id used in the error.

    Outputs:
        The sentence text and target offsets relative to that sentence.
        A whitespace token index is unchanged because cropping happens
        only for character spans.
    """
    if sentence_span is None:
        return context, token_start, token_end
    sent_start, sent_end, _token = _parse_flexible_span(sentence_span, usage_id)
    if sent_start is None or sent_end is None:
        raise UsageFileError(f"{usage_id}: sentence span must look like 0:30.")
    if not (0 <= sent_start < sent_end <= len(context)):
        raise UsageFileError(
            f"{usage_id}: sentence span {sent_start}:{sent_end} is outside the context."
        )
    if token_start is None or token_end is None:
        return context[sent_start:sent_end], None, None
    if token_start < sent_start or token_end > sent_end:
        raise UsageFileError(
            f"{usage_id}: target span {token_start}:{token_end} falls outside "
            f"the sentence span {sent_start}:{sent_end}."
        )
    return context[sent_start:sent_end], token_start - sent_start, token_end - sent_start


def _optional_int(value: object, usage_id: str, field: str) -> int | None:
    """
    Read an optional integer cell.

    Inputs:
        value: Missing, blank, or an integer.
        usage_id: Row id used in the error.
        field: Field name used in the error.

    Outputs:
        None when the cell is empty, otherwise the integer.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool) or isinstance(value, float):
        raise UsageFileError(f"{usage_id}: {field} must be an integer.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise UsageFileError(f"{usage_id}: {field} must be an integer.") from exc


def _parse_senses(value: object) -> tuple[str, ...] | None:
    """
    Parse a gold sense cell.

    Inputs:
        value: None, a list, a JSON list string, or a string separated by
            commas, bars, or semicolons. The words "none" and "null" mean
            the usage has no gold label.

    Outputs:
        A tuple of sense ids with blanks removed and order preserved, or
        None when the cell is empty.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value]
    else:
        text = str(value).strip()
        if not text or text.casefold() in {"none", "null"}:
            return None
        if text.startswith("["):
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise UsageFileError(f"Could not parse sense list {text!r}.") from exc
            if not isinstance(loaded, list):
                raise UsageFileError(f"Sense list {text!r} must be a JSON list.")
            parts = [str(item).strip() for item in loaded]
        else:
            parts = [part.strip() for part in re.split(r"[|,;]", text)]
    senses = tuple(dict.fromkeys(part for part in parts if part))
    return senses or None


def _reject_duplicate_ids(usages: list[Usage]) -> None:
    """
    Reject a collection that uses one id for two rows.

    Inputs:
        usages: Loaded rows.

    Outputs:
        None. The function returns when every usage_id is unique.
    """
    seen: set[str] = set()
    for usage in usages:
        if usage.usage_id in seen:
            raise UsageFileError(f"Duplicate usage id {usage.usage_id}.")
        seen.add(usage.usage_id)
