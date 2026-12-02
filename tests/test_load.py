"""
Tests for usage loading, including word-usage tables and gold joins.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from semeval_dwsi.data.load import UsageFileError, attach_gold, load_usages

ROOT = Path(__file__).resolve().parents[1]


def test_example_file_marks_every_mouse() -> None:
    """The checked-in example uses exclusive character offsets."""
    usages = load_usages(ROOT / "data" / "examples" / "mouse.jsonl")
    assert [usage.usage_id for usage in usages] == [
        "en_mouse_1",
        "en_mouse_2",
        "en_mouse_3",
        "en_mouse_4",
    ]
    for usage in usages:
        assert usage.char_start is not None and usage.char_end is not None
        assert usage.sentence[usage.char_start : usage.char_end] == "mouse"
    assert usages[3].gold_senses == ("animal", "device")
    assert usages[0].definition is None


def test_csv_keeps_a_comma_inside_the_sentence(tmp_path: Path) -> None:
    """CSV quoting is syntax, so a comma in the sentence stays in one cell."""
    path = tmp_path / "uses.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["usage_id", "language", "target", "sentence", "year", "definition"])
        writer.writerow(["u1", "English", "bank", "A bank, by the river.", "1900", "financial"])
    usages = load_usages(path)
    assert usages[0].sentence == "A bank, by the river."
    assert usages[0].language == "en"
    assert usages[0].year == 1900
    assert usages[0].definition == "financial"


def test_tsv_quotes_are_part_of_the_sentence_and_language_comes_from_the_folder(
    tmp_path: Path,
) -> None:
    """A DWUG-style TSV keeps quotation marks and crops the marked sentence."""
    context = 'BEFORE. The "mouse" ran. AFTER'
    sentence = 'The "mouse" ran.'
    sentence_start = context.index(sentence)
    sentence_end = sentence_start + len(sentence)
    target_start = context.index("mouse")
    target_end = target_start + len("mouse")
    folder = tmp_path / "swedish" / "mouse"
    folder.mkdir(parents=True)
    uses = folder / "uses.tsv"
    header = (
        "lemma\tpos\tdate\tgrouping\tidentifier\tdescription\tcontext\t"
        "indexes_target_token\tindexes_target_sentence\n"
    )
    row = (
        f"mouse\tNOUN\t1891-05-02\t1880-1894\tsv1\t\t{context}\t"
        f"{target_start}:{target_end}\t{sentence_start}:{sentence_end}\n"
    )
    uses.write_text(header + row, encoding="utf-8")
    (folder / "judgments.tsv").write_text("id1\tid2\tannotator\tjudgment\n", encoding="utf-8")
    usages = load_usages(tmp_path)
    assert len(usages) == 1
    usage = usages[0]
    assert usage.language == "sv"
    assert usage.year == 1891
    assert usage.grouping == "1880-1894"
    assert usage.sentence == sentence
    assert usage.sentence[usage.char_start : usage.char_end] == "mouse"
    assert '"' in usage.sentence


def test_gold_file_can_contain_only_ids_and_labels(tmp_path: Path) -> None:
    """Adjudicated labels join by usage id and do not need the sentence."""
    usages_path = tmp_path / "usages.jsonl"
    usages_path.write_text(
        '{"usage_id": "u1", "language": "en", "target": "mouse", '
        '"sentence": "The mouse ran.", "year": 1891}\n',
        encoding="utf-8",
    )
    gold_path = tmp_path / "gold.tsv"
    gold_path.write_text("identifier\tgold_senses\nu1\tanimal|device\nu9\tanimal\n", encoding="utf-8")
    attached = attach_gold(load_usages(usages_path), gold_path)
    assert attached[0].gold_senses == ("animal", "device")


def test_swedish_subtask1_files_join_on_sentence_id(tmp_path: Path) -> None:
    """Official Swedish rows use sentence_id, text, start/end, and a separate label file."""
    folder = tmp_path / "SV"
    folder.mkdir()
    (folder / "usages.jsonl").write_text(
        '{"word": "kvinna", "sentence_id": "137d9286_62_69", "text": "olyckliga kvinnor", '
        '"period_label": "1880-1883", "start": 10, "end": 17, "year": "1883"}\n',
        encoding="utf-8",
    )
    (folder / "subtask1.jsonl").write_text(
        '{"word": "kvinna", "period_label": "1880-1883", "sentence_id": "137d9286_62_69", "label": [3]}\n',
        encoding="utf-8",
    )
    usages = load_usages(folder / "usages.jsonl")
    assert usages[0].language == "sv"
    assert usages[0].usage_id == "137d9286_62_69"
    assert usages[0].target == "kvinna"
    assert usages[0].sentence[usages[0].char_start : usages[0].char_end] == "kvinnor"
    assert usages[0].grouping == "1880-1883"
    attached = attach_gold(usages, folder / "subtask1.jsonl")
    assert attached[0].gold_senses == ("3",)


def test_duplicate_usage_id_is_rejected(tmp_path: Path) -> None:
    """Two rows with one id would make the submission ambiguous."""
    path = tmp_path / "uses.jsonl"
    row = (
        '{"usage_id": "u1", "language": "en", "target": "mouse", '
        '"sentence": "The mouse ran.", "year": 1891}\n'
    )
    path.write_text(row + row, encoding="utf-8")
    with pytest.raises(UsageFileError, match="Duplicate usage id"):
        load_usages(path)
