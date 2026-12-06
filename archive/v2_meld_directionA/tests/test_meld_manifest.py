"""Contract tests for the MELD utterance-to-media manifest."""

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from src.data.meld_manifest import build_meld_manifest, write_data_audit


HEADERS = [
    "Sr No.",
    "Utterance",
    "Speaker",
    "Emotion",
    "Sentiment",
    "Dialogue_ID",
    "Utterance_ID",
    "Season",
    "Episode",
    "StartTime",
    "EndTime",
]


def write_split_csv(root: Path, filename: str, rows: list[dict[str, str]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def meld_row(
    serial: str,
    dialogue_id: str,
    utterance_id: str,
    sentiment: str = "neutral",
) -> dict[str, str]:
    return {
        "Sr No.": serial,
        "Utterance": f"utterance {serial}",
        "Speaker": "Speaker",
        "Emotion": "neutral",
        "Sentiment": sentiment,
        "Dialogue_ID": dialogue_id,
        "Utterance_ID": utterance_id,
        "Season": "1",
        "Episode": "1",
        "StartTime": "00:00:00,000",
        "EndTime": "00:00:01,000",
    }


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_build_manifest_keeps_split_local_dialogue_ids_distinct_and_records_media_status(
    tmp_path: Path,
) -> None:
    """Dropping the split from a key must be caught because MELD reuses dialogue IDs."""
    annotations = tmp_path / "annotations"
    media = tmp_path / "media"
    output = tmp_path / "meld_manifest.csv"
    write_split_csv(annotations, "train_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "dev_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "test_sent_emo.csv", [meld_row("1", "0", "0")])
    available_clip = media / "train_splits" / "dia0_utt0.mp4"
    available_clip.parent.mkdir(parents=True)
    available_clip.touch()

    audit = build_meld_manifest(annotations, media, output)

    rows = read_manifest(output)
    assert [row["utterance_key"] for row in rows] == [
        "train/0/0",
        "dev/0/0",
        "test/0/0",
    ]
    assert rows[0]["media_status"] == "available"
    assert rows[0]["media_failure_reason"] == ""
    assert rows[0]["media_path"] == str(available_clip)
    assert rows[1]["media_status"] == "missing"
    assert rows[1]["media_failure_reason"] == "expected_mp4_not_found"
    assert rows[2]["media_status"] == "missing"
    assert audit.row_counts == {"train": 1, "dev": 1, "test": 1}
    assert audit.missing_media_counts == {"train": 0, "dev": 1, "test": 1}


def test_build_manifest_rejects_duplicate_utterance_key_within_split(tmp_path: Path) -> None:
    """A repeated dialogue/utterance pair in one split must not be silently retained."""
    annotations = tmp_path / "annotations"
    media = tmp_path / "media"
    output = tmp_path / "meld_manifest.csv"
    write_split_csv(
        annotations,
        "train_sent_emo.csv",
        [meld_row("1", "7", "3"), meld_row("2", "7", "3")],
    )
    write_split_csv(annotations, "dev_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "test_sent_emo.csv", [meld_row("1", "0", "0")])

    with pytest.raises(ValueError, match="Duplicate utterance key: train/7/3"):
        build_meld_manifest(annotations, media, output)


def test_build_manifest_rejects_a_source_csv_missing_required_columns(tmp_path: Path) -> None:
    """An annotation schema change must fail before it can yield a partial manifest."""
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    media = tmp_path / "media"
    output = tmp_path / "meld_manifest.csv"
    with (annotations / "train_sent_emo.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS[:-1])
        writer.writeheader()
        writer.writerow({header: "x" for header in HEADERS[:-1]})
    write_split_csv(annotations, "dev_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "test_sent_emo.csv", [meld_row("1", "0", "0")])

    with pytest.raises(ValueError, match="missing required columns: EndTime"):
        build_meld_manifest(annotations, media, output)


def test_write_data_audit_reports_counts_and_the_media_validation_limit(
    tmp_path: Path,
) -> None:
    """Replacing a missing-media count or claiming decode validation must be visible."""
    annotations = tmp_path / "annotations"
    media = tmp_path / "media"
    manifest = tmp_path / "meld_manifest.csv"
    audit_path = tmp_path / "data_audit.md"
    write_split_csv(
        annotations,
        "train_sent_emo.csv",
        [meld_row("1", "0", "0", sentiment="negative")],
    )
    write_split_csv(
        annotations,
        "dev_sent_emo.csv",
        [meld_row("1", "0", "0", sentiment="neutral")],
    )
    write_split_csv(
        annotations,
        "test_sent_emo.csv",
        [meld_row("1", "0", "0", sentiment="positive")],
    )
    available_clip = media / "train_splits" / "dia0_utt0.mp4"
    available_clip.parent.mkdir(parents=True)
    available_clip.touch()

    audit = build_meld_manifest(annotations, media, manifest)
    write_data_audit(
        audit,
        audit_path,
        annotation_root=annotations,
        media_root=media,
        manifest_path=manifest,
    )

    text = audit_path.read_text(encoding="utf-8")
    assert "| train | 1 | 1 | 0 | 1 |" in text
    assert "| dev | 1 | 1 | 1 | 0 |" in text
    assert "| test | 1 | 1 | 1 | 0 |" in text
    assert "| negative | 1 | 0 | 0 |" in text
    assert "| neutral | 0 | 1 | 0 |" in text
    assert "| positive | 0 | 0 | 1 |" in text
    assert "This audit checks path presence only; it does not claim MP4 decode readability." in text


def test_manifest_module_cli_writes_both_task_one_artifacts(tmp_path: Path) -> None:
    """Removing the CLI must be caught before Task 1 becomes non-reproducible."""
    annotations = tmp_path / "annotations"
    media = tmp_path / "media"
    manifest = tmp_path / "outputs" / "meld_manifest.csv"
    audit_path = tmp_path / "outputs" / "data_audit.md"
    write_split_csv(annotations, "train_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "dev_sent_emo.csv", [meld_row("1", "0", "0")])
    write_split_csv(annotations, "test_sent_emo.csv", [meld_row("1", "0", "0")])

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.meld_manifest",
            "--annotations",
            str(annotations),
            "--media-root",
            str(media),
            "--manifest",
            str(manifest),
            "--audit",
            str(audit_path),
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert manifest.is_file()
    assert audit_path.is_file()
    assert f"Wrote manifest: {manifest}" in result.stdout
    assert f"Wrote audit: {audit_path}" in result.stdout
