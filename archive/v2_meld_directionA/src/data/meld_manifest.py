"""Build a traceable MELD utterance-to-media manifest."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


SPLIT_FILES = {
    "train": "train_sent_emo.csv",
    "dev": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}

REQUIRED_COLUMNS = (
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
)

MANIFEST_COLUMNS = (
    "utterance_key",
    "split",
    "dialogue_id",
    "utterance_id",
    "speaker",
    "utterance",
    "sentiment",
    "emotion",
    "season",
    "episode",
    "start_time",
    "end_time",
    "media_path",
    "media_status",
    "media_failure_reason",
)


@dataclass(frozen=True)
class ManifestAudit:
    """Summary statistics produced alongside the utterance-level manifest."""

    row_counts: dict[str, int]
    dialogue_counts: dict[str, int]
    missing_media_counts: dict[str, int]
    sentiment_class_counts: dict[str, dict[str, int]]


def build_meld_manifest(
    annotation_root: Path, media_root: Path, output_path: Path
) -> ManifestAudit:
    """Parse MELD's official split files and write one row per utterance."""
    rows: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    row_counts: dict[str, int] = {}
    dialogue_ids: dict[str, set[str]] = {}
    missing_media_counts: dict[str, int] = {}
    sentiment_class_counts: dict[str, dict[str, int]] = {}

    for split, filename in SPLIT_FILES.items():
        source_path = annotation_root / filename
        source_rows = _read_source_rows(source_path)
        row_counts[split] = len(source_rows)
        dialogue_ids[split] = set()
        missing_media_counts[split] = 0
        sentiment_class_counts[split] = {}

        for source_row in source_rows:
            dialogue_id = source_row["Dialogue_ID"]
            utterance_id = source_row["Utterance_ID"]
            utterance_key = f"{split}/{dialogue_id}/{utterance_id}"
            if utterance_key in seen_keys:
                raise ValueError(f"Duplicate utterance key: {utterance_key}")
            seen_keys.add(utterance_key)
            dialogue_ids[split].add(dialogue_id)

            media_path = _find_or_expect_media_path(
                media_root, split, dialogue_id, utterance_id
            )
            media_status = "available" if media_path.is_file() else "missing"
            failure_reason = "" if media_status == "available" else "expected_mp4_not_found"
            if media_status == "missing":
                missing_media_counts[split] += 1

            sentiment = source_row["Sentiment"]
            sentiment_class_counts[split][sentiment] = (
                sentiment_class_counts[split].get(sentiment, 0) + 1
            )
            rows.append(
                {
                    "utterance_key": utterance_key,
                    "split": split,
                    "dialogue_id": dialogue_id,
                    "utterance_id": utterance_id,
                    "speaker": source_row["Speaker"],
                    "utterance": source_row["Utterance"],
                    "sentiment": sentiment,
                    "emotion": source_row["Emotion"],
                    "season": source_row["Season"],
                    "episode": source_row["Episode"],
                    "start_time": source_row["StartTime"],
                    "end_time": source_row["EndTime"],
                    "media_path": str(media_path),
                    "media_status": media_status,
                    "media_failure_reason": failure_reason,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return ManifestAudit(
        row_counts=row_counts,
        dialogue_counts={split: len(ids) for split, ids in dialogue_ids.items()},
        missing_media_counts=missing_media_counts,
        sentiment_class_counts=sentiment_class_counts,
    )


def write_data_audit(
    audit: ManifestAudit,
    output_path: Path,
    *,
    annotation_root: Path,
    media_root: Path,
    manifest_path: Path,
) -> None:
    """Write the Task 1 data audit without overstating media validation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MELD Data Audit",
        "",
        "## Sources and validation scope",
        "",
        f"- Annotation root: `{annotation_root}`",
        f"- Media root: `{media_root}`",
        f"- Manifest: `{manifest_path}`",
        "- This audit checks path presence only; it does not claim MP4 decode readability.",
        "  Decode validation is deferred to feature extraction (Task 2).",
        "",
        "## Official-split row and media counts",
        "",
        "| Split | Rows | Dialogues | Missing MP4 | Present MP4 |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in SPLIT_FILES:
        rows = audit.row_counts[split]
        missing = audit.missing_media_counts[split]
        lines.append(
            f"| {split} | {rows} | {audit.dialogue_counts[split]} | {missing} | {rows - missing} |"
        )

    lines.extend(
        [
            "",
            "## Sentiment-class counts",
            "",
            "| Sentiment | train | dev | test |",
            "|---|---:|---:|---:|",
        ]
    )
    labels = _sentiment_labels(audit)
    for label in labels:
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(
                str(audit.sentiment_class_counts[split].get(label, 0))
                for split in SPLIT_FILES
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Contract decision",
            "",
            "`Dialogue_ID` is split-local in MELD. The authoritative identity is "
            "`split/dialogue_id/utterance_id`; dialogue identifiers are not treated as "
            "globally unique across train, dev, and test.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _sentiment_labels(audit: ManifestAudit) -> list[str]:
    canonical = ["negative", "neutral", "positive"]
    observed = {
        label
        for class_counts in audit.sentiment_class_counts.values()
        for label in class_counts
    }
    return canonical + sorted(observed.difference(canonical))


def main(argv: list[str] | None = None) -> int:
    """Create the Task 1 manifest and audit from official MELD annotations."""
    parser = argparse.ArgumentParser(
        description="Build the MELD utterance-to-media manifest and data audit."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Directory containing train_sent_emo.csv, dev_sent_emo.csv, and test_sent_emo.csv.",
    )
    parser.add_argument(
        "--media-root",
        type=Path,
        required=True,
        help="Local MELD media root; missing MP4 files are recorded, not skipped.",
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Output CSV manifest path."
    )
    parser.add_argument("--audit", type=Path, required=True, help="Output Markdown audit path.")
    args = parser.parse_args(argv)

    audit = build_meld_manifest(args.annotations, args.media_root, args.manifest)
    write_data_audit(
        audit,
        args.audit,
        annotation_root=args.annotations,
        media_root=args.media_root,
        manifest_path=args.manifest,
    )
    print(f"Wrote manifest: {args.manifest}")
    print(f"Wrote audit: {args.audit}")
    return 0


def _read_source_rows(source_path: Path) -> list[dict[str, str]]:
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing MELD annotation file: {source_path}")
    with source_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
        if missing_columns:
            names = ", ".join(missing_columns)
            raise ValueError(f"CSV {source_path.name} missing required columns: {names}")
        return list(reader)


def _find_or_expect_media_path(
    media_root: Path, split: str, dialogue_id: str, utterance_id: str
) -> Path:
    filename = f"dia{dialogue_id}_utt{utterance_id}.mp4"
    candidates = (
        media_root / f"{split}_splits" / filename,
        media_root / split / filename,
        media_root / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


if __name__ == "__main__":
    raise SystemExit(main())
