# MELD Data Audit

## Sources and validation scope

- Annotation root: `D:\ijcai\external\MELD_metadata\data\MELD`
- Media root: `D:\ijcai\data\raw\meld`
- Manifest: `D:\ijcai\data\manifests\meld_manifest.csv`
- This audit checks path presence only; it does not claim MP4 decode readability.
  Decode validation is deferred to feature extraction (Task 2).

## Official-split row and media counts

| Split | Rows | Dialogues | Missing MP4 | Present MP4 |
|---|---:|---:|---:|---:|
| train | 9989 | 1038 | 9989 | 0 |
| dev | 1109 | 114 | 1109 | 0 |
| test | 2610 | 280 | 2610 | 0 |

## Sentiment-class counts

| Sentiment | train | dev | test |
|---|---:|---:|---:|
| negative | 2945 | 406 | 833 |
| neutral | 4710 | 470 | 1256 |
| positive | 2334 | 233 | 521 |

## Contract decision

`Dialogue_ID` is split-local in MELD. The authoritative identity is `split/dialogue_id/utterance_id`; dialogue identifiers are not treated as globally unique across train, dev, and test.
