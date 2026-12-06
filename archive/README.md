# Archive (moved 2026-11-29, nothing deleted)

| Folder | What it is | Why it is archived |
|---|---|---|
| `v1_brd_edaic_sp500/` | Original BRD paper ("Epistemic Decoupling"), its 5 scripts + `models.py`/`utils.py`, the ICLR revision roadmap, page renders of the submitted manuscript | Circular headline metric, single-channel method that is a special case of published quality-weighted filtering, E-DAIC n=12 with contradictory patient labels. See `../IJCAI27_PLAN.md` Appendix A.1. BRD survives as a baseline, and its quality-scaled measurement noise survives inside the robust Kalman decoder (E6). |
| `v2_meld_directionA/` | MELD pivot: experimental guide v2, implementation plan, manifest builder + tests, data audit, MELD metadata clone, 2.1 GB `MELD.Raw.tar.gz` (never extracted) | MELD utterance sentiment is not a persistent latent state, video carries little signal on MELD, and the method was still a single-channel gate. See `../IJCAI27_PLAN.md` Appendix A.2. Its evaluation discipline (2x2 cells, matched coverage, shuffled-quality ablation) is carried forward. |

The 2.1 GB tarball can be deleted to free disk space; it is not used by the new plan.
