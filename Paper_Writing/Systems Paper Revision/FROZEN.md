# Systems Journal resubmission: FROZEN 2026-11-23

**SUBMITTED** as ISJ-RE-26-22639.R1; the editorial office confirmed it. Uploaded to the portal early on 2026-11-24 (deadline 24-Nov-2026); the documents are dated November 23, 2026.
The uploaded version is commit `a257177`, tag `systems-resubmission-2026-11-23-final`, zip `cwaight_systems_paper_revised_submitted_2026-11-23_final.zip`.
The older tag and zip further down record the morning version, which was never uploaded.

Upload layout (Chris, after the commit): the package now lives in `cwaight_systems_paper_revised_submitted_2026-11-23_final/`.
- In that folder: the clean PDF, the diff PDF, the letter `.tex`/`.pdf`, and `cwaight_systems_paper_revised.zip` (the source upload).
- `cwaight_systems_paper_revised/` holds the source, and `cwaight_systems_paper_revised copy/` is a duplicate.
- Both `.tex` files there match commit `a257177`.
- The old path `cwaight_systems_paper_revised/` no longer exists, so `make_diff.sh` and `check_letter_quotes.py` would fail. Repoint them only for post-decision work in a new copy.

Manuscript ISJ-RE-26-22639 (portal record ISJ-SH-26-22639), IEEE Systems Journal, Revision 1.
Resubmitted 2026-11-23 without Dr. Kitts's final read. Original submission 2026-09-04.

Frozen until the decision arrives:
- `cwaight_systems_paper_revised/` (clean paper, marked diff, source, figures, class files; 14 files)
- `Response_to_Reviewers.tex` and `.pdf`
- Tooling paths: `make_diff.sh`, `check_letter_quotes.py`

Record of what was uploaded: `cwaight_systems_paper_revised_submitted_2026-11-23.zip` (local only; PDFs are not committed).
Git tag: `systems-resubmission-2026-11-23`.

## Update in place, 2026-11-23 afternoon: exact robot step

Before final submission Chris approved the exact-model batch ("apply"). Eq. 13 now steps Eq. 12 exactly, every
simulation behind the paper was rerun, and 34 edits (31 paper, 3 letter) were applied by
`analysis/paper/apply_exact_model.py`. The regenerated figures replaced `fig_limit_cycle_2026.pdf` and
`fig_nonlinear_triangles_2026.pdf`. Old and new values: `analysis/RERUN_EXACT_REPORT.md`; the edits:
`analysis/paper/queued_exact_model_batch.md`; `numbers_map.csv` rows round5-1 to round5-34. After the apply the
paper is 12 pages and three passes clean, the letter quotes match (37 of 37), and the marked diff is rebuilt.
The zip and the tag `systems-resubmission-2026-11-23` above record the version before this update.

## Update in place, 2026-11-23 evening: last-minute batch

Chris approved a second batch (plan `replicated-plotting-hanrahan`):
- OptiTrack error "below 0.1~mm" stated in the setup paragraph. The figure is at-rest jitter from the 11-11 logs: 420 robot-runs, 98% under 0.1 mm.
- New references [44] Mas, Kitts and Lee 2011 (model-based control, cited as a way to remove the small-radius bias) and [45] Mas et al. 2009 (singularity error characterization). The two conditioning paragraphs of Sec. VI-A became one, pointing to [45].
- Cut X. Wang 2022 (old key 28) and Li 2020 (old key 44), so the paper still has 45 references.
- The V2S speed gradient was renamed from bold g to $\nabla S$ in the paper and the letter, so it no longer collides with the command gain $g$.
- Kitts's new bio.

Results: the roadmap paragraph was not needed and stays. The paper is 12 pages, three passes clean, and every figure and table is on its old page. The letter's quotes match (37 of 37), and the diff is rebuilt at 17 pages. The pre-batch .tex and PDF are in the session scratchpad only. The zip and tag still predate both updates.

Changes after the decision go in a new copy of the folder, not here. The thesis scripts still read the frozen submitted paper in `../Systems Paper/`.
`_removed_from_revised/` holds files taken out of the package and can be deleted once the portal confirms.
