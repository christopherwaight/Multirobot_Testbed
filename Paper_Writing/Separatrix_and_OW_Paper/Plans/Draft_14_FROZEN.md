# Draft_14 is frozen (2026-11-20)

`Draft_14.tex` and the figures it uses are frozen. Do not edit them unless Chris asks.

## Why

The PhD thesis is built by `Paper_Writing/PhD Thesis/sources/assemble/` (`ch*.py`, run by `all.py`).
Those scripts copy passages from this file verbatim: each call finds a start line and an end line by
exact text and aborts on a mismatch. Any rewording, moved paragraph or renamed figure in Draft_14 makes
the anchors fail, and the thesis chapters stop rebuilding. The thesis mirrors Draft_14 as it stands,
the same way it mirrored Draft_13 before.

## State at freeze

- 11 pages, three passes clean, no `\prelim{}` left. The 10^4 overnight numbers were swapped in on
  2026-11-20 (`Plans/Draft_14_10k_swap_batch.md` lists every old and new value).
- Numbers trace to `Plans/Draft_14_numbers.md`. The macro `\prelim{}` is still defined but unused.
- The only edit the freeze allowed was that number swap. It is done, so nothing further is allowed.

## If it has to change

Copy to `Draft_15.tex` and edit the copy. Then repoint `SRC['sep']` in
`PhD Thesis/sources/assemble/port.py` at the new file and re-anchor whatever `all.py` reports.
Update `TEX_FILE` in `scripts/_common.py` when the draft advances.

## Open items noticed at freeze (not changed)

- IV-E says "every successful trial that loses it does so within 0.1 of the crest". At 10^4 trials it is
  24711 trials and 99.9 % within 0.1, so "every" no longer holds exactly (`beyond_summary_10k.txt`).
- Fig. 2 is still identical to the critical point paper's Fig. 2 and its caption still copies a
  sentence from it (Chris is handling this).
