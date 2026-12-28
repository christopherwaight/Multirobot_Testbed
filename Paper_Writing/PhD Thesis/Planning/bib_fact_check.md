# Thesis bibliography fact check (2026-12-18)

Each entry in `references.bib` was matched to its Crossref record by title (73 of 74; the HF radar dataset was skipped). Each row below is a proposed change. Nothing in `references.bib` changes until you approve. "In sys" means the same error sits in the frozen critical point paper (resubmitted 2026-11-23), where it stays.

## A. Wrong in the current entry

| Key | Field | Now | Publisher record | In sys |
|---|---|---|---|---|
| `adamek2014gradient` | year | 2014 | 2015 (vol. 20, no. 2, Apr. 2015; DOI 10.1109/TMECH.2013.2297152) | yes |
| `deng2023fully` | year | 2023 | 2024 (vol. 69, no. 2, Feb. 2024; DOI 10.1109/TAC.2023.3301957) | yes |
| `zhou2021survey` | year | 2021 | 2022 (vol. 9, no. 1, Jan. 2022; DOI 10.1109/JAS.2021.1004269) | yes |
| `hart2022unifying` | year | 2022 | 2023 (vol. 28, no. 2, Apr. 2023; DOI 10.1109/TMECH.2022.3211155) | yes |
| `mcdonald2020navigation` | authors | R. T. McDonald, C. A. Kitts, M. A. Neumann | R. T. McDonald, M. Condino, M. A. Neumann, C. A. Kitts (DOI 10.1109/JSYST.2020.2976756) | yes |
| `harms2024lagrangian` | number | 9 | 10 (DOI 10.1098/rsos.240586) | no |

The four year fixes would also rename the keys (`adamek2015gradient`, `deng2024fully`, `zhou2022survey`, `hart2023unifying`) so the key matches what prints. Each key has 1 to 3 `\cite` uses.

## B. Cited as early access, now in print

| Key | Now | Publisher record |
|---|---|---|
| `matveev2023non` | 2023, no volume or pages, "A. Matveev et al." | 2024, vol. 69, no. 2, pp. 952--967; authors A. S. Matveev, I. Berman, A. Bugrova, M. Bystramovich, A. Kapitonov, V. Manaenko (DOI 10.1109/TAC.2023.3284595). Key becomes `matveev2024non`. |
| `mokhtarian2024survey` | 2024, no volume or pages | 2025, vol. 32, no. 3, pp. 146--163; 14 authors, stays "et al." (DOI 10.1109/MRA.2024.3505772). Key becomes `mokhtarian2025survey`. |

## C. Missing pages

| Key | Add |
|---|---|
| `cooper2019initial` | pp. 1--10 |
| `waight2025functional` | p. V005T08A030 (your IDETC paper; the entry keeps vol. 89251) |
| `tian2024icat` | pp. 242--250 |
| `schafer2024small` | pp. 1--6 |
| `woolsey2022gradient` | pp. 1--8 |
| `terrill2006data` | pp. 1--6 |

## D. "et al." entries

IEEE style lists every author up to six and uses "et al." from seven. Seven entries have six or fewer authors and should list them all:

| Key | Full author list |
|---|---|
| `wang2019dynamic` | J.-W. Wang, Y. Guo, M. Fahad, B. Bingham |
| `cooper2019initial` | R. Cooper, D. Rajabhandharaks, R. T. McDonald, M. A. Neumann, C. A. Kitts |
| `tian2024icat` | Z. Tian, Y. He, B. Tian, R. Zhong, E. Foorginejad, W. Shi |
| `manasalvarez2023robotic` | F.-J. Ma\~nas-\'Alvarez, M. Guinaldo, R. Dormido, S. Dormido |
| `eberly1994ridges` | D. Eberly, R. Gardner, B. Morse, S. Pizer, C. Scharlach |
| `lee2021multiple` | R. K. Lee, C. A. Kitts, M. A. Neumann, R. T. McDonald |
| `matveev2023non` | in B above |

Nine entries have seven or more authors and keep "et al.": `pichel2007marine` (9), `das2012coordinated` (8), `serra2020search` (9), `ramp2009preparing` (15), `dong2025oceanic` (18), `tomer2018low` (16), `mokhtarian2024survey` (14), `mccammon2021ocean` (10), `terrill2006data` (10).

## E. Could not be checked against Crossref

- `hunt1988eddies`: a Center for Turbulence Research report, not indexed. It needs a manual check against the CTR proceedings.
- `cordc2012hfradar`: a dataset, skipped.
- `tricoche2001continuous`, `inanc2005optimal`, `koren1991potential`: matched, and pages agree, but Crossref has no year for the proceedings. Left as is.

## Checked and left alone

- `debarros2012flow`, p. L08404: AGU's citation number. Crossref lists the newer ID 2012GL051302, and both are valid.
- `haller2015lagrangian`: Crossref gives no. 1, but Annual Reviews volumes have one issue, so the number adds nothing.
- Every other entry agrees with its record on year, volume, number, pages and author order.
