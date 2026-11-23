#!/bin/sh
# Build a marked-up PDF of the revision against the submitted paper.
#   old: Paper_Writing/Systems Paper/cwaight_systems_paper/cwaight_systems_paper.tex (frozen, as submitted)
#   new: cwaight_systems_paper_revised/cwaight_systems_paper_with_revisions.tex
#   out: cwaight_systems_paper_revised/cwaight_systems_paper_diff.pdf
# The build runs in diff_build/, which links the figures of both papers so the dropped ones
# resolve. Only the PDF is copied into the submission folder. Markup is defined in
# diff_preamble.tex. Needs latexdiff (tlmgr).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
olddir="$here/../Systems Paper/cwaight_systems_paper"
newdir="$here/cwaight_systems_paper_revised"
build="$here/diff_build"
export PATH="/Library/TeX/texbin:$PATH"

rm -rf "$build" && mkdir "$build"
for d in "$olddir" "$newdir"; do
    for f in "$d"/*.pdf "$d"/*.png "$d"/*.jpg "$d"/*.cls "$d"/*.sty; do
        [ -e "$f" ] && ln -sf "$f" "$build/"
    done
done
rm -f "$build"/cwaight_systems_paper*.pdf

latexdiff --preamble="$here/diff_preamble.tex" -f FLOATSAFE \
    --graphics-markup=both --append-safecmd="syn,rev,open" \
    --config="PICTUREENV=(?:picture|DIFnomarkup|tabular)[\w\d*@]*" \
    "$olddir/cwaight_systems_paper.tex" "$newdir/cwaight_systems_paper_with_revisions.tex" \
    > "$build/cwaight_systems_paper_diff.tex"

cd "$build"
for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode cwaight_systems_paper_diff.tex > /dev/null || true
done
grep -E '^!|Warning' cwaight_systems_paper_diff.log | sort | uniq -c || true
grep -o 'Output written on .*' cwaight_systems_paper_diff.log || true
cp cwaight_systems_paper_diff.pdf "$newdir/"
