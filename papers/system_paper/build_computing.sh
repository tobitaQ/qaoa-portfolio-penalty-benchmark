#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT
#
# Build the submission folder for Computing (Springer): the 25-page version.
#
# The journal returns a submission that exceeds 25 pages in its one-column template. The template
# the journal's page hands out is the Springer Nature one (sn-article-template, 2026-11-21): its
# sn-jnl.cls is, line endings aside, the class beside this script, with the same default option.
# The page count of the staged build is therefore the count that the limit is about. The
# guidelines also mention the "smallextended" option of the older svjour3 class, so a copy with
# the text block narrowed to that measure (119 mm x 195 mm) is compiled and its page count
# printed, as information only.
#
#   bash papers/system_paper/build_computing.sh [output-dir]   # default ~/Work_2026/computing_submission
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$HOME/Work_2026/computing_submission}"
PY="$ROOT/.venv/bin/python"
LIMIT=25

"$PY" "$HERE/build_computing_supplement.py"
"$PY" "$HERE/md_to_acm.py" --computing
"$PY" "$HERE/md_to_acm.py" --computing --supplement
"$PY" "$HERE/check_condensed.py"

rm -rf "$OUT"
mkdir -p "$OUT/esm_build" "$OUT/narrow_build"

cp "$HERE/sn-jnl.cls" "$OUT/"
cp "$HERE/figures/fig_record_relations.pdf" "$OUT/Fig1.pdf"
sed 's#figures/fig_record_relations\.pdf#Fig1.pdf#' "$HERE/system_paper_computing.tex" > "$OUT/manuscript.tex"
if grep -q 'figures/' "$OUT/manuscript.tex"; then
    echo "a figure path still points into a subfolder" >&2; exit 1
fi

cp "$HERE/sn-jnl.cls" "$OUT/esm_build/"
cp "$HERE/figures/fig_guard_stages.pdf" "$OUT/esm_build/FigS1.pdf"
sed 's#figures/fig_guard_stages\.pdf#FigS1.pdf#' "$HERE/system_paper_computing_supplement.tex" > "$OUT/esm_build/ESM_1.tex"

cp "$OUT/sn-jnl.cls" "$OUT/Fig1.pdf" "$OUT/narrow_build/"
sed 's#^\\begin{document}#\\setlength{\\textwidth}{119mm}\\setlength{\\textheight}{195mm}\n\\begin{document}#' \
    "$OUT/manuscript.tex" > "$OUT/narrow_build/narrow.tex"

PAGES=0
build() {  # dir, jobname, strict(1/0)
    (cd "$1" && pdflatex -interaction=nonstopmode "$2" >/dev/null; pdflatex -interaction=nonstopmode "$2" >/dev/null) || true
    local log="$1/$2.log"
    local err undef over
    err=$(grep -c '^!' "$log" || true)
    undef=$(grep -c 'Citation.*undefined\|Reference.*undefined' "$log" || true)
    over=$(grep -c 'Overfull \\hbox' "$log" || true)
    PAGES=$(pdfinfo "$1/$2.pdf" | awk '/Pages/{print $2}')
    echo "$2: errors=$err undefined=$undef overfull=$over pages=$PAGES"
    [ "$err" = 0 ] && [ "$undef" = 0 ] && { [ "$3" = 0 ] || [ "$over" = 0 ]; }
}
build "$OUT" manuscript 1
[ "$PAGES" -le "$LIMIT" ] || { echo "the manuscript is $PAGES pages; the journal's limit is $LIMIT" >&2; exit 1; }
build "$OUT/narrow_build" narrow 0
echo "(at svjour3's smallextended measure: $PAGES pages; information only)"
build "$OUT/esm_build" ESM_1 1

cp "$OUT/esm_build/ESM_1.pdf" "$OUT/ESM_1.pdf"
rm -rf "$OUT/esm_build" "$OUT/narrow_build"
rm -f "$OUT"/manuscript.{aux,log,out}

for f in "$OUT/manuscript.pdf" "$OUT/ESM_1.pdf"; do
    if pdffonts "$f" | awk 'NR>2 && $(NF-4)!="yes"{bad=1} END{exit !bad}'; then
        echo "$f has a font that is not embedded" >&2; exit 1
    fi
done

(cd "$OUT" && zip -q -X manuscript_source.zip manuscript.tex sn-jnl.cls Fig1.pdf)
WORDS=$("$PY" - "$HERE/system_paper_computing.md" <<'PYEOF'
import sys
s = open(sys.argv[1], encoding="utf-8").read()
print(len(s.split("## Abstract")[1].split("**Keywords")[0].split()))
PYEOF
)
echo "abstract words: $WORDS (the journal asks for 150 to 250)"
[ "$WORDS" -ge 150 ] && [ "$WORDS" -le 250 ] || { echo "the abstract is outside 150-250 words" >&2; exit 1; }
ls -l "$OUT"
