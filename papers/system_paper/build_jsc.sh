#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Hiroaki Tobita
# SPDX-License-Identifier: MIT
#
# Build the submission folder for The Journal of Supercomputing (Springer Nature class).
#
# The journal compiles the uploaded LaTeX itself and asks for no subfolders, figures named
# Fig<N>, and supplementary files named ESM_<N>. This script converts the draft, stages a flat
# folder, compiles in that folder (so what is uploaded is what was compiled), and refuses to
# finish if the staged build has a LaTeX error, an undefined reference, or an overfull box.
#
#   bash papers/system_paper/build_jsc.sh [output-dir]      # default ~/Work_2026/jsc_submission
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${1:-$HOME/Work_2026/jsc_submission}"
PY="$ROOT/.venv/bin/python"

"$PY" "$HERE/md_to_acm.py" --springer
"$PY" "$HERE/md_to_acm.py" --springer --supplement

rm -rf "$OUT"
mkdir -p "$OUT/esm_build"

# Main document: flat, figures renamed in order of appearance.
cp "$HERE/sn-jnl.cls" "$OUT/"
cp "$HERE/figures/fig_record_relations.pdf" "$OUT/Fig1.pdf"
sed 's#figures/fig_record_relations\.pdf#Fig1.pdf#' "$HERE/system_paper_jsc.tex" > "$OUT/manuscript.tex"
if grep -q 'figures/' "$OUT/manuscript.tex"; then
    echo "a figure path still points into a subfolder" >&2; exit 1
fi

# Supplement: compiled here, uploaded as a PDF (Online Resource 1).
cp "$HERE/sn-jnl.cls" "$OUT/esm_build/"
cp "$HERE/figures/fig_guard_stages.pdf" "$OUT/esm_build/FigS1.pdf"
sed 's#figures/fig_guard_stages\.pdf#FigS1.pdf#' "$HERE/system_paper_supplement_jsc.tex" > "$OUT/esm_build/ESM_1.tex"

build() {  # dir, jobname
    (cd "$1" && pdflatex -interaction=nonstopmode "$2" >/dev/null; pdflatex -interaction=nonstopmode "$2" >/dev/null) || true
    local log="$1/$2.log"
    local err undef over
    err=$(grep -c '^!' "$log" || true)
    undef=$(grep -c 'Citation.*undefined\|Reference.*undefined' "$log" || true)
    over=$(grep -c 'Overfull \\hbox' "$log" || true)
    echo "$2: errors=$err undefined=$undef overfull=$over pages=$(pdfinfo "$1/$2.pdf" | awk '/Pages/{print $2}')"
    [ "$err" = 0 ] && [ "$undef" = 0 ] && [ "$over" = 0 ]
}
build "$OUT" manuscript
build "$OUT/esm_build" ESM_1

cp "$OUT/esm_build/ESM_1.pdf" "$OUT/ESM_1.pdf"
rm -rf "$OUT/esm_build"
rm -f "$OUT"/manuscript.{aux,log,out}

# Every font embedded (the journal's requirement for vector figures).
for f in "$OUT/manuscript.pdf" "$OUT/ESM_1.pdf"; do
    if pdffonts "$f" | awk 'NR>2 && $(NF-4)!="yes"{bad=1} END{exit !bad}'; then
        echo "$f has a font that is not embedded" >&2; exit 1
    fi
done

(cd "$OUT" && zip -q -X manuscript_source.zip manuscript.tex sn-jnl.cls Fig1.pdf)
echo "abstract words: $("$PY" - "$HERE/system_paper_draft.md" <<'EOF'
import sys
s = open(sys.argv[1], encoding="utf-8").read()
print(len(s.split("## Abstract")[1].split("**Keywords")[0].split()))
EOF
)"
ls -l "$OUT"
