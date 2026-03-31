#!/usr/bin/env bash
# Build IEEE OJ-CS paper into build/main.pdf and paper.pdf (no content changes).
# Run from repo root:  ./scripts/build_paper.sh
# Or:  bash scripts/build_paper.sh

set -e
# Use MacTeX/BasicTeX binaries if installed
export PATH="/Library/TeX/texbin:$PATH"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PAPER_DIR="$REPO_ROOT/Ieee_ojcs-3"
BUILD_DIR="$PAPER_DIR/build"
MAIN="main.tex"
LATEX_OPTS="-interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build"

mkdir -p "$BUILD_DIR"
cd "$PAPER_DIR"

if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build "$MAIN"
else
  pdflatex $LATEX_OPTS "$MAIN"
  bibtex build/main
  pdflatex $LATEX_OPTS "$MAIN"
  pdflatex $LATEX_OPTS "$MAIN"
fi

cp "$BUILD_DIR/main.pdf" "$PAPER_DIR/paper.pdf"
echo "PDF: $BUILD_DIR/main.pdf and $PAPER_DIR/paper.pdf"
