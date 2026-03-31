# Build IEEE OJ-CS paper (no content edits).
# Run from repo root:  make -f scripts/Makefile
# Or from Ieee_ojcs-3:  make -f ../scripts/Makefile PAPER_DIR=.

PAPER_DIR ?= Ieee_ojcs-3
BUILD_DIR := $(PAPER_DIR)/build
MAIN      := main.tex
LATEX_OPTS := -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build

.PHONY: all latexmk-build manual-build build-dir copy-pdf clean

all: build-dir
	@if command -v latexmk >/dev/null 2>&1; then \
		$(MAKE) -f scripts/Makefile latexmk-build PAPER_DIR=$(PAPER_DIR); \
	else \
		$(MAKE) -f scripts/Makefile manual-build PAPER_DIR=$(PAPER_DIR); \
	fi
	$(MAKE) -f scripts/Makefile copy-pdf PAPER_DIR=$(PAPER_DIR)

build-dir:
	mkdir -p $(BUILD_DIR)

latexmk-build: build-dir
	cd $(PAPER_DIR) && latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build $(MAIN)

manual-build: build-dir
	cd $(PAPER_DIR) && pdflatex $(LATEX_OPTS) $(MAIN)
	cd $(PAPER_DIR) && bibtex build/main
	cd $(PAPER_DIR) && pdflatex $(LATEX_OPTS) $(MAIN)
	cd $(PAPER_DIR) && pdflatex $(LATEX_OPTS) $(MAIN)

copy-pdf:
	cp $(BUILD_DIR)/main.pdf $(PAPER_DIR)/paper.pdf
	@echo "-> $(PAPER_DIR)/build/main.pdf and $(PAPER_DIR)/paper.pdf"

clean:
	rm -f $(BUILD_DIR)/*.aux $(BUILD_DIR)/*.log $(BUILD_DIR)/*.bbl $(BUILD_DIR)/*.blg $(BUILD_DIR)/*.out $(BUILD_DIR)/*.fls $(BUILD_DIR)/*.fdb_latexmk $(BUILD_DIR)/*.synctex.gz
