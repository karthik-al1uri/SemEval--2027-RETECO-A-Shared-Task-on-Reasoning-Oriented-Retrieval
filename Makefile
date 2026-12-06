# Report build. PY defaults to the dense environment (see README).
PY ?= .venv-dense/bin/python
export PYTHONPATH := $(CURDIR)/src

.PHONY: report-data tables report final-edit test

report-data:          ## results/report/*.csv from the committed runs
	$(PY) scripts/report_data.py

tables:               ## report/tables/*.tex from results/report/*.csv and the configs
	$(PY) scripts/make_tables.py

report: tables        ## report/main.pdf (tectonic; latexmk -pdf also works)
	cd report && tectonic main.tex

final-edit:           ## report/final-edit/: fact sheet, figures, tables, then main.pdf
	$(PY) scripts/make_facts.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_tables.py final-edit
	cd report/final-edit && tectonic main.tex

test:
	$(PY) -m pytest -q
