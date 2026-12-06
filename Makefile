# Result files. PY defaults to the dense environment (see README).
PY ?= .venv-dense/bin/python
export PYTHONPATH := $(CURDIR)/src

.PHONY: report-data facts readme test

report-data:          ## results/report/*.csv from the committed runs
	$(PY) scripts/report_data.py

facts:                ## results/report/facts.json and intervals.csv (after report-data)
	$(PY) scripts/make_facts.py

readme:               ## results table in README.md from results/report/main_results.csv
	$(PY) scripts/readme_results.py

test:
	$(PY) -m pytest -q
