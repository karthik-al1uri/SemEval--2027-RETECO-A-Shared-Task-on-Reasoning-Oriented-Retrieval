# Result files. PY defaults to the dense environment (see README).
PY ?= .venv-dense/bin/python
export PYTHONPATH := $(CURDIR)/src

.PHONY: report-data facts test

report-data:          ## results/report/*.csv from the committed runs
	$(PY) scripts/report_data.py

facts:                ## results/report/facts.json and intervals.csv (after report-data)
	$(PY) scripts/make_facts.py

test:
	$(PY) -m pytest -q
