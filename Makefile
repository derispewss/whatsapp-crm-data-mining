CONDA_ENV ?= whatsapp-crm-dm
CONDA_BASE := $(shell conda info --base 2>/dev/null || echo "$$HOME/miniconda3")
PYTHON := $(CONDA_BASE)/envs/$(CONDA_ENV)/bin/python

.PHONY: all setup pipeline test dashboard

# Satu perintah untuk semuanya: siapkan conda env -> pipeline -> test -> dashboard
all: setup pipeline test dashboard

# Membuat conda env (bila belum ada) dan memastikan dependensi terpasang
setup:
	@if [ ! -x "$(PYTHON)" ]; then \
		echo ">> Membuat conda env '$(CONDA_ENV)' (Python 3.11)..."; \
		conda create -y -n $(CONDA_ENV) -c conda-forge --override-channels python=3.11 pip; \
	fi
	@$(PYTHON) -c "import pandas, numpy, sklearn, scipy, matplotlib, seaborn, streamlit, joblib, pytest" 2>/dev/null || ( \
		echo ">> Memasang dependensi dari requirements.txt..."; \
		$(PYTHON) -m pip install -r requirements.txt; \
	)

# Generate dataset -> validasi -> Eksperimen A/B/C -> artefak & grafik
pipeline: setup
	$(PYTHON) -m src.pipeline run-all --regenerate

test: setup
	$(PYTHON) -m pytest -q

dashboard: setup
	$(PYTHON) -m streamlit run app/streamlit_app.py
