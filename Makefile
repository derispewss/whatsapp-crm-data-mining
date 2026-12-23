CONDA_ENV ?= whatsapp-crm-dm
CONDA_BASE := $(shell conda info --base 2>/dev/null || echo "$$HOME/miniconda3")
PYTHON := $(CONDA_BASE)/envs/$(CONDA_ENV)/bin/python
NB_EXEC := $(PYTHON) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900

.PHONY: all setup pipeline test dashboard

# Satu perintah untuk semuanya: siapkan conda env -> pipeline notebook -> test -> dashboard
all: setup pipeline test dashboard

# Membuat conda env (bila belum ada) dan memastikan dependensi terpasang
setup:
	@if [ ! -x "$(PYTHON)" ]; then \
		echo ">> Membuat conda env '$(CONDA_ENV)' (Python 3.11)..."; \
		conda create -y -n $(CONDA_ENV) -c conda-forge --override-channels python=3.11 pip; \
	fi
	@$(PYTHON) -c "import pandas, numpy, sklearn, scipy, matplotlib, seaborn, streamlit, joblib, nbformat, nbconvert, ipykernel" 2>/dev/null || ( \
		echo ">> Memasang dependensi dari requirements.txt..."; \
		$(PYTHON) -m pip install -r requirements.txt; \
	)

# Generate dataset -> validasi -> Eksperimen A/B/C -> artefak & grafik (semua lewat notebook)
pipeline: setup
	$(NB_EXEC) notebooks/00_modul_pipeline.ipynb
	$(NB_EXEC) notebooks/01_data_preparation.ipynb
	$(NB_EXEC) notebooks/02_pemrosesan_dan_pemodelan.ipynb
	$(NB_EXEC) notebooks/03_evaluasi_dan_laporan.ipynb

# Pengujian otomatis berbasis notebook
test: setup
	$(NB_EXEC) notebooks/04_validasi_dan_pengujian.ipynb

# Dashboard Streamlit: ekstrak sel kode notebook ke skrip sementara lalu jalankan
dashboard: setup
	@TMP="$$(mktemp -t whatsapp_crm_dashboard).py"; \
	trap 'rm -f "$$TMP"' EXIT; \
	$(PYTHON) -c "import nbformat, pathlib, sys; nb = nbformat.read('notebooks/dashboard_streamlit.ipynb', as_version=4); pathlib.Path(sys.argv[1]).write_text('\n\n'.join(c.source for c in nb.cells if c.cell_type == 'code'), encoding='utf-8')" "$$TMP" && \
	WHATSAPP_CRM_ROOT="$(CURDIR)" $(PYTHON) -m streamlit run "$$TMP"
