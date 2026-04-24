# Smart Grid Anomaly Detection — developer shortcuts.
#
# Usage:
#   make install       # pip install -r requirements.txt
#   make test          # run the pytest suite
#   make run           # run the full training + eval pipeline
#   make baselines     # run IsolationForest + LogisticRegression baselines
#   make seeds         # run multi-seed benchmark (default 3 seeds)
#   make serve         # start the FastAPI inference server (port 8000)
#   make dashboard     # launch the Streamlit dashboard
#   make clean         # delete outputs/ artefacts (keeps data/)
#
# On Windows, KMP_DUPLICATE_LIB_OK is a workaround for the well-known
# PyTorch/MKL OpenMP collision; harmless on Linux/macOS.

PY ?= python
export KMP_DUPLICATE_LIB_OK := TRUE

.PHONY: install test run baselines seeds serve dashboard clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

run:
	$(PY) main.py

baselines:
	$(PY) -m src.baselines

seeds:
	$(PY) scripts/run_seeds.py

serve:
	$(PY) -m uvicorn serve.app:app --host 0.0.0.0 --port 8000

dashboard:
	$(PY) -m streamlit run serve/dashboard.py

clean:
	rm -f outputs/*.png outputs/*.pth outputs/*.txt outputs/*.csv outputs/*.json
