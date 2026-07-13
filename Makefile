.PHONY: install test precompute serve dataset audio-sample clean

VENV=.venv
PY=$(VENV)/bin/python
PIP=$(VENV)/bin/pip

install:
	python3 -m venv $(VENV)
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt

test:
	$(VENV)/bin/pytest -q

dataset:
	$(PY) -m scripts.generate_dataset

audio-sample:
	$(PY) -m scripts.build_audio_sample

precompute:
	$(PY) -m scripts.precompute

serve:
	$(VENV)/bin/uvicorn flowminer.api:app --host 127.0.0.1 --port 8000

clean:
	rm -rf data/cache/embeddings.json data/cache/llm_cache.db
