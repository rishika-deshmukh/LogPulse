PY ?= .venv/Scripts/python
ifeq ($(OS),)
PY = .venv/bin/python
endif

.PHONY: install test download samples run demo serve clean

install:
	$(PY) -m pip install -e ".[llm,dev]"

test:
	$(PY) -m pytest -q

download:
	$(PY) scripts/download_loghub.py --datasets openstack bgl

samples:
	$(PY) scripts/make_samples.py

run:
	$(PY) -m logpulse.cli run openstack bgl

serve:
	$(PY) -m logpulse.cli serve

clean:
	rm -rf data/processed outputs/* .cache

demo:
	$(PY) -m logpulse.cli run data/samples/openssh_2k.log data/samples/bgl_sample.log --no-llm
