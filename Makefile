.DEFAULT_GOAL := help
PYTHON ?= python3.13
PY := build/venv/bin/python
export PYTHONNOUSERSITE := 1
export PYTHONDONTWRITEBYTECODE := 1
export MPLBACKEND := Agg
export MPLCONFIGDIR := $(CURDIR)/build/matplotlib
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: help setup ready check test demo verify reproduce quickstart clean

help:
	@printf '%s\n' 'First run: make help && make setup && make quickstart && make reproduce' \
	  'setup       Create the local CPU environment and install wheel dependencies' \
	  'check       Check versions, required files and historical source excerpts' \
	  'test        Run the nine aggregate and rendering tests' \
	  'demo        Exercise research implementations on invented examples' \
	  'quickstart  Run check, test and demo' \
	  'verify      Validate saved aggregate evidence' \
	  'reproduce   Verify evidence and render eight B.3 assets into build/results/' \
	  'clean       Remove generated assets, plotting cache (keeps venv)'

setup:
	@command -v "$(PYTHON)" >/dev/null || { echo 'Install CPython 3.13 with venv, or set PYTHON to its executable.' >&2; exit 1; }
	@"$(PYTHON)" -c 'import platform,sys; sys.exit(0 if (sys.implementation.name,sys.version_info[:2],sys.platform,platform.machine())==("cpython",(3,13),"linux","x86_64") else "Requires Linux x86-64 and CPython 3.13.")'
	"$(PYTHON)" -m venv build/venv
	$(PY) -m pip --require-virtualenv --disable-pip-version-check --no-cache-dir install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
	$(PY) -m pip --require-virtualenv --disable-pip-version-check --no-cache-dir install --only-binary=:all: -r requirements-submission.txt -r requirements-demo.txt

ready:
	@test -x "$(PY)" || { echo 'Missing local environment. Run make setup first.' >&2; exit 1; }

check: ready
	$(PY) -B scripts/check_package.py
	$(PY) -m pip --disable-pip-version-check check

test: ready
	$(PY) -B -m unittest -v tests.test_submission

demo: ready
	$(PY) -B scripts/quickstart_cpu.py

quickstart: check test demo

verify: ready
	$(PY) -B verify.py

reproduce: verify
	$(PY) -B render.py
	sha256sum -c figures/B3.sha256

clean:
	@test ! -L build && test ! -L build/results || { echo 'Refusing to clean through a symlink.' >&2; exit 1; }
	@for name in main-models.tex paired-forest.pdf focus-probing.pdf class-f1.tex paired-seeds.tex macros.tex architecture.pdf e1-l-depth.pdf; do rm -f -- "build/results/$$name" || exit 1; done
	@rm -rf -- build/matplotlib
