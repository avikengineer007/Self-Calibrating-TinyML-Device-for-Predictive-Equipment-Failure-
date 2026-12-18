PYTHON ?= python

.PHONY: test sim-plots sim-dataset benchmark eval-arbiter clean

test:
	$(PYTHON) -m pytest

sim-plots:
	$(PYTHON) -m sim.plots --out-dir sim/outputs/plots

sim-dataset:
	$(PYTHON) -m sim.dataset --out-dir sim/outputs/datasets --duration 2.0 --window-sec 0.5 --hop-sec 0.25

benchmark:
	$(PYTHON) -m tinyml.benchmark

eval-arbiter:
	$(PYTHON) -m tinyml.arbiter_eval

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
