PYTHON ?= python3
export PYTHONPATH := src:.
# Use one GPU even when the machine has two (Kaggle T4 x2).
export CUDA_VISIBLE_DEVICES ?= 0

.PHONY: setup test bench plots

setup:  ## install dependencies (on Kaggle/Colab, not on the laptop)
	$(PYTHON) -m pip install -q -r requirements.txt

test:  ## unfinished CORE items show up as skipped
	$(PYTHON) -m pytest -rs $(ARGS)

bench:  ## e.g. make bench ARGS="--quick"
	$(PYTHON) -m bench.run_all $(ARGS)

plots:
	$(PYTHON) -m bench.make_plots
