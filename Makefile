.PHONY: help setup test data train sample bench plots demo clean

PY ?= python3

help:
	@echo "make setup    install dependencies"
	@echo "make test     run the correctness tests (fast, no data needed)"
	@echo "make demo     end-to-end on tinyshakespeare -- a few minutes on a CPU"
	@echo "make data     download the 40MB corpus, train the 8K BPE, write token bins"
	@echo "make train    train the 12M-parameter model"
	@echo "make sample   generate text from the trained checkpoint"
	@echo "make bench    benchmark the KV cache and render every figure"
	@echo "make plots    redraw all figures from saved results (no re-timing)"

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) tests/test_tokenizer.py
	$(PY) tests/test_model.py

data:
	$(PY) -m gpt.data --dataset gutenberg40 --vocab-size 8192

train:
	$(PY) -m gpt.train --preset gpt-12m

sample:
	$(PY) -m gpt.sample --ckpt runs/gpt-12m/ckpt.pt --prompt "It was a" -n 200

bench:
	$(PY) -m bench.kv_cache_bench --preset gpt-12m --out plots
	$(PY) -m bench.plot_training --run runs/gpt-12m --out plots
	$(PY) -m bench.plot_attention --ckpt runs/gpt-12m/ckpt.pt --out plots

plots:
	$(PY) -m bench.kv_cache_bench --replot --out plots
	$(PY) -m bench.plot_training --run runs/gpt-12m --out plots
	$(PY) -m bench.plot_attention --ckpt runs/gpt-12m/ckpt.pt --out plots

demo:
	$(PY) -m gpt.train --preset demo
	$(PY) -m gpt.sample --ckpt runs/demo/ckpt.pt --compare -n 100

clean:
	rm -rf __pycache__ */__pycache__ runs
