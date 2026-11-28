PY ?= python

.PHONY: install test lint train vision demo all clean

install:            ## editable install with vision + dev extras
	$(PY) -m pip install -e ".[vision,dev]"

test:               ## unit + integration tests (~2 min)
	$(PY) -m pytest

lint:
	ruff check src tests

train:              ## forecast models: physics baselines, ridge, GBT, MLP  -> reports/
	surfcast train

vision:             ## render synthetic clips, calibrate classical estimator, train + fine-tune CNN
	surfcast vision train

demo:               ## synthetic surf-cam video -> live pipeline -> observations CSV + annotated video
	surfcast vision demo-video --out reports/demo_surfcam.mp4 --hs 1.8 --period 11 --seconds 150
	surfcast vision run --source reports/demo_surfcam.mp4 --station reports/demo_surfcam.station.yaml \
		--cnn models/vision_cnn.pt --csv reports/demo_observations.csv --annotate reports/demo_annotated.mp4 \
		--figure reports/figures/demo_pipeline.png --truth-ft 7.2

all: train vision demo

clean:
	rm -rf reports/*.mp4 reports/demo_* data/synthetic/*.npz .pytest_cache
