IMAGE := gpu-kernel-dev

.PHONY: build test exercises shell clean

build:
	docker build -t $(IMAGE) .

# Reference-kernel tests in interpret mode (CPU, no GPU). Mounts source for live edits.
test:
	docker run --rm -v $(PWD):/work $(IMAGE) pytest -q tests

# Practice exercises — red until you implement the stubs under exercises/.
exercises:
	docker run --rm -v $(PWD):/work $(IMAGE) pytest -q exercises

shell:
	docker run --rm -it -v $(PWD):/work $(IMAGE) bash

clean:
	docker rmi $(IMAGE) 2>/dev/null || true
