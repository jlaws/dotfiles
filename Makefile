VENV := .venv
BIN := $(VENV)/bin
PY_FILES := $(shell find . -name '*.py' -not -path './.venv/*' -not -path './.claude/references/*' -not -path './evals/fixtures/*')

.PHONY: venv lint format format-check fix typecheck check test verify eval-stage eval-lint eval-pilot \
	eval-smoke eval-baseline eval-compare eval-headroom eval-affected

venv: $(VENV)/.installed

$(VENV)/.installed: pyproject.toml
	uv sync --group dev
	@touch $@

lint: venv
	$(BIN)/ruff check .

format: venv
	$(BIN)/ruff format .

format-check: venv
	$(BIN)/ruff format --check .

fix: venv
	$(BIN)/ruff check --fix . && $(BIN)/ruff format .

typecheck: venv
	@if [ -n "$(PY_FILES)" ]; then $(BIN)/ty check $(PY_FILES); else echo "No Python files to typecheck"; fi

test: venv
	$(BIN)/python -m unittest discover -s tests -t .

check: format-check lint typecheck

verify: check test

# KB evals (evals/README.md). Stage and lint are free; pilot, smoke, and baseline bill an API key
# and refuse to start without CAP=<usd>, that run's cap; runs in flight can finish past it, and the
# closing line says by how much. Ask the owner for the amount each time.
STAGE_ROOT := $(or $(TMPDIR),/tmp)

eval-stage:
	python3 -m evals.kbeval stage --out "$(STAGE_ROOT)/kbeval-kb" --staging kb
	python3 -m evals.kbeval stage --out "$(STAGE_ROOT)/kbeval-vanilla" --staging vanilla

eval-lint:
	python3 -m evals.kbeval lint

J ?= 8
VANILLA_RUNS ?= 3
VANILLA_MODELS ?= claude-opus-5-5 claude-sonnet-5-5
EXCLUDE_TAGS ?=
# CAP must come from the make command line (not the environment) and be digits with at most one dot.
CAP_REST = $(subst 0,,$(subst 1,,$(subst 2,,$(subst 3,,$(subst 4,,$(subst 5,,$(subst 6,,$(subst 7,,$(subst 8,,$(subst 9,,$(CAP)))))))))))
CAP_OK = $(and $(filter 1,$(words $(CAP))),$(filter-out .,$(CAP)),$(filter _x_ _x_.,_x_$(CAP_REST)))
NEED_CAP = $(if $(filter command line,$(origin CAP)),,$(error CAP is required: ask the owner how much this run may spend, then pass CAP=<usd> on the make command line))$(if $(CAP_OK),,$(error CAP must be a plain number of USD such as 25 or 12.50, not "$(CAP)"))

eval-pilot:
	$(NEED_CAP)
	KBEVAL_ALLOW_PAID=1 python3 -m evals.kbeval pilot --jobs $(J) --cap-usd '$(CAP)'

eval-smoke:
	$(if $(ASSETS),,$(error ASSETS is required))
	$(NEED_CAP)
	KBEVAL_ALLOW_PAID=1 python3 -m evals.kbeval smoke --assets $(ASSETS) --jobs $(J) --cap-usd '$(CAP)'

eval-baseline:
	$(if $(MODEL),,$(error MODEL is required))
	$(NEED_CAP)
	KBEVAL_ALLOW_PAID=1 python3 -m evals.kbeval baseline --model $(MODEL) --jobs $(J) \
		--vanilla-runs $(VANILLA_RUNS) --vanilla-models $(VANILLA_MODELS) \
		--cap-usd '$(CAP)' \
		$(foreach tag,$(EXCLUDE_TAGS),--exclude-tag $(tag))

eval-compare:
	$(if $(OLD),,$(error OLD is required))
	$(if $(NEW),,$(error NEW is required))
	python3 -m evals.kbeval compare $(OLD) $(NEW)

eval-headroom:
	@python3 -m evals.kbeval headroom

eval-affected:
	@python3 -m evals.kbeval affected
