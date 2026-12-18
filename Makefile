# Makefile for ai-common

.PHONY: test audit scan verify upgrade upgrade-safe

TEST_DIRECTORY ?= src/tests/

# Every group is installed, not only `test`: test_environment_sync.py checks
# the environment against the whole lock, so with `test` alone it fails in a
# fresh clone.
test:
	@echo "🧪 Running test suite..."
	uv run --all-groups --group test pytest $(TEST_DIRECTORY)

# The supply-chain gate is supply-chain-guards
# (https://github.com/bgunyel/supply-chain-guards), installed once per machine
# as a uv tool, not as a dependency of this project, so the scanner is not in
# the lock it vets:
#
#   uv tool install git+https://github.com/bgunyel/supply-chain-guards@supply-chain-guards--v0.1.2
#   uv tool install guarddog
#   brew install osv-scanner   # or a release binary from github.com/google/osv-scanner
#
# Each target below is one of its commands, run in this repository's root.
# GuardDog's results and the reviewed waivers are machine-wide, in
# ~/.cache/guarddog-cached/: cache.json, accepted.json and reports/. The
# tool's README has the verdicts and the waiver review.
#
# GUARDDOG_BUDGET is an optional wall-clock budget in seconds for the GuardDog
# sweep, e.g. `make upgrade-safe GUARDDOG_BUDGET=600`. Once it is spent no new
# package is started and the command exits 75: UNFINISHED, which is never a
# pass. Completed scans are cached, so running it again continues; only a run
# that finishes inside its budget can adopt an upgrade. make reports its own
# exit 2 for every failure, so a caller that must tell unfinished from blocked
# runs `supply-chain-guards` directly.
GUARDDOG_BUDGET ?=
GUARDDOG_BUDGET_FLAG := $(if $(GUARDDOG_BUDGET),--time-budget $(GUARDDOG_BUDGET),)

SUPPLY_CHAIN_GUARDS := supply-chain-guards
NEED_TOOL = @command -v $(SUPPLY_CHAIN_GUARDS) >/dev/null 2>&1 || { \
	echo "supply-chain-guards is not installed: see the comment above these targets in the Makefile"; \
	exit 1; \
}

# Tier 1: OSV/GHSA advisories against the committed uv.lock. Cheap, read-only.
audit:
	$(NEED_TOOL)
	$(SUPPLY_CHAIN_GUARDS) audit

# Tier 2: GuardDog static analysis of every locked package. Cached.
scan:
	$(NEED_TOOL)
	$(SUPPLY_CHAIN_GUARDS) scan $(GUARDDOG_BUDGET_FLAG)

# Both tiers on the committed lock.
verify:
	$(NEED_TOOL)
	$(SUPPLY_CHAIN_GUARDS) verify $(GUARDDOG_BUDGET_FLAG)

# Resolve a candidate upgrade, run both tiers on it, and adopt it only if both
# pass; otherwise uv.lock is restored. Must pass before a pull request into
# main.
upgrade-safe:
	$(NEED_TOOL)
	$(SUPPLY_CHAIN_GUARDS) upgrade-safe $(GUARDDOG_BUDGET_FLAG)

# Upgrade with only a 7-day quarantine (--exclude-newer), bypassing both
# scans. Not a substitute for upgrade-safe.
upgrade:
	$(NEED_TOOL)
	$(SUPPLY_CHAIN_GUARDS) upgrade
