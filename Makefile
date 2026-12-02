FPC      ?= fpc
FPCFLAGS ?= -O2 -Sh -ve -vm6058
BUILD    := build

.PHONY: all clean test test-pascal test-unicode test-https test-e2e test-e2e-llama test-tiers provision llama package bench-retrieval bench-memory

all: $(BUILD)/memagent

$(BUILD)/memagent: memagent/*.pas memagent/memagent.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -FU$(BUILD)/units -o$(BUILD)/memagent memagent/memagent.lpr

$(BUILD)/retrieval_test: memagent/*.pas memagent/tests/retrieval_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/retrieval_test memagent/tests/retrieval_test.lpr

$(BUILD)/https_get: memagent/*.pas memagent/tests/https_get.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/https_get memagent/tests/https_get.lpr

$(BUILD)/extract_test: memagent/*.pas memagent/tests/extract_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/extract_test memagent/tests/extract_test.lpr

$(BUILD)/layout_test: memagent/*.pas memagent/tests/layout_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/layout_test memagent/tests/layout_test.lpr

$(BUILD)/dates_test: memagent/*.pas memagent/tests/dates_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/dates_test memagent/tests/dates_test.lpr

$(BUILD)/json_test: memagent/*.pas memagent/tests/json_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/json_test memagent/tests/json_test.lpr

$(BUILD)/db_test: memagent/*.pas memagent/tests/db_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/db_test memagent/tests/db_test.lpr

$(BUILD)/import_test: memagent/*.pas memagent/tests/import_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/import_test memagent/tests/import_test.lpr

$(BUILD)/priors_test: memagent/*.pas memagent/tests/priors_test.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/priors_test memagent/tests/priors_test.lpr

$(BUILD)/bench_extract: memagent/*.pas memagent/tests/bench_extract.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/bench_extract memagent/tests/bench_extract.lpr

$(BUILD)/bench_retrieval: memagent/*.pas memagent/tests/bench_retrieval.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/bench_retrieval memagent/tests/bench_retrieval.lpr

$(BUILD)/bench_guard: memagent/*.pas memagent/tests/bench_guard.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/bench_guard memagent/tests/bench_guard.lpr

$(BUILD)/grade: memagent/*.pas memagent/tests/grade.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/grade memagent/tests/grade.lpr

$(BUILD)/bench_llama: memagent/*.pas memagent/tests/bench_llama.lpr
	@mkdir -p $(BUILD)/units
	$(FPC) $(FPCFLAGS) -Fumemagent -FU$(BUILD)/units -o$(BUILD)/bench_llama memagent/tests/bench_llama.lpr

bench-retrieval: $(BUILD)/bench_retrieval
	./$(BUILD)/bench_retrieval cache bench/facts.json

bench-memory:
	python3 bench/bench_memory.py --profile tiny --out bench/results/memory-tiny.json

# ONNX Runtime + embedding model + reranker into ./cache
provision: all
	./$(BUILD)/memagent --provision

test: test-pascal test-https
	python3 -m unittest discover -s trainer -p 'test_*.py' -v

test-pascal: $(BUILD)/json_test $(BUILD)/db_test $(BUILD)/retrieval_test $(BUILD)/extract_test $(BUILD)/priors_test $(BUILD)/dates_test $(BUILD)/layout_test $(BUILD)/import_test
	./$(BUILD)/json_test
	./$(BUILD)/db_test
	./$(BUILD)/dates_test
	./$(BUILD)/import_test
	./$(BUILD)/layout_test
	./$(BUILD)/extract_test memagent/tests/extract_cases.json
	./$(BUILD)/priors_test
	./$(BUILD)/retrieval_test cache

# Delphi's string model (string = UTF-16) checked with Free Pascal: memagent and the
# tests built with -Mdelphiunicode, run as above. FPC's TRegExpr ships compiled for
# AnsiString, so its source (the fpc-source package) is rebuilt for UnicodeString.
FPCSRC ?= /usr/share/fpcsrc/$(shell $(FPC) -iV)
UBUILD := $(BUILD)/unicode
UTESTS := json_test db_test dates_test import_test layout_test extract_test priors_test

$(UBUILD)/rx/regexpr.pas:
	@mkdir -p $(UBUILD)/rx $(UBUILD)/units
	@test -f $(FPCSRC)/packages/regexpr/src/regexpr.pas || { echo "need FPC's sources in $(FPCSRC) (apt install fpc-source)"; exit 1; }
	sed 's/^{\$$MODE DELPHI}.*$$/{$$IFNDEF UNICODE}{$$MODE DELPHI}{$$ENDIF}/' $(FPCSRC)/packages/regexpr/src/regexpr.pas > $@

test-unicode: $(UBUILD)/rx/regexpr.pas
	$(FPC) $(FPCFLAGS) -Mdelphiunicode -Fu$(UBUILD)/rx -FU$(UBUILD)/units -o$(UBUILD)/memagent memagent/memagent.lpr
	for t in $(UTESTS); do \
	  $(FPC) $(FPCFLAGS) -Mdelphiunicode -Fu$(UBUILD)/rx -Fumemagent -FU$(UBUILD)/units -o$(UBUILD)/$$t memagent/tests/$$t.lpr || exit 1; \
	done
	./$(UBUILD)/json_test
	./$(UBUILD)/db_test
	./$(UBUILD)/dates_test
	./$(UBUILD)/import_test
	./$(UBUILD)/layout_test
	./$(UBUILD)/extract_test memagent/tests/extract_cases.json
	./$(UBUILD)/priors_test

# certificate verification + NO_PROXY against a local openssl s_server
test-https: $(BUILD)/https_get
	./scripts/https_test.sh

test-e2e: all
	./scripts/e2e_demo.sh

# the same demo on the in-process llama.cpp engine
test-e2e-llama: all
	MEMAGENT_ENGINE=llama ./scripts/e2e_demo.sh

# the memory tiers: a fast LoRA trained on top of the frozen deep one (llama engine, tiny)
test-tiers: all
	./scripts/e2e_tiers.sh

# llama.cpp shared libraries + GGUF base model for the llama engine (PROFILES="tiny small")
llama:
	./scripts/llama_setup.sh $(PROFILES)

# self-contained release folder + tarball in dist/ (VERSION=0.1.0); CI builds Windows (packaging/memagent.iss)
package:
	./scripts/package.sh $(VERSION)

clean:
	rm -rf $(BUILD)
