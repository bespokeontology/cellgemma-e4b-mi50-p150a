# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / gfx906 HIP / Blackhole P150A C++20 TT-Metalium Build System
# Model: google/cellgemma-e4b (Gemma 4 E4B, 42L, D=256/512, 18-layer KV sharing, PLE, Stage-2 ExpressionDecoder).
# Zero Python anywhere in bare-metal repository.

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -march=native -fopenmp -pthread -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument $(PREFIX_MAP)

ROCM_INC := -I/opt/rocm/include -Isrc -Imi50 -Ip150
ROCM_LIB := -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lz -ldl -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/cg_tokenizer.o \
             $(BUILD)/cg_kernels.o \
             $(BUILD)/cg_mi50_runtime.o

HEADERS := src/cg_config.hpp src/cg_decoder.hpp src/cg_hlut4.hpp src/cg_json.hpp \
           src/cg_safetensors.hpp src/cg_stats.hpp src/cg_p150_client.hpp \
           mi50/cg_kernels.hpp mi50/cg_mi50_runtime.hpp p150/cg_p150_shm.hpp

.PHONY: all p150 audit-gfx906 audit-numerics clean

all: $(BIN)/cellgemma_inspect \
     $(BIN)/cellgemma_quant_hlut4 \
     $(BIN)/cellgemma_engine \
     $(BIN)/cellgemma_fe \
     $(BIN)/cellgemma_batch_eval \
     $(BIN)/cellgemma_gate0 \
     $(BIN)/cellgemma_sanitize_verifier \
     $(BIN)/cellgemma_chart_gen \
     $(BIN)/cellgemma_pack_spine \
     $(BIN)/cellgemma_hlut4_prune \
     $(BIN)/cellgemma_ernie_peer \
     $(BIN)/cellgemma_smoke_bf16 \
     $(BIN)/cellgemma_kl_diag \
     $(BIN)/cellgemma_ernie_audit \
     $(BIN)/cellgemma_bf16_triad_audit \
     $(BIN)/cellgemma_svg_plates \
     $(BIN)/cellgemma_pdf_monograph \
     $(BIN)/cellgemma_trace_export \
     $(BIN)/cellgemma_v11_readmes

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/cg_tokenizer.o: src/cg_tokenizer.cpp src/cg_tokenizer.hpp src/cg_json.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/cg_kernels.o: mi50/cg_kernels.hip mi50/cg_kernels.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/cg_mi50_runtime.o: mi50/cg_mi50_runtime.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BIN)/cellgemma_inspect: tools/cellgemma_inspect.cpp src/cg_json.hpp src/cg_safetensors.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_sanitize_verifier: tools/cellgemma_sanitize_verifier.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_chart_gen: tools/cellgemma_chart_gen.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -lz -o $@

$(BIN)/cellgemma_pack_spine: tools/cellgemma_pack_spine.cpp src/cg_hlut4.hpp src/cg_json.hpp src/cg_safetensors.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_ernie_peer: tools/cellgemma_ernie_peer.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_hlut4_prune: tools/cellgemma_hlut4_prune.cpp src/cg_hlut4.hpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_quant_hlut4: tools/cellgemma_quant_hlut4.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_engine: tools/cellgemma_engine.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_fe: tools/cellgemma_fe.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_batch_eval: tools/cellgemma_batch_eval.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_gate0: tools/cellgemma_gate0.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_smoke_bf16: tools/cellgemma_smoke_bf16.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/cellgemma_kl_diag: tools/cellgemma_kl_diag.cpp $(CORE_OBJS) $(HEADERS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

# Standalone pure-C++17 numerical audit (zero Python, zero ROCm, zero third-party deps).
# -fopenmp is required only because the production headers under audit use #pragma omp.
$(BIN)/cellgemma_ernie_audit: tools/cellgemma_ernie_audit.cpp src/cg_hlut4.hpp src/cg_stats.hpp src/cg_decoder.hpp | $(BIN)
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -fopenmp -Isrc $< -o $@

$(BIN)/cellgemma_bf16_triad_audit: tools/cellgemma_bf16_triad_audit.cpp src/cg_json.hpp src/cg_stats.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_svg_plates: tools/cellgemma_svg_plates.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -ldl -o $@

$(BIN)/cellgemma_pdf_monograph: tools/cellgemma_pdf_monograph.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_trace_export: tools/cellgemma_trace_export.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/cellgemma_v11_readmes: tools/cellgemma_v11_readmes.cpp src/cg_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

audit-numerics: $(BIN)/cellgemma_ernie_audit
	./$(BIN)/cellgemma_ernie_audit

audit-bf16-triad: $(BIN)/cellgemma_bf16_triad_audit
	./$(BIN)/cellgemma_bf16_triad_audit

# Stage-9: full RELRO + non-exec stack for the llvm-20 clang++ p150 workers.
P150_HARDEN_LDFLAGS := -Wl,-z,relro,-z,now -Wl,-z,noexecstack

p150:
	P150_HARDEN_LDFLAGS="$(P150_HARDEN_LDFLAGS)" bash p150/build.sh p150_cellgemma_worker

audit-gfx906: | $(BUILD)
	@echo "[audit-gfx906] Dumping gfx906 ISA for mi50/cg_kernels.hip..."
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -S --cuda-device-only mi50/cg_kernels.hip -o $(BUILD)/cg_kernels_gfx906.s
	@KCNT=$$(grep -c 'amdhsa_private_segment_fixed_size' $(BUILD)/cg_kernels_gfx906.s); \
	 NZ=$$(grep 'amdhsa_private_segment_fixed_size' $(BUILD)/cg_kernels_gfx906.s | grep -vc ' 0$$' || true); \
	 TRIG=$$(grep -Ec 'v_sin_f32|v_cos_f32' $(BUILD)/cg_kernels_gfx906.s || true); \
	 SLC=$$(grep -Ec '\bslc\b' $(BUILD)/cg_kernels_gfx906.s || true); \
	 SPILL=$$(grep -Ec 'scratch_load|scratch_store|s_mov_b32 flat_scratch' $(BUILD)/cg_kernels_gfx906.s || true); \
	 FDOT2=$$(grep -c 'v_dot2_f32_f16' $(BUILD)/cg_kernels_gfx906.s || true); \
	 PYCNT=$$(find src mi50 p150 tools scripts -maxdepth 4 -name '*.py' 2>/dev/null | wc -l); \
	 echo "[audit-gfx906] kernels=$$KCNT nonzero_scratch=$$NZ spills=$$SPILL hw_trig=$$TRIG slc=$$SLC fdot2=$$FDOT2 py_files=$$PYCNT"; \
	 test "$$NZ" -eq 0 && test "$$TRIG" -eq 0 && test "$$SLC" -eq 0 && test "$$SPILL" -eq 0 && test "$$FDOT2" -gt 0 && test "$$PYCNT" -eq 0
	@echo "[audit-gfx906] PASS (100% zero-scratch, 0 spills, 0 trig, 0 slc, v_dot2_f32_f16 active, 0 .py files)"

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.s $(BIN)/*

# ============================================================================
# Unified ISO/IEC 27001:2022, ISO/IEC 42001:2023, IEC 62304 4-SOUP,
# Hash-Only NIST FIPS 205 (SLH-DSA), Kolmogorov-Cramer-Dumitrescu &
# Stage-14 California Statutory + 22-Standard ISO/FDA/NIST Conformity Gate
# ============================================================================
ISO_CXX      ?= g++
ISO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$(CURDIR)"=.
ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf --elf bin/california_statutory_verifier

.PHONY: iso-tools california-audit iso-evidence iso-clean

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools
	@BIND_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/locked_silicon_binding.json" ]; then \
		BIND_ARG="--binding-file $(ISO_REC_DIR)/locked_silicon_binding.json"; \
	fi; \
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test $$BIND_ARG \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-iso-plate" \
			--version "v1.0.3-iso-california" \
			--timestamp "2026-12-09T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@EXTRA_HASH=""; \
	for f in \
		$(ISO_REC_DIR)/locked_silicon_binding.json \
		$(ISO_REC_DIR)/production_daemon_elf_audit_receipt.json \
		$(ISO_REC_DIR)/production_daemon_cyclonedx_1_5_sbom.json \
		$(ISO_ART_DIR)/plate_iso_01_zero_egress_boundary.svg \
		$(ISO_ART_DIR)/plate_iso_02_dumitrescu_kolmogorov.svg; do \
		if [ -f "$$f" ]; then EXTRA_HASH="$$EXTRA_HASH --hash-file $$f"; fi; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_REC_DIR)/california_statutory_conformity_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--hash-file $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file GEMINI.md \
		--hash-file NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md \
		$$EXTRA_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	@TMPCHK=$$(mktemp -d); \
	cp -f $(ISO_REC_DIR)/* "$$TMPCHK/"; \
	cp -f $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf "$$TMPCHK/"; \
	for svg in $(ISO_ART_DIR)/*.svg; do [ -f "$$svg" ] && cp -f "$$svg" "$$TMPCHK/"; done; \
	cp -f $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
	      $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
	      $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	      tools/california_statutory_verifier.cpp \
	      GEMINI.md \
	      NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md "$$TMPCHK/"; \
	for tok in $(DAEMON_ELFS); do [ "$$tok" = "--elf" ] && continue; [ -f "$$tok" ] && cp -f "$$tok" "$$TMPCHK/"; done; \
	(cd "$$TMPCHK" && sha512sum -c SHA512SUMS.txt); \
	rm -rf "$$TMPCHK"
	./bin/iso_evidence_verifier --verify-slhdsa $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa

iso-clean:
	rm -f bin/iso_evidence_verifier bin/kolmogorov_dumitrescu_metrology_verifier bin/iso_conformance_pdf bin/iso_svg_plates bin/california_statutory_verifier
