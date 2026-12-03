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

p150:
	bash p150/build.sh p150_cellgemma_worker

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
