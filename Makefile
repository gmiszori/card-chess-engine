CXXFLAGS = -std=c++20 -O3 -march=native -ffast-math -Wall
BIN = build
HDR = $(wildcard engine/*.h)
all: $(BIN)/train $(BIN)/arena $(BIN)/match $(BIN)/distill $(BIN)/trace
$(BIN)/trace: tests/trace.cpp $(HDR)
	@mkdir -p $(BIN)
	$(CXX) -std=c++20 -O2 -Wall -o $@ $<
$(BIN)/%: engine/%.cpp $(HDR)
	@mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ $< -pthread
# Browser build; needs em++ on the PATH. MODEL is a training run directory.
MODEL = model
web: engine/wasm.cpp $(HDR)
	@mkdir -p web/Engine
	em++ -std=c++20 -O3 -ffast-math -msimd128 -o web/Engine/engine.js engine/wasm.cpp \
		-sMODULARIZE -sEXPORT_NAME=createEngine -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=64MB -sSTACK_SIZE=1MB \
		-sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF64
	python3 engine/pack.py $(MODEL) web/Engine/model.bin
.PHONY: web all
