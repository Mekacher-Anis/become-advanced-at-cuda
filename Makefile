# Makefile for CUDA Learning Project
# Requires: CUDA Toolkit installed with nvcc in PATH

# Compiler
NVCC := nvcc

# Directories
EXAMPLE_DIR := examples
BUILD_DIR := build

# Compiler flags
NVCC_FLAGS := -O3 -arch=sm_60 -std=c++11
NVCC_FLAGS += -Xcompiler -Wall

# Find all .cu files in examples directory
EXAMPLES := $(wildcard $(EXAMPLE_DIR)/*.cu)
TARGETS := $(patsubst $(EXAMPLE_DIR)/%.cu,$(BUILD_DIR)/%,$(EXAMPLES))

# Default target
.PHONY: all
all: $(BUILD_DIR) $(TARGETS)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Pattern rule for building examples
$(BUILD_DIR)/%: $(EXAMPLE_DIR)/%.cu
	@echo "Building $@..."
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Run all examples
.PHONY: run
run: all
	@echo "Running all examples..."
	@for exe in $(TARGETS); do \
		echo "\n=== Running $$exe ==="; \
		./$$exe || true; \
	done

# Clean build artifacts
.PHONY: clean
clean:
	rm -rf $(BUILD_DIR)

# Help target
.PHONY: help
help:
	@echo "CUDA Learning Project - Makefile Usage"
	@echo ""
	@echo "Targets:"
	@echo "  make          - Build all examples"
	@echo "  make run      - Build and run all examples"
	@echo "  make clean    - Remove build artifacts"
	@echo "  make help     - Show this help message"
	@echo ""
	@echo "Individual examples:"
	@for example in $(EXAMPLES); do \
		name=$$(basename $$example .cu); \
		echo "  make $(BUILD_DIR)/$$name - Build $$name"; \
	done
	@echo ""
	@echo "Requirements:"
	@echo "  - CUDA Toolkit installed"
	@echo "  - nvcc compiler in PATH"
	@echo "  - Compatible NVIDIA GPU (optional for some examples)"

# Show available examples
.PHONY: list
list:
	@echo "Available examples:"
	@for example in $(EXAMPLES); do \
		name=$$(basename $$example .cu); \
		echo "  - $$name"; \
	done
