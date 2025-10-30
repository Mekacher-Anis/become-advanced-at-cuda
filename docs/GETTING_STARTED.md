# Getting Started with CUDA Development

This guide will help you set up your environment and start learning CUDA programming.

## Prerequisites

### Hardware Requirements
- NVIDIA GPU with CUDA support (Compute Capability 3.0 or higher)
- Check your GPU: https://developer.nvidia.com/cuda-gpus

### Software Requirements
- **CUDA Toolkit**: Download from [NVIDIA's website](https://developer.nvidia.com/cuda-downloads)
- **C/C++ Compiler**:
  - Linux: GCC 7.x or later
  - Windows: Visual Studio 2019 or later
  - macOS: Xcode Command Line Tools
- **CMake** (optional): Version 3.18 or later

## Installation

### Linux (Ubuntu/Debian)

```bash
# Install CUDA Toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
sudo apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub
sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /"
sudo apt-get update
sudo apt-get -y install cuda

# Add to PATH (add to ~/.bashrc for persistence)
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Verify Installation

```bash
# Check CUDA compiler
nvcc --version

# Check GPU
nvidia-smi

# Query device properties
cd examples
nvcc 03_device_query.cu -o device_query
./device_query
```

## Building the Examples

### Using Make

```bash
# Build all examples
make

# Build specific example
make build/01_vector_addition

# Run all examples
make run

# Clean build artifacts
make clean
```

### Using CMake

```bash
# Create build directory
mkdir build && cd build

# Configure
cmake ..

# Build all examples
cmake --build .

# Run specific example
./01_vector_addition
```

## Project Structure

```
.
├── examples/           # Example CUDA programs
│   ├── 01_vector_addition.cu
│   ├── 02_matrix_multiplication.cu
│   ├── 03_device_query.cu
│   └── 04_reduction.cu
├── src/               # Your source files (for future projects)
├── include/           # Header files (for future projects)
├── docs/              # Documentation
├── CMakeLists.txt     # CMake build configuration
├── Makefile           # Make build configuration
└── README.md          # Project overview
```

## Learning Path

### 1. Start with Device Query (03_device_query.cu)
Learn about your GPU's capabilities and specifications.

```bash
make build/03_device_query
./build/03_device_query
```

### 2. Vector Addition (01_vector_addition.cu)
Understand basic concepts:
- Memory allocation (host and device)
- Memory transfers
- Kernel launch
- Thread indexing

### 3. Matrix Multiplication (02_matrix_multiplication.cu)
Learn intermediate concepts:
- 2D grid and block dimensions
- Shared memory
- Tiling optimization
- Performance comparison

### 4. Parallel Reduction (04_reduction.cu)
Explore advanced concepts:
- Efficient parallel algorithms
- Warp-level operations
- Optimization techniques
- Reducing divergence

## Key CUDA Concepts

### Memory Hierarchy
- **Global Memory**: Large but slow (device RAM)
- **Shared Memory**: Fast, shared within a block
- **Registers**: Fastest, per-thread storage
- **Constant Memory**: Read-only, cached

### Execution Model
- **Grid**: Collection of blocks
- **Block**: Collection of threads
- **Warp**: Group of 32 threads executing together
- **Thread**: Individual execution unit

### Common Patterns
```cuda
// Thread indexing in 1D
int idx = blockIdx.x * blockDim.x + threadIdx.x;

// Thread indexing in 2D
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

// Grid size calculation
int gridSize = (n + blockSize - 1) / blockSize;
```

## Best Practices

1. **Always check for errors**: Use CUDA_CHECK macro
2. **Use appropriate memory**: Shared memory for frequently accessed data
3. **Coalesce memory accesses**: Access contiguous memory locations
4. **Minimize divergence**: Avoid if-statements when possible
5. **Optimize occupancy**: Balance threads, registers, and shared memory
6. **Profile your code**: Use nvprof or Nsight tools

## Debugging Tips

### Check CUDA Errors
```cuda
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    printf("Error: %s\n", cudaGetErrorString(err));
}
```

### Use cuda-memcheck
```bash
cuda-memcheck ./build/01_vector_addition
```

### Enable Debug Information
```bash
nvcc -g -G program.cu -o program
```

## Performance Tools

- **nvprof**: Command-line profiler
  ```bash
  nvprof ./build/02_matrix_multiplication
  ```

- **Nsight Systems**: System-wide profiler
- **Nsight Compute**: Kernel-level profiler

## Resources

### Official Documentation
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples)

### Learning Materials
- NVIDIA Developer Blog
- [Udacity CUDA Course](https://www.udacity.com/course/intro-to-parallel-programming--cs344)
- "Programming Massively Parallel Processors" by Kirk & Hwu

### Community
- NVIDIA Developer Forums
- Stack Overflow (cuda tag)
- Reddit: r/CUDA, r/gpgpu

## Next Steps

1. Run all examples and understand the output
2. Modify examples to experiment with different parameters
3. Implement your own CUDA kernels in the `src/` directory
4. Profile your code and apply optimizations
5. Explore CUDA libraries (cuBLAS, cuFFT, Thrust)

Happy CUDA programming! 🚀
