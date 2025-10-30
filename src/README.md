# Source Directory

This directory is for your custom CUDA projects and implementations.

## Structure

Organize your projects like this:

```
src/
├── your_project/
│   ├── kernel.cu          # CUDA kernel implementations
│   ├── main.cu            # Main application
│   └── Makefile           # Project-specific build file
└── another_project/
    └── ...
```

## Building Your Projects

### Option 1: Using Make

Create a `Makefile` in your project directory:

```makefile
NVCC := nvcc
NVCC_FLAGS := -O3 -arch=sm_60 -std=c++11
INCLUDES := -I../../include

TARGET := my_program
SOURCES := kernel.cu main.cu

$(TARGET): $(SOURCES)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)
```

Then build:
```bash
cd src/your_project
make
```

### Option 2: Using CMake

Add your project to the root `CMakeLists.txt`:

```cmake
# Add your source files
add_executable(my_program
    src/your_project/kernel.cu
    src/your_project/main.cu
)
```

### Option 3: Direct Compilation

```bash
nvcc -O3 -arch=sm_60 -I../include kernel.cu main.cu -o my_program
```

## Using the Utility Header

Include the common utilities in your code:

```cuda
#include "cuda_utils.h"

int main() {
    // Error checking
    float *d_data;
    CUDA_CHECK(cudaMalloc(&d_data, sizeof(float) * 1024));
    
    // Timing
    CudaTimer timer;
    cudaTimerCreate(&timer);
    cudaTimerStart(&timer);
    
    // Your kernel launch
    myKernel<<<gridSize, blockSize>>>(d_data);
    CUDA_CHECK_LAST_ERROR();
    
    float elapsed = cudaTimerStop(&timer);
    printf("Kernel execution time: %.3f ms\n", elapsed);
    
    // Cleanup
    cudaTimerDestroy(&timer);
    CUDA_CHECK(cudaFree(d_data));
    
    return 0;
}
```

## Example Projects to Implement

1. **Image Processing**
   - Gaussian blur
   - Edge detection
   - Image rotation/scaling

2. **Linear Algebra**
   - Sparse matrix operations
   - LU decomposition
   - Eigenvalue computation

3. **Scientific Computing**
   - Monte Carlo simulations
   - N-body simulations
   - Differential equation solvers

4. **Machine Learning**
   - Neural network layers
   - Activation functions
   - Backpropagation

5. **Signal Processing**
   - FFT implementation
   - Convolution
   - Filtering

## Tips

- Start simple and add complexity gradually
- Profile your code frequently
- Compare GPU vs CPU performance
- Refer to the examples in `examples/` directory
- Check the optimization guide in `docs/OPTIMIZATION_GUIDE.md`

Happy coding! 🚀
