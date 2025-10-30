# Common CUDA Patterns and Idioms

A collection of frequently used patterns in CUDA programming.

## Table of Contents
1. [Thread Indexing](#thread-indexing)
2. [Memory Patterns](#memory-patterns)
3. [Synchronization](#synchronization)
4. [Reduction Patterns](#reduction-patterns)
5. [Atomic Operations](#atomic-operations)
6. [Error Handling](#error-handling)

## Thread Indexing

### 1D Thread Index
```cuda
__global__ void kernel1D(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Process data[idx]
    }
}

// Launch
int blockSize = 256;
int gridSize = (n + blockSize - 1) / blockSize;
kernel1D<<<gridSize, blockSize>>>(d_data, n);
```

### 2D Thread Index
```cuda
__global__ void kernel2D(float *data, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col < width && row < height) {
        int idx = row * width + col;
        // Process data[idx]
    }
}

// Launch
dim3 blockSize(16, 16);
dim3 gridSize((width + 15) / 16, (height + 15) / 16);
kernel2D<<<gridSize, blockSize>>>(d_data, width, height);
```

### 3D Thread Index
```cuda
__global__ void kernel3D(float *data, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x < width && y < height && z < depth) {
        int idx = z * (width * height) + y * width + x;
        // Process data[idx]
    }
}

// Launch
dim3 blockSize(8, 8, 8);
dim3 gridSize((width + 7) / 8, (height + 7) / 8, (depth + 7) / 8);
kernel3D<<<gridSize, blockSize>>>(d_data, width, height, depth);
```

### Grid-Stride Loop (Process Multiple Elements per Thread)
```cuda
__global__ void kernelGridStride(float *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n; i += stride) {
        // Process data[i]
    }
}
```

## Memory Patterns

### Shared Memory Declaration
```cuda
__global__ void kernelShared(float *input, float *output) {
    // Static shared memory
    __shared__ float sharedData[256];
    
    // Or dynamic shared memory (size specified at launch)
    extern __shared__ float dynamicShared[];
    
    int tid = threadIdx.x;
    sharedData[tid] = input[tid];
    __syncthreads();
    
    // Use shared memory
    output[tid] = sharedData[tid] * 2.0f;
}

// Launch with dynamic shared memory
kernel<<<grid, block, sharedMemSize>>>(d_in, d_out);
```

### Coalesced Memory Access (Row-Major)
```cuda
// Good: Coalesced access
__global__ void coalescedRead(float *matrix, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col < width && row < height) {
        // Adjacent threads access adjacent memory
        float value = matrix[row * width + col];
    }
}
```

### Memory Tiling
```cuda
#define TILE_SIZE 16

__global__ void tiledMatMul(float *A, float *B, float *C, int N) {
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];
    
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;
    
    for (int t = 0; t < (N + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load tiles into shared memory
        if (row < N && t * TILE_SIZE + threadIdx.x < N)
            tileA[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        else
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
            
        if (col < N && t * TILE_SIZE + threadIdx.y < N)
            tileB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        else
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
            
        __syncthreads();
        
        // Compute partial result
        for (int k = 0; k < TILE_SIZE; k++)
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
            
        __syncthreads();
    }
    
    if (row < N && col < N)
        C[row * N + col] = sum;
}
```

## Synchronization

### Block-Level Synchronization
```cuda
__global__ void syncExample() {
    __shared__ int sharedData[256];
    
    // Write to shared memory
    sharedData[threadIdx.x] = threadIdx.x;
    
    // Wait for all threads in block to finish writing
    __syncthreads();
    
    // Now safe to read any element
    int value = sharedData[255 - threadIdx.x];
}
```

### Warp-Level Synchronization (Modern CUDA)
```cuda
__global__ void warpSyncExample() {
    int lane = threadIdx.x % 32;
    float value = (float)lane;
    
    // Exchange values within warp
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    
    // First thread in warp has sum
    if (lane == 0) {
        // Use value
    }
}
```

## Reduction Patterns

### Basic Parallel Reduction
```cuda
__global__ void reduce(float *input, float *output, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load and accumulate
    sdata[tid] = (i < n) ? input[i] : 0.0f;
    __syncthreads();
    
    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
```

### Warp-Optimized Reduction
```cuda
__device__ float warpReduce(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduceWarp(float *input, float *output, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = (i < n) ? input[i] : 0.0f;
    
    // Reduce within warp
    sum = warpReduce(sum);
    
    // First thread in each warp writes to shared memory
    __shared__ float warpSums[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;
    
    if (lane == 0) warpSums[wid] = sum;
    __syncthreads();
    
    // Final reduction by first warp
    if (wid == 0) {
        sum = (tid < blockDim.x / 32) ? warpSums[tid] : 0.0f;
        sum = warpReduce(sum);
        if (tid == 0) output[blockIdx.x] = sum;
    }
}
```

## Atomic Operations

### Basic Atomic Operations
```cuda
__global__ void atomicExample(int *counter, float *sum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Atomic increment
    atomicAdd(counter, 1);
    
    // Atomic float addition
    atomicAdd(sum, (float)idx);
    
    // Other atomics: atomicMin, atomicMax, atomicCAS, etc.
}
```

### Atomic for Histogram
```cuda
__global__ void histogram(int *data, int *hist, int n, int numBins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        int bin = data[idx];
        if (bin >= 0 && bin < numBins) {
            atomicAdd(&hist[bin], 1);
        }
    }
}
```

## Error Handling

### Comprehensive Error Checking
```cuda
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA Error: %s:%d, ", __FILE__, __LINE__); \
            fprintf(stderr, "code: %d, reason: %s\n", error, \
                    cudaGetErrorString(error)); \
            exit(1); \
        } \
    } while(0)

// Usage
CUDA_CHECK(cudaMalloc(&d_data, bytes));
kernel<<<grid, block>>>(d_data);
CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaDeviceSynchronize());
```

### Kernel Launch Error Checking
```cuda
kernel<<<grid, block>>>(args);

// Check for launch errors
cudaError_t launchError = cudaGetLastError();
if (launchError != cudaSuccess) {
    printf("Kernel launch failed: %s\n", cudaGetErrorString(launchError));
}

// Check for execution errors
cudaError_t syncError = cudaDeviceSynchronize();
if (syncError != cudaSuccess) {
    printf("Kernel execution failed: %s\n", cudaGetErrorString(syncError));
}
```

## Performance Patterns

### Stream-Based Overlap
```cuda
cudaStream_t stream[N];
for (int i = 0; i < N; i++) {
    cudaStreamCreate(&stream[i]);
}

for (int i = 0; i < N; i++) {
    cudaMemcpyAsync(d_data[i], h_data[i], bytes, 
                    cudaMemcpyHostToDevice, stream[i]);
    kernel<<<grid, block, 0, stream[i]>>>(d_data[i]);
    cudaMemcpyAsync(h_result[i], d_result[i], bytes,
                    cudaMemcpyDeviceToHost, stream[i]);
}

for (int i = 0; i < N; i++) {
    cudaStreamDestroy(stream[i]);
}
```

### Pinned Memory for Faster Transfers
```cuda
float *h_data;
cudaMallocHost(&h_data, bytes);  // Pinned memory

// Faster transfers
cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);

cudaFreeHost(h_data);
```

## Best Practices Summary

1. **Always check errors** after CUDA API calls
2. **Use shared memory** for frequently accessed data
3. **Coalesce memory accesses** for bandwidth efficiency
4. **Minimize divergence** within warps
5. **Synchronize appropriately** but not excessively
6. **Use atomic operations** sparingly (they serialize)
7. **Profile your code** to find bottlenecks
8. **Keep data on device** to minimize transfers

## References

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Parallel Reduction](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
