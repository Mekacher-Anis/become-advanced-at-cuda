# CUDA Optimization Guide

This guide covers optimization techniques to maximize GPU performance.

## Performance Analysis Workflow

1. **Profile**: Identify bottlenecks
2. **Optimize**: Apply optimization techniques
3. **Measure**: Verify improvements
4. **Iterate**: Repeat the process

## Memory Optimization

### 1. Coalesced Memory Access

**Problem**: Non-coalesced accesses are slow
```cuda
// BAD: Strided access
__global__ void uncoalesced(float *data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = data[idx * STRIDE];  // Non-coalesced
}
```

**Solution**: Access contiguous memory
```cuda
// GOOD: Coalesced access
__global__ void coalesced(float *data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = data[idx];  // Coalesced
}
```

### 2. Shared Memory Usage

**Benefits**:
- ~100x faster than global memory
- Reduces global memory bandwidth

**Example**: Matrix multiplication tiling
```cuda
__global__ void matmul_shared(float *A, float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    
    // Load tile into shared memory
    As[ty][tx] = A[...];
    Bs[ty][tx] = B[...];
    __syncthreads();
    
    // Compute using shared memory
    for (int k = 0; k < TILE; k++) {
        sum += As[ty][k] * Bs[k][tx];
    }
}
```

### 3. Memory Prefetching

Load next iteration's data while computing:
```cuda
__global__ void prefetch_kernel(float *in, float *out, int n) {
    __shared__ float tile[TILE_SIZE];
    
    // Load first tile
    tile[threadIdx.x] = in[blockIdx.x * TILE_SIZE + threadIdx.x];
    
    for (int i = 1; i < NUM_TILES; i++) {
        __syncthreads();
        
        // Prefetch next tile while processing current
        float next = in[(blockIdx.x + i) * TILE_SIZE + threadIdx.x];
        
        // Process current tile
        float result = process(tile[threadIdx.x]);
        
        // Store and swap
        out[...] = result;
        tile[threadIdx.x] = next;
    }
}
```

## Execution Optimization

### 1. Minimize Divergence

**Problem**: Divergent warps serialize execution
```cuda
// BAD: Branch divergence
if (threadIdx.x % 2 == 0) {
    // Even threads
} else {
    // Odd threads
}
```

**Solution**: Organize to minimize divergence
```cuda
// GOOD: Warp-aligned branching
if (threadIdx.x < 16) {
    // First half of warp
} else {
    // Second half of warp
}
```

### 2. Loop Unrolling

**Benefit**: Reduces instruction overhead
```cuda
// Manual unrolling
#pragma unroll
for (int i = 0; i < 8; i++) {
    sum += data[i];
}

// Compiler will expand to:
// sum += data[0];
// sum += data[1];
// ... etc
```

### 3. Occupancy Optimization

**Balance**:
- Threads per block
- Shared memory usage
- Register usage

```bash
# Check occupancy
nvcc --ptxas-options=-v program.cu
```

**Guidelines**:
- Use 128-256 threads per block (minimum)
- Multiple of warp size (32)
- Consider shared memory limits

### 4. Warp-Level Operations

Use warp shuffle for fast communication:
```cuda
__device__ float warpReduce(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
```

## Algorithm Optimization

### 1. Parallel Reduction

**Naive → Optimized**:
```cuda
// Level 1: Reduce branch divergence
for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}

// Level 2: Unroll last warp
if (tid < 32) {
    volatile float *vdata = sdata;
    vdata[tid] += vdata[tid + 32];
    vdata[tid] += vdata[tid + 16];
    vdata[tid] += vdata[tid + 8];
    vdata[tid] += vdata[tid + 4];
    vdata[tid] += vdata[tid + 2];
    vdata[tid] += vdata[tid + 1];
}

// Level 3: Multiple elements per thread
float sum = 0;
for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
    sum += data[i];
}
```

### 2. Stream Processing

Overlap computation and memory transfers:
```cuda
cudaStream_t stream[N_STREAMS];
for (int i = 0; i < N_STREAMS; i++) {
    cudaStreamCreate(&stream[i]);
}

for (int i = 0; i < N_STREAMS; i++) {
    int offset = i * chunk_size;
    
    // Async copy to device
    cudaMemcpyAsync(d_data + offset, h_data + offset, 
                    chunk_bytes, cudaMemcpyHostToDevice, stream[i]);
    
    // Launch kernel
    kernel<<<grid, block, 0, stream[i]>>>(d_data + offset, ...);
    
    // Async copy to host
    cudaMemcpyAsync(h_result + offset, d_result + offset,
                    chunk_bytes, cudaMemcpyDeviceToHost, stream[i]);
}
```

### 3. Pinned Memory

Use pinned (page-locked) memory for faster transfers:
```cuda
// Allocate pinned memory
float *h_data;
cudaMallocHost(&h_data, bytes);

// Transfer is faster than with malloc
cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);

// Free pinned memory
cudaFreeHost(h_data);
```

## Profiling and Analysis

### Using nvprof
```bash
# Basic profiling
nvprof ./program

# Detailed metrics
nvprof --metrics all ./program

# Timeline
nvprof --print-gpu-trace ./program

# Export for visualization
nvprof --export-profile profile.nvvp ./program
```

### Using Nsight Compute
```bash
# Profile kernel
ncu --set full ./program

# Specific metrics
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed ./program
```

### Key Metrics to Monitor

1. **Memory Bandwidth Utilization**
   - Target: >70% of theoretical peak
   - Check: Global memory throughput

2. **Compute Utilization**
   - Target: High SM utilization
   - Check: Active warps per SM

3. **Memory Access Efficiency**
   - Target: >80% coalesced
   - Check: Global memory load/store efficiency

4. **Occupancy**
   - Target: >50% theoretical occupancy
   - Check: Active threads per SM

## Common Performance Pitfalls

### 1. Host-Device Synchronization
```cuda
// BAD: Frequent synchronization
for (int i = 0; i < N; i++) {
    kernel<<<...>>>();
    cudaDeviceSynchronize();  // Expensive!
}

// GOOD: Batch operations
for (int i = 0; i < N; i++) {
    kernel<<<...>>>();
}
cudaDeviceSynchronize();  // Once at the end
```

### 2. Small Kernel Launches
```cuda
// BAD: Launch overhead dominates
kernel<<<1, 32>>>();

// GOOD: Launch more threads
kernel<<<1024, 256>>>();
```

### 3. Unnecessary Data Transfers
```cuda
// BAD: Transfer back and forth
cudaMemcpy(d_data, h_data, bytes, H2D);
kernel1<<<...>>>(d_data);
cudaMemcpy(h_data, d_data, bytes, D2H);
cudaMemcpy(d_data, h_data, bytes, H2D);  // Unnecessary!
kernel2<<<...>>>(d_data);

// GOOD: Keep data on device
cudaMemcpy(d_data, h_data, bytes, H2D);
kernel1<<<...>>>(d_data);
kernel2<<<...>>>(d_data);
cudaMemcpy(h_data, d_data, bytes, D2H);
```

## Optimization Checklist

- [ ] Profile code to identify bottlenecks
- [ ] Ensure coalesced memory access
- [ ] Use shared memory for frequently accessed data
- [ ] Minimize warp divergence
- [ ] Optimize occupancy (threads/registers/shared memory)
- [ ] Use appropriate grid/block dimensions
- [ ] Avoid unnecessary synchronization
- [ ] Overlap computation with memory transfers
- [ ] Use pinned memory for transfers
- [ ] Batch kernel launches
- [ ] Unroll small loops
- [ ] Use warp-level primitives
- [ ] Minimize host-device data transfers
- [ ] Profile again and measure improvements

## Advanced Topics

### Tensor Cores (Compute Capability 7.0+)
- Use WMMA (Warp Matrix Multiply-Accumulate)
- Mixed precision computation (FP16/FP32)

### Cooperative Groups
- More flexible thread synchronization
- Grid-wide synchronization

### Unified Memory
- Automatic data migration
- Simpler programming model

## Resources

- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [GPU Performance Analysis and Optimization](https://developer.nvidia.com/blog/tag/performance/)
- [CUDA Optimization Webinars](https://www.nvidia.com/en-us/on-demand/session-list/)

Remember: Profile first, optimize second! 📊
