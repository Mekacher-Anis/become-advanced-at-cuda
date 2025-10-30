/**
 * Parallel Reduction Example
 * Demonstrates: efficient parallel algorithms, warp-level operations
 * Computes the sum of an array using various optimization techniques
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define TOLERANCE 1e-2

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

// Naive reduction - many divergent branches
__global__ void reduceNaive(float *g_idata, float *g_odata, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    sdata[tid] = (i < n) ? g_idata[i] : 0.0f;
    __syncthreads();
    
    // Perform reduction in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Write result for this block to global memory
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Optimized reduction - reduced divergence
__global__ void reduceOptimized(float *g_idata, float *g_odata, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    sdata[tid] = (i < n) ? g_idata[i] : 0.0f;
    __syncthreads();
    
    // Perform reduction in shared memory with sequential addressing
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Write result for this block to global memory
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Warp-optimized reduction
__global__ void reduceWarpOptimized(float *g_idata, float *g_odata, int n) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data and perform first level of reduction
    float sum = (i < n) ? g_idata[i] : 0.0f;
    
    // Add adjacent elements
    if (i + blockDim.x < n) {
        sum += g_idata[i + blockDim.x];
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = sum = sum + sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Unroll last warp (no __syncthreads needed)
    if (tid < 32) {
        volatile float *vsum = sdata;
        vsum[tid] = sum = sum + vsum[tid + 32];
        vsum[tid] = sum = sum + vsum[tid + 16];
        vsum[tid] = sum = sum + vsum[tid + 8];
        vsum[tid] = sum = sum + vsum[tid + 4];
        vsum[tid] = sum = sum + vsum[tid + 2];
        vsum[tid] = sum = sum + vsum[tid + 1];
    }
    
    // Write result for this block to global memory
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

// Host-side CPU reduction for verification
float reduceCPU(float *data, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += data[i];
    }
    return sum;
}

int main(void) {
    int n = 1 << 20;  // 1 million elements
    size_t bytes = n * sizeof(float);
    
    // Allocate host memory
    float *h_idata = (float*)malloc(bytes);
    
    // Initialize data
    for (int i = 0; i < n; i++) {
        h_idata[i] = 1.0f;  // Sum should equal n
    }
    
    // Allocate device memory
    float *d_idata, *d_odata;
    CUDA_CHECK(cudaMalloc(&d_idata, bytes));
    
    // Calculate grid size
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    CUDA_CHECK(cudaMalloc(&d_odata, gridSize * sizeof(float)));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_idata, h_idata, bytes, cudaMemcpyHostToDevice));
    
    // Launch optimized kernel
    printf("Running reduction on %d elements\n", n);
    printf("Grid size: %d, Block size: %d\n", gridSize, blockSize);
    
    reduceWarpOptimized<<<gridSize, blockSize, blockSize * sizeof(float)>>>
        (d_idata, d_odata, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy intermediate results back
    float *h_odata = (float*)malloc(gridSize * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_odata, d_odata, gridSize * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    
    // Final reduction on CPU
    float gpu_result = reduceCPU(h_odata, gridSize);
    float cpu_result = reduceCPU(h_idata, n);
    
    printf("CPU result: %.2f\n", cpu_result);
    printf("GPU result: %.2f\n", gpu_result);
    printf("Error: %.2e\n", fabs(gpu_result - cpu_result));
    
    if (fabs(gpu_result - cpu_result) < TOLERANCE) {
        printf("Test PASSED!\n");
    } else {
        printf("Test FAILED!\n");
    }
    
    // Cleanup
    cudaFree(d_idata);
    cudaFree(d_odata);
    free(h_idata);
    free(h_odata);
    
    return 0;
}
