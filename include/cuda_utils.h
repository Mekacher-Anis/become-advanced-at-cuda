/**
 * CUDA Utilities Header
 * Common helper functions and macros for CUDA programming
 */

#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// CUDA error checking macro
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t error = call;                                              \
        if (error != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA Error: %s:%d, ", __FILE__, __LINE__);       \
            fprintf(stderr, "code: %d, reason: %s\n", error,                  \
                    cudaGetErrorString(error));                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Check last CUDA error (useful after kernel launches)
#define CUDA_CHECK_LAST_ERROR()                                                \
    do {                                                                       \
        cudaError_t error = cudaGetLastError();                                \
        if (error != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA Error: %s:%d, ", __FILE__, __LINE__);       \
            fprintf(stderr, "code: %d, reason: %s\n", error,                  \
                    cudaGetErrorString(error));                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Timing utilities
typedef struct {
    cudaEvent_t start;
    cudaEvent_t stop;
} CudaTimer;

// Initialize timer
inline void cudaTimerCreate(CudaTimer *timer) {
    CUDA_CHECK(cudaEventCreate(&timer->start));
    CUDA_CHECK(cudaEventCreate(&timer->stop));
}

// Start timer
inline void cudaTimerStart(CudaTimer *timer) {
    CUDA_CHECK(cudaEventRecord(timer->start, 0));
}

// Stop timer and return elapsed time in milliseconds
inline float cudaTimerStop(CudaTimer *timer) {
    float elapsed;
    CUDA_CHECK(cudaEventRecord(timer->stop, 0));
    CUDA_CHECK(cudaEventSynchronize(timer->stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, timer->start, timer->stop));
    return elapsed;
}

// Destroy timer
inline void cudaTimerDestroy(CudaTimer *timer) {
    CUDA_CHECK(cudaEventDestroy(timer->start));
    CUDA_CHECK(cudaEventDestroy(timer->stop));
}

// Print device properties
inline void printDeviceInfo(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    
    printf("Device %d: %s\n", device, prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Total Global Memory: %.2f GB\n",
           (float)prop.totalGlobalMem / (1024.0f * 1024.0f * 1024.0f));
    printf("  Multiprocessor Count: %d\n", prop.multiProcessorCount);
    printf("  Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
    printf("  Warp Size: %d\n", prop.warpSize);
}

// Calculate grid size for 1D kernel launch
inline int calculateGridSize(int n, int blockSize) {
    return (n + blockSize - 1) / blockSize;
}

// Calculate grid size for 2D kernel launch
inline void calculateGridSize2D(int rows, int cols, int blockRows, int blockCols,
                                int *gridRows, int *gridCols) {
    *gridRows = (rows + blockRows - 1) / blockRows;
    *gridCols = (cols + blockCols - 1) / blockCols;
}

#endif // CUDA_UTILS_H
