/**
 * Device Query Example
 * Demonstrates: how to query and display GPU device properties
 * Useful for understanding your hardware capabilities
 */

#include <cuda_runtime.h>
#include <stdio.h>

void printDeviceProperties(int deviceId) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    
    printf("\n=== Device %d: %s ===\n", deviceId, prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Total Global Memory: %.2f GB\n", 
           (float)prop.totalGlobalMem / (1024*1024*1024));
    printf("  Shared Memory per Block: %zu bytes (%.2f KB)\n", 
           prop.sharedMemPerBlock, (float)prop.sharedMemPerBlock / 1024);
    printf("  Registers per Block: %d\n", prop.regsPerBlock);
    printf("  Warp Size: %d\n", prop.warpSize);
    printf("  Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
    printf("  Max Thread Dimensions: (%d, %d, %d)\n", 
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("  Max Grid Dimensions: (%d, %d, %d)\n", 
           prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("  Clock Rate: %.2f GHz\n", (float)prop.clockRate / 1e6);
    printf("  Memory Clock Rate: %.2f GHz\n", (float)prop.memoryClockRate / 1e6);
    printf("  Memory Bus Width: %d bits\n", prop.memoryBusWidth);
    printf("  L2 Cache Size: %d bytes (%.2f MB)\n", 
           prop.l2CacheSize, (float)prop.l2CacheSize / (1024*1024));
    printf("  Max Memory Pitch: %zu bytes\n", prop.memPitch);
    printf("  Texture Alignment: %zu bytes\n", prop.textureAlignment);
    printf("  Multiprocessor Count: %d\n", prop.multiProcessorCount);
    printf("  Concurrent Kernels: %s\n", 
           prop.concurrentKernels ? "Yes" : "No");
    printf("  ECC Enabled: %s\n", prop.ECCEnabled ? "Yes" : "No");
    printf("  Integrated: %s\n", prop.integrated ? "Yes" : "No");
    printf("  Can Map Host Memory: %s\n", 
           prop.canMapHostMemory ? "Yes" : "No");
    printf("  Compute Mode: ");
    switch (prop.computeMode) {
        case cudaComputeModeDefault:
            printf("Default (multiple threads can use)\n");
            break;
        case cudaComputeModeExclusive:
            printf("Exclusive (only one thread can use)\n");
            break;
        case cudaComputeModeProhibited:
            printf("Prohibited (no threads can use)\n");
            break;
        case cudaComputeModeExclusiveProcess:
            printf("Exclusive Process\n");
            break;
        default:
            printf("Unknown\n");
    }
    
    // Calculate theoretical bandwidth
    float memBandwidth = 2.0f * prop.memoryClockRate * 
                        (prop.memoryBusWidth / 8) / 1.0e6;
    printf("  Memory Bandwidth: %.2f GB/s\n", memBandwidth);
    printf("  Theoretical Peak Performance: %.2f GFLOPS\n",
           2.0f * prop.multiProcessorCount * prop.clockRate * 1e-6 * 
           prop.warpSize);
}

int main(void) {
    int deviceCount;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    
    if (error != cudaSuccess) {
        printf("cudaGetDeviceCount failed! Error: %s\n", 
               cudaGetErrorString(error));
        printf("\nNote: If no CUDA-capable GPU is detected, this is expected.\n");
        printf("This example demonstrates how to query device properties.\n");
        return 0;
    }
    
    printf("Found %d CUDA-capable device(s)\n", deviceCount);
    
    for (int i = 0; i < deviceCount; i++) {
        printDeviceProperties(i);
    }
    
    // Print current device
    int currentDevice;
    cudaGetDevice(&currentDevice);
    printf("\nCurrent CUDA device: %d\n", currentDevice);
    
    return 0;
}
