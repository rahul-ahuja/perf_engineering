#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

#include "CycleTimer.h"


// Check CUDA function calls for errors
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)


// Matrix multiplication kernel
__global__ void matrixMultiply_kernel(const float* A, const float* B, float* C,
                                    int rowsA, int colsA, int colsB) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rowsA && col < colsB) {

        float sum = 0.0f;

        for (int k = 0; k < colsA; k++) {
            sum += A[row * colsA + k] * B[k * colsB + col];
        }

        C[row * colsB + col] = sum;
    }
}


// Host function that performs matrix multiplication on the GPU
void matrixMultiplyCuda(const int rowsA, const int colsA, const int colsB,
                        const float* host_A, const float* host_B, float* host_C,
                        int NumThreads_x, int NumThreads_y) {

    // Calculate memory requirements
    const size_t bytesA = rowsA * colsA * sizeof(float);
    const size_t bytesB = colsA * colsB * sizeof(float);
    const size_t bytesC = rowsA * colsB * sizeof(float);

    // Allocate memory on the GPU
    float* device_A = nullptr;
    float* device_B = nullptr;
    float* device_C = nullptr;

    CUDA_CHECK(cudaMalloc(&device_A, bytesA));
    CUDA_CHECK(cudaMalloc(&device_B, bytesB));
    CUDA_CHECK(cudaMalloc(&device_C, bytesC));

    // Copy input matrices from host to device
    CUDA_CHECK(cudaMemcpy(device_A, host_A, bytesA, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(device_B, host_B, bytesB, cudaMemcpyHostToDevice));

    // Configure threads and blocks
    dim3 threadsPerBlock(NumThreads_x, NumThreads_y);

    dim3 numBlocks((colsB + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rowsA + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Warm-up
    matrixMultiply_kernel<<<numBlocks, threadsPerBlock>>>(
        device_A, device_B, device_C, rowsA, colsA, colsB);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    double totalKernelDuration = 0.0;

    for (int i = 0; i < 10; i++) {

        double kernelStartTime = CycleTimer::currentSeconds();

        matrixMultiply_kernel<<<numBlocks, threadsPerBlock>>>(device_A, device_B, device_C,
                                                            rowsA, colsA, colsB);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        double kernelEndTime = CycleTimer::currentSeconds();

        double kernelDuration = kernelEndTime - kernelStartTime;

        if (kernelDuration <= 0.0) {
            fprintf(stderr, "Invalid kernel duration\n");
            exit(EXIT_FAILURE);
        }

        totalKernelDuration += kernelDuration;
    }

    double averageKernelDuration = totalKernelDuration / 10.0;

    double flops = 2.0 * rowsA * colsA * colsB;
    double gflops = flops / (averageKernelDuration * 1e9);

    printf("Average Kernel Duration: %.6f ms\n", averageKernelDuration * 1000.0);

    printf("Average Performance: %.3f GFLOPS\n", gflops);

    // Copy result matrix from device to host
    CUDA_CHECK(cudaMemcpy(host_C, device_C, bytesC, cudaMemcpyDeviceToHost));

    // Free GPU memory
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device_C));
}


// Print CUDA device information
void printCudaInfo() {

    int deviceCount = 0;

    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    printf("Found %d CUDA devices\n", deviceCount);

    for (int i = 0; i < deviceCount; i++) {

        cudaDeviceProp deviceProps;

        CUDA_CHECK(cudaGetDeviceProperties(&deviceProps, i));

        printf("\nDevice %d: %s\n", i, deviceProps.name);

        printf("Compute capability: %d.%d\n", deviceProps.major, deviceProps.minor);

        printf("Number of SMs: %d\n", deviceProps.multiProcessorCount);

        printf("Warp size: %d\n", deviceProps.warpSize);

        printf("Maximum threads per block: %d\n", deviceProps.maxThreadsPerBlock);

        printf("Maximum threads per SM: %d\n", deviceProps.maxThreadsPerMultiProcessor);

        printf("Registers per SM: %d\n", deviceProps.regsPerMultiprocessor);

        printf("Global memory: %.2f MB\n", deviceProps.totalGlobalMem / (1024.0 * 1024.0));
    }
}