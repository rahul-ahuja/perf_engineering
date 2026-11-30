#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

#include "CycleTimer.h"

#define CUDA_CHECK(call)                                                     \
do {                                                                         \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err)               \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl;     \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

//return GB/sec
float GBPerSec(int bytes, float sec) {
    return static_cast<float>(bytes) / (1024. * 1024. * 1024.) / sec;
}

//CUDA Kernel to run on GPU marked as __global__ function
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

// regular C function
void matrixMultiplyCuda(const int rowsA, const int colsA, const int colsB, 
                    float* host_A, float* host_B, float* host_C) {

    const size_t bytesA = rowsA * colsA * sizeof(float);
    const size_t bytesB = colsA * colsB * sizeof(float);
    const size_t bytesC = rowsA * colsB * sizeof(float);
    const size_t totalBytes = bytesA + bytesB + bytesC;

    dim3 threadsPerBlock(32,32);
    dim3 numBlocks((colsB + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                   (rowsA + threadsPerBlock.y - 1) / threadsPerBlock.y);

    float* device_A = nullptr;
    float* device_B = nullptr;
    float* device_C = nullptr;

    CUDA_CHECK(cudaMalloc(&device_A, bytesA));
    CUDA_CHECK(cudaMalloc(&device_B, bytesB));
    CUDA_CHECK(cudaMalloc(&device_C, bytesC));

    CUDA_CHECK(cudaMemcpy(device_A, host_A, bytesA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, bytesB, cudaMemcpyHostToDevice));

    double kernelStartTime = CycleTimer::currentSeconds();

    matrixMultiply_kernel<<<numBlocks, threadsPerBlock>>>(device_A, device_B, device_C, rowsA, colsA, colsB);

    CUDA_CHECK(cudaDeviceSynchronize());
    double kernelEndTime = CycleTimer::currentSeconds();
    double KernelDuration = kernelEndTime - kernelStartTime;
    printf("Kernel Duration: %.3f ms\t\n", 1000.f * KernelDuration);

    cudaError_t err = CUDA_CHECK(cudaGetLastError());
    printf("Launch status: %s\n", cudaGetErrorString(err));

    if (err != cudaSuccess) {
        printf("Kernel launch failed: %s\n", cudaGetErrorString(err));
        return;
    }

    CUDA_CHECK(cudaMemcpy(host_C, device_C, bytesC, cudaMemcpyDeviceToHost));
    
    cudaError_t errCode = CUDA_CHECK(cudaPeekAtLastError());
    if (errCode != cudaSuccess) {
        fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n",
		errCode, cudaGetErrorString(errCode));
    }

    const int flops = 2 * rowsA * colsA * colsB;
    double gflops = flops / (KernelDuration * std::pow(10, 9));
    printf("Performance: %.3f GFLOPS\n", gflops);

    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device_C));
}

void printCudaInfo() {
    // print out stats about the GPU in the machine.
        int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("Compute Capability to decide if device has sufficient resources\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps; //C struct with cuda field props
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device name %d: %s\n", i, deviceProps.name);
        printf("Maximal number of threads in a block: %d\n", deviceProps.maxThreadsPerBlock);
        printf("Maximal number of threads along x dimension of block: %d\n", deviceProps.maxThreadsDim[0]);

        printf("Maximum number of blocks at x dimension of grid: %d\n", deviceProps.maxGridSize[0]);

        printf("Maximum number of registers in each SM: %d\n", deviceProps.regsPerBlock);

        printf("Total number of SMs in device: %d\n", deviceProps.multiProcessorCount);
        //printf("Clock frequency of the device: %d\n", deviceProps.clockRate);

        printf("Warp size: %i\n", deviceProps.warpSize);
        //printf("Maximum GPU cluster size: %i\n", deviceProps.cudaOccupancyMaxPotentialClus￾terSize());
    
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
}
