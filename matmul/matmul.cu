#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

#include "CycleTimer.h"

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

//regular C function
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

    cudaMalloc(&device_A, bytesA);
    cudaMalloc(&device_B, bytesB);
    cudaMalloc(&device_C, bytesC);

    //double startTime = CycleTimer::currentSeconds();

    cudaMemcpy(device_A, host_A.data(), bytesA, cudaMemcpyHostToDevice);
    cudaMemcpy(device_B, host_B.data(), bytesB, cudaMemcpyHostToDevice);

    double kernelStartTime = CycleTimer::currentSeconds();

    matrixMultiply_kernel<<<numBlocks, threadsPerBlock>>>(device_A, device_B, device_C, rowsA, colsA, colsB);

    cudaDeviceSynchronize();
    double kernelEndTime = CycleTimer::currentSeconds();
    double KernelDuration = kernelEndTime - kernelStartTime;
    printf("Kernel Duration: %.3f ms\t\n", 1000.f * KernelDuration);

    cudaError_t err = cudaGetLastError();
    printf("Launch status: %s\n", cudaGetErrorString(err));

    if (err != cudaSuccess) {
        printf("Kernel launch failed: %s\n", cudaGetErrorString(err));
        return;
    }

    cudaMemcpy(host_C.data(), device_C, bytesC, cudaMemcpyDeviceToHost);

    //double endTime = CycleTimer::currentSeconds();
    
    cudaError_t errCode = cudaPeekAtLastError();
    if (errCode != cudaSuccess) {
        fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n",
		errCode, cudaGetErrorString(errCode));
    }

    const int flops = 2 * rowsA * colsA * colsB;
    double gflops = flops / (KernelDuration * std::pow(10, 9));
    //double overallDuration = endTime - startTime;
    //printf("Effective BW by CUDA matmul: %.3f ms\t\t[%.3f GB/s]\n", 1000.f * overallDuration, GBPerSec(totalBytes, overallDuration));

    cudaFree(device_A);
    cudaFree(device_B);
    cudaFree(device_C);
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
