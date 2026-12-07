In this repository, matrix multiplication is being optimized on GPU hardware of Google Colab and Kaggle. Below are the GPU CUDA driver specs of T4;

```
Compute capability: 7.5
Number of SMs: 40
Warp size: 32
Maximum threads per block: 1024
Maximum threads per SM: 1024
Registers per SM: 65536
Shared memory per SM: 48.00 kB
Global memory: 14911.69 MB
```

Below is the way to compile the files on Kaggle/Colab;
```
!cat Makefile
!make -j1
!ls -la
```

## Performance Analysis

The tiled kernel is fastest overall whereas 32×32 is the best among non-tiled configuration. The main reason is memory access efficiency and how threads are arranged into warps.

1. 
`!./matMul -x 32 -y 32`
```
Average Kernel Duration: 4.215725 ms
Average Performance: 509.398 GFLOPS
Matrix multiplication verification successful
```
**Comment: 32 threads in X align each warp with one row, giving coalesced accesses.**

2.
`!./matMul -x 31 -y 31`
```
Average Kernel Duration: 6.382957 ms
Average Performance: 336.440 GFLOPS
Matrix multiplication verification successful
```
**Comment: Poorer warp alignment. A warp can cross row boundaries, making memory access less efficient.**

3.
`!./matMul -x 31 -y 32`
```
Average Kernel Duration: 6.495373 ms
Average Performance: 330.617 GFLOPS
Matrix multiplication verification successful
```
**Comment: 	X dimension of 31 still misaligns warp accesses with row boundaries.**

4.
`!./matMul -x 1 -y 1024`
```
Average Kernel Duration: 41.150425 ms
Average Performance: 52.186 GFLOPS
Matrix multiplication verification successful
```
**Comment: Very poor. Each warp accesses the same column across different rows, resulting in strided rather than contiguous accesses.**

5.
`!./matMul -x 16 -y 16`
```
Average Kernel Duration: 5.282054 ms
Average Performance: 406.562 GFLOPS
Matrix multiplication verification successful
```
**Comment: Eight warps per block. Each warp spans two rows, with only 16 contiguous columns per row.**

6.
`!./matMul -x 64 -y 16`
```
Average Kernel Duration: 4.922160 ms
Average Performance: 436.289 GFLOPS
Matrix multiplication verification successful
```
**Comment: Better than 16×16. Each warp still accesses contiguous columns, but the block has a different warp-to-row arrangement.**

7.
`!./matMul -x 64 -y 64`
```
Shared memory per SM: 48.00 kB
Global memory: 14911.69 MB
CUDA error at matmul.cu:133: invalid argument
```
**Comment: 4096 threads per block, exceeding the T4's 1024-thread block limit.**

8.
`!./matMul -x 8 -y 128`
```
Average Kernel Duration: 7.970407 ms
Average Performance: 269.432 GFLOPS
Matrix multiplication verification successful
```
**Comment: Each warp spans four rows, with only eight contiguous columns per row. Less efficient memory access.**

9.
`!./matMul -x 16 -y 64`
```
Average Kernel Duration: 5.758291 ms
Average Performance: 372.938 GFLOPS
Matrix multiplication verification successful
```
**Comment: Each warp spans two rows, with 16 contiguous columns per row.**

10.
`!./matMul -x 1024 -y 1`
```
Average Kernel Duration: 5.864854 ms
Average Performance: 366.161 GFLOPS
Matrix multiplication verification successful
```
**Comment: Each warp accesses 32 consecutive columns. However, the block contains 32 warps, and resource allocation/scheduling differs from 32×32.**

11.
`!./matMul --tiled`
```
Average Kernel Duration: 3.769344 ms
Average Performance: 569.723 GFLOPS
Matrix multiplication verification successful
```
**Comment: Shared-memory tiling reuses input data and reduces repeated global-memory loads. Tile size has to be 32x32 due to the thread limit of 1024.**