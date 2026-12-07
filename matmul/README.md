In this example, if each block has 256 threads, we can determine that each
block has 256/32 or 8 warps. With three blocks in the SM, we have 8 × 3 = 24 warps in the SM. For a block whose size is not a multiple of 32, the last warp will be padded with inactive threads to fill up the 32 thread positions. For example, if a block has 48 threads, it will be partitioned into two warps and the second warp will be padded with 16 inactive threads.
A warp follows the Single Instruc￾tion, Multiple Data (SIMD) model. That is, at any instant in time, one instruction is fetched and executed by all threads in the warp.

Active and inactive warps in the same warps introduce control divergence as the execution resources are also consumed by the inactive threads. There is also control divergence with boundary conditions. 
