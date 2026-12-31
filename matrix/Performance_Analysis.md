Hardware configuration:
RTX 2050 Laptop 
```
SM Number: 16
Max threads number per SM: 1536
Max block number per SM: 16
```

The number of block that can recident on a SM is constrained by:
- allowed Block Number per SM 
- Maximun threads per SM
- Register limitation: total regs per SM / reg used by each threads
- Shared Memory: 

Performance metrics:
- Occupancy: threads per SM
- Memory Coalescing
- Warp

So the principle to assign the data when the resource is allowed
- Keep the block size the multiple of 32 - Full warp; coalecing memory access; memory latency hiding 

To examine the performance of different configuration of the block:
Input data size is 1024\*1024

The configuration of block examined:
- 4 x 4: half warp; exceeding Max block per SM
- 8 x 8: 1024 blocks will be assigned to a SM, which exceed the Max block per SM
- 16 x 16: exceed Max block per SM (256)
- 32 x 8 (coalecing memory access): compare to 16 x 16; with memory coalecing access
- 16 x 32: 
- 32 x 16
- 32 x 32

```
GPU: NVIDIA GeForce RTX 2050 | SM: 16 | MaxThreads/SM: 1536 | MaxBlocks/SM: 16

=== Matrix Size: 1024 x 1024 (avg of 20 runs) ===
Config           | BlockDim    | TotalBlks  | MaxBlk/SM | Occupancy  | Time       | Throughput
-------------------------------------------------------------------------------------------------
Half-Warp        | ( 4, 4)=  16 | Grid=65536 | Blk/SM=16 | Occ= 16.7% |  17.870 ms |  120.2 GFLOP/s
Small-Blk(64)    | ( 8, 8)=  64 | Grid=16384 | Blk/SM=16 | Occ= 66.7% |   7.412 ms |  289.7 GFLOP/s
Tall-Blk(256)    | ( 8,32)= 256 | Grid= 4096 | Blk/SM= 6 | Occ=100.0% |   6.924 ms |  310.2 GFLOP/s
Square(256)      | (16,16)= 256 | Grid= 4096 | Blk/SM= 6 | Occ=100.0% |   5.669 ms |  378.8 GFLOP/s
WarpAligned256   | (32, 8)= 256 | Grid= 4096 | Blk/SM= 6 | Occ=100.0% |   5.659 ms |  379.5 GFLOP/s
Tall-Blk(512)    | (16,32)= 512 | Grid= 2048 | Blk/SM= 3 | Occ=100.0% |   5.854 ms |  366.8 GFLOP/s
WarpAligned512   | (32,16)= 512 | Grid= 2048 | Blk/SM= 3 | Occ=100.0% |   5.724 ms |  375.2 GFLOP/s
Max-Blk(1024)    | (32,32)=1024 | Grid= 1024 | Blk/SM= 1 | Occ= 66.7% |   5.606 ms |  383.0 GFLOP/s
```
1. 4x4: lack of occupancy because assigned lower threads per block; and hit the wall of MaxBlock/SM; and because the least scheduling unit is warp is 32 threads, so when ever a block runs, there is only 16 threads running which cause 50% loss;  Occupancy = 16 x 16/ 1536 = 16.7
2. 8 x 8 hits the MaxBlocks/Block, 16 x 64 = 1024; occupancy = 66.7
3. (8,32) has a significant impact on the performance, because now each warp need to access 4 rows of data
4. (16,16) compared to (32,8) doesn't have much difference, although (32,8) acchieve a slightly better performance than (16,16) same as (16,32) & (32, 16);
5. (32, 32) group has a larger blockDim which cause the occupancy of it decrease, because only 1536 threads can resident on a SM. So only 1 block can live on SM

Overall, it shows several factor that affect the performance of GPU:
- Occupancy: to keep a high occupancy you have to make the block size the multiple of 32 to fully occupy a warp; and also consider the limitaton of MaxBlock/SM and MaxThreads/SM to choose the size of block
- Sometime Register/SM and SharedMemory/SM will also affect the 
	- Memory coalescing: GPU assign the consecutive threads of the index x to the same warp, to make them make full use of memory bandwidth, it's better to let them access consecutive memory also in the same cache block (e.g. let `blockDim.x` a multiple of 32/16)
