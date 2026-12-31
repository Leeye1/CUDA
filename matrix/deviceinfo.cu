#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
int main(){
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("SM Number: %d\n", prop.multiProcessorCount);
    printf("Max threads number per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max block number per SM: %d\n", prop.maxBlocksPerMultiProcessor);

    // int numBlocksPerSM;
    // cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    // &numBlocksPerSM, matMulElementKernel, 256, 0);
    // printf("当前 Kernel (Block=256) 每个 SM 最多驻留 Block 数: %d\n", numBlocksPerSM);
    
}