#include <stdio.h>
#include <cuda_runtime.h>

__global__ void Hello(void) {
    printf("Hello from thread %d in block %d!\n", threadIdx.x, blockIdx.x);
}

int main() {
    Hello<<<2, 4>>>();

    // 1. 检查 kernel 启动本身有没有报错
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Launch Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    // 2. 等待执行完成并刷新打印缓冲区
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("Sync Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("Done.\n");
    return 0;
}