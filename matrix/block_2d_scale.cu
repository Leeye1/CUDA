#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

__global__ void matMul2DKernel(float* M, float* N, float* P, int Width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < Width && col < Width) {
        float Pvalue = 0.0f;
        for (int k = 0; k < Width; ++k) {
            Pvalue += M[row * Width + k] * N[k * Width + col];
        }
        P[row * Width + col] = Pvalue;
    }
}

void runTest(const char* label, int bx, int by, float* d_M, float* d_N, float* d_P,
             int Width, int maxThreadsPerSM, int repeats) {
    dim3 block(bx, by, 1);
    dim3 grid((Width + bx - 1) / bx, (Width + by - 1) / by, 1);

    // 理论占用率
    int numBlocksPerSM = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocksPerSM, matMul2DKernel, bx * by, 0));
    float occupancy = (float)(numBlocksPerSM * bx * by) / maxThreadsPerSM * 100.0f;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 预热
    matMul2DKernel<<<grid, block>>>(d_M, d_N, d_P, Width);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        matMul2DKernel<<<grid, block>>>(d_M, d_N, d_P, Width);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float totalMs = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&totalMs, start, stop));
    float avgMs = totalMs / repeats;

    // 计算吞吐量 GFLOP/s: 每个元素做 Width 次乘 + Width 次加 = 2 * Width^3 次浮点运算
    double gflops = (2.0 * (double)Width * Width * Width) / (avgMs * 1e-3) / 1e9;

    printf("%-16s | (%2d,%2d)=%4d | Grid=%5d | Blk/SM=%2d | Occ=%5.1f%% | %7.3f ms | %6.1f GFLOP/s\n",
           label, bx, by, bx * by, grid.x * grid.y,
           numBlocksPerSM, occupancy, avgMs, gflops);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | SM: %d | MaxThreads/SM: %d | MaxBlocks/SM: %d\n\n",
           prop.name, prop.multiProcessorCount,
           prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor);

    int Width = 1024;
    int repeats = 20;
    size_t size = (size_t)Width * Width * sizeof(float);

    float* h_M = (float*)malloc(size);
    float* h_N = (float*)malloc(size);
    for (int i = 0; i < Width * Width; ++i) {
        h_M[i] = 1.0f;
        h_N[i] = 2.0f;
    }

    float *d_M, *d_N, *d_P;
    CHECK_CUDA(cudaMalloc(&d_M, size));
    CHECK_CUDA(cudaMalloc(&d_N, size));
    CHECK_CUDA(cudaMalloc(&d_P, size));
    CHECK_CUDA(cudaMemcpy(d_M, h_M, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_N, h_N, size, cudaMemcpyHostToDevice));

    printf("=== Matrix Size: %d x %d (avg of %d runs) ===\n", Width, Width, repeats);
    printf("%-16s | %-11s | %-10s | %-9s | %-10s | %-10s | %s\n",
           "Config", "BlockDim", "TotalBlks", "MaxBlk/SM", "Occupancy", "Time", "Throughput");
    printf("-------------------------------------------------------------------------------------------------\n");

    // 1. 故意设置的反面教材（Half-Warp）
    runTest("Half-Warp",      4,  4, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    // 2. 撞上 MaxBlocks/SM=16 上限
    runTest("Small-Blk(64)",  8,  8, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    // 3. 同样 256 线程，对比形状（x=8 vs x=16 vs x=32）
    runTest("Tall-Blk(256)",  8, 32, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    runTest("Square(256)",   16, 16, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    runTest("WarpAligned256",32,  8, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    // 4. 同样 512 线程，对比形状（x=32 vs x=16）
    runTest("Tall-Blk(512)", 16, 32, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    runTest("WarpAligned512",32, 16, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);
    // 5. 拉满 1024 线程（撞上线程槽位浪费）
    runTest("Max-Blk(1024)", 32, 32, d_M, d_N, d_P, Width, prop.maxThreadsPerMultiProcessor, repeats);

    cudaFree(d_M); cudaFree(d_N); cudaFree(d_P);
    free(h_M); free(h_N);
    return 0;
}