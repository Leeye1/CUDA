#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// 错误检查宏
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// 1. 每个线程算 1 个元素 (2D)
__global__ void matMulElementKernel(float* M, float* N, float* P, int Width) {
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

// 2. 每个线程算 1 行 (1D)
__global__ void matMulRowKernel(float* M, float* N, float* P, int Width) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < Width) {
        for (int col = 0; col < Width; ++col) {
            float Pvalue = 0.0f;
            for (int k = 0; k < Width; ++k) {
                Pvalue += M[row * Width + k] * N[k * Width + col];
            }
            P[row * Width + col] = Pvalue;
        }
    }
}

// 3. 每个线程算 1 列 (1D)
__global__ void matMulColKernel(float* M, float* N, float* P, int Width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < Width) {
        for (int row = 0; row < Width; ++row) {
            float Pvalue = 0.0f;
            for (int k = 0; k < Width; ++k) {
                Pvalue += M[row * Width + k] * N[k * Width + col];
            }
            P[row * Width + col] = Pvalue;
        }
    }
}

// 比较两个输出矩阵是否一致
bool checkResult(float* ref, float* res, int n) {
    for (int i = 0; i < n; ++i) {
        if (fabs(ref[i] - res[i]) > 1e-2f) {
            printf("Mismatch at %d: ref=%f, res=%f\n", i, ref[i], res[i]);
            return false;
        }
    }
    return true;
}

int main() {
    // 可以修改这个尺寸测试不同规模（比如 512, 1024, 2048）
    int Width = 512;
    size_t size = (size_t)Width * Width * sizeof(float);

    float* h_M = (float*)malloc(size);
    float* h_N = (float*)malloc(size);
    float* h_P_elem = (float*)malloc(size);
    float* h_P_row  = (float*)malloc(size);
    float* h_P_col  = (float*)malloc(size);

    // 初始化随机小数据（防止浮点累加误差过大）
    for (int i = 0; i < Width * Width; ++i) {
        h_M[i] = (float)(rand() % 10) / 10.0f;
        h_N[i] = (float)(rand() % 10) / 10.0f;
    }

    float *d_M, *d_N, *d_P;
    CHECK_CUDA(cudaMalloc(&d_M, size));
    CHECK_CUDA(cudaMalloc(&d_N, size));
    CHECK_CUDA(cudaMalloc(&d_P, size));

    CHECK_CUDA(cudaMemcpy(d_M, h_M, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_N, h_N, size, cudaMemcpyHostToDevice));

    // 配置 CUDA 计时事件
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    float ms = 0.0f;

    // 线程块/网格配置
    dim3 block2D(16, 16, 1);
    dim3 grid2D((Width + 15) / 16, (Width + 15) / 16, 1);

    dim3 block1D(256, 1, 1);
    dim3 grid1D((Width + 255) / 256, 1, 1);

    // 预热 GPU（消除首次启动开销）
    matMulElementKernel<<<grid2D, block2D>>>(d_M, d_N, d_P, Width);
    CHECK_CUDA(cudaDeviceSynchronize());

    printf("Matrix Size: %d x %d\n", Width, Width);
    printf("----------------------------------------\n");

    // 测试 1: Per Element (2D)
    CHECK_CUDA(cudaEventRecord(start));
    matMulElementKernel<<<grid2D, block2D>>>(d_M, d_N, d_P, Width);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaMemcpy(h_P_elem, d_P, size, cudaMemcpyDeviceToHost));
    printf("1. Per-Element (2D): %8.3f ms\n", ms);

    // 测试 2: Per Row (1D)
    CHECK_CUDA(cudaEventRecord(start));
    matMulRowKernel<<<grid1D, block1D>>>(d_M, d_N, d_P, Width);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaMemcpy(h_P_row, d_P, size, cudaMemcpyDeviceToHost));
    printf("2. Per-Row     (1D): %8.3f ms  [Match: %s]\n", ms,
           checkResult(h_P_elem, h_P_row, Width * Width) ? "PASS" : "FAIL");

    // 测试 3: Per Column (1D)
    CHECK_CUDA(cudaEventRecord(start));
    matMulColKernel<<<grid1D, block1D>>>(d_M, d_N, d_P, Width);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaMemcpy(h_P_col, d_P, size, cudaMemcpyDeviceToHost));
    printf("3. Per-Column  (1D): %8.3f ms  [Match: %s]\n", ms,
           checkResult(h_P_elem, h_P_col, Width * Width) ? "PASS" : "FAIL");

    // 清理资源
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);
    free(h_M); free(h_N); free(h_P_elem); free(h_P_row); free(h_P_col);
    return 0;
}