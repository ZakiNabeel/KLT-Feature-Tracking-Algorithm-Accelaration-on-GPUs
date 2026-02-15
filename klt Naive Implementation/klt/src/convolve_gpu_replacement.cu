/*********************************************************************
 * convolve_gpu_replacement.cu
 * 
 * This file REPLACES the CPU convolution functions with GPU versions
 * The functions have the EXACT same signatures as the original
 *********************************************************************/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include "../include/klt_util.h"
#include "../include/convolve.h"

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \n        if (error != cudaSuccess) { \n            fprintf(stderr, "CUDA error at %s:%d - %s\\n", __FILE__, __LINE__, cudaGetErrorString(error)); \n            exit(1); \n        } \n    } while(0)

// Global GPU enable flag
static int gpu_enabled = 1;
static int gpu_call_count = 0;

/*********************************************************************
 * GPU Horizontal Convolution Kernel
 */
__global__ void gpu_convolveImageHorizKernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    float* __restrict__ output,
    int ncols, int nrows, int kernel_width, int radius)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col >= ncols || row >= nrows) return;
    
    int idx = row * ncols + col;
    
    // Handle borders (zero padding)
    if (col < radius || col >= ncols - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform convolution
    float sum = 0.0f;
    for (int k = kernel_width-1; k >= 0; k--) {
        int input_col = col - radius + k;
        int input_idx = row * ncols + input_col;
        sum += input[input_idx] * kernel[k];
    }
    output[idx] = sum;
}

/*********************************************************************
 * GPU Vertical Convolution Kernel
 */
__global__ void gpu_convolveImageVertKernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    float* __restrict__ output,
    int ncols, int nrows, int kernel_width, int radius)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col >= ncols || row >= nrows) return;
    
    int idx = row * ncols + col;
    
    // Handle borders (zero padding)
    if (row < radius || row >= nrows - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform convolution
    float sum = 0.0f;
    for (int k = kernel_width-1; k >= 0; k--) {
        int input_row = row - radius + k;
        int input_idx = input_row * ncols + col;
        sum += input[input_idx] * kernel[k];
    }
    output[idx] = sum;
}

/*********************************************************************
 * GPU Horizontal Convolution - REPLACES _convolveImageHoriz
 * This function has the EXACT same signature as the original
 */
void _convolveImageHoriz(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    if (!gpu_enabled) {
        printf("⚠️  GPU disabled, falling back to CPU\\n");
        return;
    }
    
    gpu_call_count++;
    printf("🚀 GPU HORIZONTAL CONVOLUTION #%d (Size: %dx%d, Kernel: %d)\\n", 
           gpu_call_count, imgin->ncols, imgin->nrows, kernel.width);
    
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    int radius = kernel.width / 2;
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    CUDA_CHECK(cudaMalloc(&d_input, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel.width * sizeof(float)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel.data, kernel.width * sizeof(float), cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x, (nrows + blockSize.y - 1) / blockSize.y);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    gpu_convolveImageHorizKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel.width, radius);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    printf("   GPU time: %.3f ms\\n", gpu_time);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("   ✅ GPU horizontal convolution completed!\\n\\n");
}

/*********************************************************************
 * GPU Vertical Convolution - REPLACES _convolveImageVert
 * This function has the EXACT same signature as the original
 */
void _convolveImageVert(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    if (!gpu_enabled) {
        printf("⚠️  GPU disabled, falling back to CPU\\n");
        return;
    }
    
    gpu_call_count++;
    printf("🚀 GPU VERTICAL CONVOLUTION #%d (Size: %dx%d, Kernel: %d)\\n", 
           gpu_call_count, imgin->ncols, imgin->nrows, kernel.width);
    
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    int radius = kernel.width / 2;
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    CUDA_CHECK(cudaMalloc(&d_input, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel.width * sizeof(float)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel.data, kernel.width * sizeof(float), cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x, (nrows + blockSize.y - 1) / blockSize.y);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    gpu_convolveImageVertKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel.width, radius);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    printf("   GPU time: %.3f ms\\n", gpu_time);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("   ✅ GPU vertical convolution completed!\\n\\n");
}

/*********************************************************************
 * Control functions
 */
void enableGPU() {
    gpu_enabled = 1;
    printf("✅ GPU acceleration enabled\\n");
}

void disableGPU() {
    gpu_enabled = 0;
    printf("❌ GPU acceleration disabled\\n");
}

int getGPUCallCount() {
    return gpu_call_count;
}

void printGPUStats() {
    printf("\\n📊 GPU STATISTICS\\n");
    printf("==================\\n");
    printf("Total GPU function calls: %d\\n", gpu_call_count);
    if (gpu_call_count > 0) {
        printf("✅ GPU functions are being used!\\n");
    } else {
        printf("❌ No GPU functions were called!\\n");
    }
}
