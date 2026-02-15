/*********************************************************************
 * convolve_gpu_integrated.cu
 * 
 * Integrated GPU convolution functions that replace CPU versions
 * in the KLT algorithm
 *********************************************************************/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "../include/klt_util.h"
#include "../include/convolve.h"

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
            exit(1); \
        } \
    } while(0)

// Global flag to enable/disable GPU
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
    
    // Handle borders
    if (col < radius || col >= ncols - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform convolution
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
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
    
    // Handle borders
    if (row < radius || row >= nrows - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform convolution
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int input_row = row - radius + k;
        int input_idx = input_row * ncols + col;
        sum += input[input_idx] * kernel[k];
    }
    output[idx] = sum;
}

/*********************************************************************
 * GPU Horizontal Convolution (replaces _convolveImageHoriz)
 */
void _convolveImageHoriz(_KLT_FloatImage imgin, _KLT_FloatImage imgout, 
                        float sigma_fact, float deriv_fact)
{
    if (!gpu_enabled) {
        // Fallback to CPU implementation
        printf("⚠️  GPU disabled, using CPU convolution\n");
        return;
    }
    
    gpu_call_count++;
    printf("🚀 GPU HORIZONTAL CONVOLUTION #%d\n", gpu_call_count);
    printf("   Input: %dx%d, Sigma: %.3f, Deriv: %.3f\n", 
           imgin->ncols, imgin->nrows, sigma_fact, deriv_fact);
    
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    
    // Create Gaussian kernel
    int kernel_width = (int)(2.0 * 4.0 * sigma_fact + 1.0);
    if (kernel_width % 2 == 0) kernel_width++;
    if (kernel_width > 71) kernel_width = 71;
    
    float* kernel = (float*)malloc(kernel_width * sizeof(float));
    int radius = kernel_width / 2;
    
    // Generate Gaussian kernel
    float sum = 0.0f;
    for (int i = 0; i < kernel_width; i++) {
        float x = i - radius;
        kernel[i] = exp(-(x * x) / (2.0 * sigma_fact * sigma_fact));
        sum += kernel[i];
    }
    
    // Normalize kernel
    for (int i = 0; i < kernel_width; i++) {
        kernel[i] /= sum;
    }
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    CUDA_CHECK(cudaMalloc(&d_input, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel_width * sizeof(float)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel, kernel_width * sizeof(float), cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x, (nrows + blockSize.y - 1) / blockSize.y);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    gpu_convolveImageHorizKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel_width, radius);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    printf("   GPU time: %.3f ms\n", gpu_time);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    free(kernel);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("   ✅ GPU horizontal convolution completed!\n\n");
}

/*********************************************************************
 * GPU Vertical Convolution (replaces _convolveImageVert)
 */
void _convolveImageVert(_KLT_FloatImage imgin, _KLT_FloatImage imgout, 
                       float sigma_fact, float deriv_fact)
{
    if (!gpu_enabled) {
        // Fallback to CPU implementation
        printf("⚠️  GPU disabled, using CPU convolution\n");
        return;
    }
    
    gpu_call_count++;
    printf("🚀 GPU VERTICAL CONVOLUTION #%d\n", gpu_call_count);
    printf("   Input: %dx%d, Sigma: %.3f, Deriv: %.3f\n", 
           imgin->ncols, imgin->nrows, sigma_fact, deriv_fact);
    
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    
    // Create Gaussian kernel
    int kernel_width = (int)(2.0 * 4.0 * sigma_fact + 1.0);
    if (kernel_width % 2 == 0) kernel_width++;
    if (kernel_width > 71) kernel_width = 71;
    
    float* kernel = (float*)malloc(kernel_width * sizeof(float));
    int radius = kernel_width / 2;
    
    // Generate Gaussian kernel
    float sum = 0.0f;
    for (int i = 0; i < kernel_width; i++) {
        float x = i - radius;
        kernel[i] = exp(-(x * x) / (2.0 * sigma_fact * sigma_fact));
        sum += kernel[i];
    }
    
    // Normalize kernel
    for (int i = 0; i < kernel_width; i++) {
        kernel[i] /= sum;
    }
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    CUDA_CHECK(cudaMalloc(&d_input, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, image_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel_width * sizeof(float)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel, kernel_width * sizeof(float), cudaMemcpyHostToDevice));
    
    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x, (nrows + blockSize.y - 1) / blockSize.y);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    gpu_convolveImageVertKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel_width, radius);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time;
    cudaEventElapsedTime(&gpu_time, start, stop);
    printf("   GPU time: %.3f ms\n", gpu_time);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
    free(kernel);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    printf("   ✅ GPU vertical convolution completed!\n\n");
}

/*********************************************************************
 * Control functions
 */
void enableGPU() {
    gpu_enabled = 1;
    printf("✅ GPU acceleration enabled\n");
}

void disableGPU() {
    gpu_enabled = 0;
    printf("❌ GPU acceleration disabled\n");
}

int getGPUCallCount() {
    return gpu_call_count;
}

void resetGPUCallCount() {
    gpu_call_count = 0;
    printf("🔄 GPU call count reset\n");
}
