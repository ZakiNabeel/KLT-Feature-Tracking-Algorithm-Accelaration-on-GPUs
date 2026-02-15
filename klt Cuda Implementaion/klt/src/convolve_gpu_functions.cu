/*********************************************************************
 * convolve_gpu_functions.cu
 * 
 * GPU convolution functions that are called from convolve.c
 * These functions have the EXACT same signatures as the CPU versions
 *********************************************************************/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include "../include/klt_util.h"

// Define ConvolutionKernel type (matching convolve.c)
#define MAX_KERNEL_WIDTH 71

typedef struct {
    int width;
    float data[MAX_KERNEL_WIDTH];
} ConvolutionKernel;

// Global GPU control variable
int gpu_enabled = 1;  // Set to 1 to enable GPU, 0 to disable
int cuda_initialized = 0;  // Track CUDA initialization

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
            exit(1); \
        } \
    } while(0)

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
    for (int k = 0; k < kernel_width; k++) {
        int input_col = col - radius + k;
        int input_idx = row * ncols + input_col;
        sum += input[input_idx] * kernel[k];
    }
    output[idx] = sum;
}


/*********************************************************************
 * GPU Horizontal Convolution - Called from convolve.c
 */
extern "C" void gpu_convolveImageHoriz(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    int radius = kernel.width / 2;
    
    // Debug: Check input data
    printf("   🔍 GPU Debug: Input image size: %dx%d, first few values: %.3f %.3f %.3f %.3f\n", 
           ncols, nrows, imgin->data[0], imgin->data[1], imgin->data[2], imgin->data[3]);
    
    // Initialize CUDA if not already done
    if (!cuda_initialized) {
        cudaError_t init_error = cudaSetDevice(0);
        if (init_error != cudaSuccess) {
            printf("⚠️  CUDA device initialization failed, disabling GPU\n");
            printf("🔍 CUDA Error: %s (code: %d)\n", cudaGetErrorString(init_error), init_error);
            gpu_enabled = 0;
            return;
        }
        cuda_initialized = 1;
        printf("✅ CUDA device initialized successfully\n");
    }
    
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
    printf("   GPU time: %.3f ms\n", gpu_time);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Debug: Check output data
    printf("   🔍 GPU Debug: Output first few values: %.3f %.3f %.3f %.3f\n", 
           imgout->data[0], imgout->data[1], imgout->data[2], imgout->data[3]);
    
    // Cleanup with error checking
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_kernel));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    printf("   ✅ GPU horizontal convolution completed!\n");
}

/*********************************************************************
 * GPU Vertical Convolution - Called from convolve.c
 */

/*********************************************************************
 * Control functions
 */
extern "C" void enableGPU() {
    gpu_enabled = 1;
    printf("✅ GPU acceleration enabled\n");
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
    
    float sum = 0.0f;
    float weight = 0.0f;
    
    // Apply vertical convolution
    for (int k = 0; k < kernel_width; k++) {
        int y = row - radius + k;
        if (y >= 0 && y < nrows) {
            float k_val = kernel[k];
            sum += input[y * ncols + col] * k_val;
            weight += k_val;
        }
    }
    
    if (weight != 0.0f) {
        output[row * ncols + col] = sum / weight;
    } else {
        output[row * ncols + col] = input[row * ncols + col];
    }
}

/*********************************************************************
 * GPU Vertical Convolution Host Function
 */
extern "C" void gpu_convolveImageVert(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    if (!gpu_enabled) return;
    
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int image_size = ncols * nrows;
    
    printf("🚀 GPU VERTICAL CONVOLUTION (Size: %dx%d, Kernel: %d)\n", 
           ncols, nrows, kernel.width);
    
    // Initialize CUDA if not already done
    if (!cuda_initialized) {
        cudaError_t init_error = cudaSetDevice(0);
        if (init_error != cudaSuccess) {
            printf("⚠️  CUDA device initialization failed, disabling GPU\n");
            printf("🔍 CUDA Error: %s (code: %d)\n", cudaGetErrorString(init_error), init_error);
            gpu_enabled = 0;
            return;
        }
        cuda_initialized = 1;
        printf("✅ CUDA device initialized successfully\n");
    }
    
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
    
    int radius = kernel.width / 2;
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    gpu_convolveImageVertKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel.width, radius);
    CUDA_CHECK(cudaEventRecord(stop));
    
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float gpu_time;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time, start, stop));
    printf("   GPU time: %.3f ms\n", gpu_time);
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    printf("   ✅ GPU vertical convolution completed!\n");
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_kernel));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

extern "C" void disableGPU() {
    gpu_enabled = 0;
    printf("❌ GPU acceleration disabled\n");
}

extern "C" int isGPUEnabled() {
    return gpu_enabled;
}

extern "C" void cleanupGPU() {
    printf("🧹 Starting GPU cleanup...\n");
    if (cuda_initialized) {
        printf("   Resetting CUDA device...\n");
        cudaError_t error = cudaDeviceReset();
        if (error != cudaSuccess) {
            printf("   ⚠️  CUDA reset warning: %s\n", cudaGetErrorString(error));
        }
        cuda_initialized = 0;
        printf("   ✅ GPU cleanup completed\n");
    } else {
        printf("   ℹ️  GPU was not initialized, nothing to cleanup\n");
    }
}
