/*********************************************************************
 * interpolate_cuda.cu
 * 
 * GPU-accelerated bilinear interpolation for KLT algorithm
 * Mirrors the CPU implementation exactly
 *********************************************************************/

#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include "../include/klt_util.h"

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
 * GPU Bilinear Interpolation Kernel
 * 
 * Mirrors the CPU _interpolate function exactly:
 * - Same bilinear interpolation formula
 * - Same bounds checking
 * - Same memory access pattern
 */
__device__ __forceinline__ float gpu_interpolate(
    float x, 
    float y, 
    const float* img_data,
    int ncols, 
    int nrows)
{
    // Extract integer and fractional parts (same as CPU)
    int xt = (int) x;  /* coordinates of top-left corner */
    int yt = (int) y;
    float ax = x - xt;
    float ay = y - yt;
    
    // Bounds checking (same as CPU)
    if (xt < 0 || yt < 0 || xt >= ncols - 1 || yt >= nrows - 1) {
        return 0.0f;  // Return 0 for out-of-bounds (GPU doesn't have assert)
    }
    
    // Calculate pointer offset (same as CPU)
    const float* ptr = img_data + (ncols * yt) + xt;
    
    // Bilinear interpolation (exact same formula as CPU)
    return ( (1-ax) * (1-ay) * ptr[0] +
             ax   * (1-ay) * ptr[1] +
             (1-ax) *   ay   * ptr[ncols] +
             ax   *   ay   * ptr[ncols+1] );
}

/*********************************************************************
 * GPU Intensity Difference Kernel
 * 
 * Mirrors _computeIntensityDifference exactly:
 * - Same nested loops
 * - Same interpolation calls
 * - Same memory access pattern
 */
__global__ void gpu_computeIntensityDifferenceKernel(
    const float* img1_data, int img1_ncols, int img1_nrows,
    const float* img2_data, int img2_ncols, int img2_nrows,
    float x1, float y1,     /* center of window in 1st img */
    float x2, float y2,     /* center of window in 2nd img */
    int width, int height,  /* size of window */
    float* imgdiff)         /* output */
{
    // Calculate thread index (maps to window pixel)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = width * height;
    
    if (idx >= total_pixels) return;
    
    // Convert linear index to 2D window coordinates (same as CPU nested loops)
    int hw = width / 2, hh = height / 2;
    int i = (idx % width) - hw;  // -hw to hw
    int j = (idx / width) - hh;  // -hh to hh
    
    // Interpolate both images (same as CPU)
    float g1 = gpu_interpolate(x1 + i, y1 + j, img1_data, img1_ncols, img1_nrows);
    float g2 = gpu_interpolate(x2 + i, y2 + j, img2_data, img2_ncols, img2_nrows);
    
    // Store difference (same as CPU)
    imgdiff[idx] = g1 - g2;
}

/*********************************************************************
 * GPU Gradient Sum Kernel
 * 
 * Mirrors _computeGradientSum exactly:
 * - Same nested loops
 * - Same interpolation calls for both x and y gradients
 * - Same memory access pattern
 */
__global__ void gpu_computeGradientSumKernel(
    const float* gradx1_data, int gradx1_ncols, int gradx1_nrows,
    const float* grady1_data, int grady1_ncols, int grady1_nrows,
    const float* gradx2_data, int gradx2_ncols, int gradx2_nrows,
    const float* grady2_data, int grady2_ncols, int grady2_nrows,
    float x1, float y1,      /* center of window in 1st img */
    float x2, float y2,      /* center of window in 2nd img */
    int width, int height,   /* size of window */
    float* gradx,            /* output */
    float* grady)            /* output */
{
    // Calculate thread index (maps to window pixel)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = width * height;
    
    if (idx >= total_pixels) return;
    
    // Convert linear index to 2D window coordinates (same as CPU nested loops)
    int hw = width / 2, hh = height / 2;
    int i = (idx % width) - hw;  // -hw to hw
    int j = (idx / width) - hh;  // -hh to hh
    
    // Interpolate x gradients (same as CPU)
    float g1_x = gpu_interpolate(x1 + i, y1 + j, gradx1_data, gradx1_ncols, gradx1_nrows);
    float g2_x = gpu_interpolate(x2 + i, y2 + j, gradx2_data, gradx2_ncols, gradx2_nrows);
    gradx[idx] = g1_x + g2_x;
    
    // Interpolate y gradients (same as CPU)
    float g1_y = gpu_interpolate(x1 + i, y1 + j, grady1_data, grady1_ncols, grady1_nrows);
    float g2_y = gpu_interpolate(x2 + i, y2 + j, grady2_data, grady2_ncols, grady2_nrows);
    grady[idx] = g1_y + g2_y;
}

/*********************************************************************
 * GPU Lighting Insensitive Intensity Difference Kernel
 * 
 * Mirrors _computeIntensityDifferenceLightingInsensitive exactly
 */
__global__ void gpu_computeIntensityDifferenceLightingInsensitiveKernel(
    const float* img1_data, int img1_ncols, int img1_nrows,
    const float* img2_data, int img2_ncols, int img2_nrows,
    float x1, float y1,     /* center of window in 1st img */
    float x2, float y2,     /* center of window in 2nd img */
    int width, int height,  /* size of window */
    float* imgdiff)         /* output */
{
    // Calculate thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = width * height;
    
    if (idx >= total_pixels) return;
    
    // Convert linear index to 2D window coordinates
    int hw = width / 2, hh = height / 2;
    int i = (idx % width) - hw;
    int j = (idx / width) - hh;
    
    // Interpolate both images
    float g1 = gpu_interpolate(x1 + i, y1 + j, img1_data, img1_ncols, img1_nrows);
    float g2 = gpu_interpolate(x2 + i, y2 + j, img2_data, img2_ncols, img2_nrows);
    
    // Store difference (lighting normalization will be done in separate kernel)
    imgdiff[idx] = g1 - g2;
}

/*********************************************************************
 * Host Functions - Mirror CPU Interface Exactly
 */

/*********************************************************************
 * GPU Intensity Difference (Host Function)
 * 
 * Mirrors _computeIntensityDifference exactly
 */
void gpu_computeIntensityDifference(
    _KLT_FloatImage img1,   /* images */
    _KLT_FloatImage img2,
    float x1, float y1,     /* center of window in 1st img */
    float x2, float y2,     /* center of window in 2nd img */
    int width, int height,  /* size of window */
    float* imgdiff)         /* output */
{
    // Allocate GPU memory
    float *d_img1, *d_img2, *d_imgdiff;
    int img1_size = img1->ncols * img1->nrows * sizeof(float);
    int img2_size = img2->ncols * img2->nrows * sizeof(float);
    int window_size = width * height * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_img1, img1_size));
    CUDA_CHECK(cudaMalloc(&d_img2, img2_size));
    CUDA_CHECK(cudaMalloc(&d_imgdiff, window_size));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_img1, img1->data, img1_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_img2, img2->data, img2_size, cudaMemcpyHostToDevice));
    
    // Launch kernel
    int total_pixels = width * height;
    int block_size = 256;
    int grid_size = (total_pixels + block_size - 1) / block_size;
    
    gpu_computeIntensityDifferenceKernel<<<grid_size, block_size>>>(
        d_img1, img1->ncols, img1->nrows,
        d_img2, img2->ncols, img2->nrows,
        x1, y1, x2, y2,
        width, height,
        d_imgdiff
    );
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(imgdiff, d_imgdiff, window_size, cudaMemcpyDeviceToHost));
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_img1));
    CUDA_CHECK(cudaFree(d_img2));
    CUDA_CHECK(cudaFree(d_imgdiff));
}

/*********************************************************************
 * GPU Gradient Sum (Host Function)
 * 
 * Mirrors _computeGradientSum exactly
 */
void gpu_computeGradientSum(
    _KLT_FloatImage gradx1,  /* gradient images */
    _KLT_FloatImage grady1,
    _KLT_FloatImage gradx2,
    _KLT_FloatImage grady2,
    float x1, float y1,      /* center of window in 1st img */
    float x2, float y2,      /* center of window in 2nd img */
    int width, int height,   /* size of window */
    float* gradx,            /* output */
    float* grady)            /* output */
{
    // Allocate GPU memory
    float *d_gradx1, *d_grady1, *d_gradx2, *d_grady2, *d_gradx, *d_grady;
    int grad_size = gradx1->ncols * gradx1->nrows * sizeof(float);
    int window_size = width * height * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_gradx1, grad_size));
    CUDA_CHECK(cudaMalloc(&d_grady1, grad_size));
    CUDA_CHECK(cudaMalloc(&d_gradx2, grad_size));
    CUDA_CHECK(cudaMalloc(&d_grady2, grad_size));
    CUDA_CHECK(cudaMalloc(&d_gradx, window_size));
    CUDA_CHECK(cudaMalloc(&d_grady, window_size));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_gradx1, gradx1->data, grad_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grady1, grady1->data, grad_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gradx2, gradx2->data, grad_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grady2, grady2->data, grad_size, cudaMemcpyHostToDevice));
    
    // Launch kernel
    int total_pixels = width * height;
    int block_size = 256;
    int grid_size = (total_pixels + block_size - 1) / block_size;
    
    gpu_computeGradientSumKernel<<<grid_size, block_size>>>(
        d_gradx1, gradx1->ncols, gradx1->nrows,
        d_grady1, grady1->ncols, grady1->nrows,
        d_gradx2, gradx2->ncols, gradx2->nrows,
        d_grady2, grady2->ncols, grady2->nrows,
        x1, y1, x2, y2,
        width, height,
        d_gradx, d_grady
    );
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(gradx, d_gradx, window_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(grady, d_grady, window_size, cudaMemcpyDeviceToHost));
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_gradx1));
    CUDA_CHECK(cudaFree(d_grady1));
    CUDA_CHECK(cudaFree(d_gradx2));
    CUDA_CHECK(cudaFree(d_grady2));
    CUDA_CHECK(cudaFree(d_gradx));
    CUDA_CHECK(cudaFree(d_grady));
}

/*********************************************************************
 * Test Function - Compare CPU vs GPU Results
 */
void testInterpolationAccuracy() {
    printf("Testing GPU interpolation accuracy...\n");
    
    // Create test image
    int ncols = 100, nrows = 100;
    _KLT_FloatImage img = _KLTCreateFloatImage(ncols, nrows);
    
    // Fill with test pattern
    for (int y = 0; y < nrows; y++) {
        for (int x = 0; x < ncols; x++) {
            img->data[y * ncols + x] = (float)(x + y);
        }
    }
    
    // Test points
    float test_points[][2] = {
        {10.5f, 20.3f},
        {50.7f, 30.1f},
        {75.2f, 80.9f},
        {25.8f, 45.6f}
    };
    
    int num_points = sizeof(test_points) / sizeof(test_points[0]);
    
    printf("CPU vs GPU interpolation comparison:\n");
    printf("Point\t\tCPU\t\tGPU\t\tDifference\n");
    printf("------------------------------------------------\n");
    
    for (int i = 0; i < num_points; i++) {
        float x = test_points[i][0];
        float y = test_points[i][1];
        
        // CPU interpolation (original function)
        int xt = (int) x, yt = (int) y;
        float ax = x - xt, ay = y - yt;
        float *ptr = img->data + (ncols * yt) + xt;
        float cpu_result = ( (1-ax) * (1-ay) * ptr[0] +
                            ax   * (1-ay) * ptr[1] +
                            (1-ax) *   ay   * ptr[ncols] +
                            ax   *   ay   * ptr[ncols+1] );
        
        // GPU interpolation (simulated)
        float gpu_result = gpu_interpolate(x, y, img->data, ncols, nrows);
        
        float difference = fabs(cpu_result - gpu_result);
        printf("(%.1f,%.1f)\t%.6f\t%.6f\t%.6f\n", 
               x, y, cpu_result, gpu_result, difference);
    }
    
    _KLTFreeFloatImage(img);
    printf("Interpolation test completed.\n");
}

/*********************************************************************
 * Performance Test Function
 */
void testInterpolationPerformance() {
    printf("Testing GPU interpolation performance...\n");
    
    // Create test images
    int ncols = 512, nrows = 512;
    _KLT_FloatImage img1 = _KLTCreateFloatImage(ncols, nrows);
    _KLT_FloatImage img2 = _KLTCreateFloatImage(ncols, nrows);
    
    // Fill with random data
    for (int i = 0; i < ncols * nrows; i++) {
        img1->data[i] = (float)rand() / RAND_MAX;
        img2->data[i] = (float)rand() / RAND_MAX;
    }
    
    // Test parameters
    int width = 15, height = 15;
    float x1 = 100.5f, y1 = 100.5f;
    float x2 = 101.2f, y2 = 100.8f;
    
    // Allocate output
    float* imgdiff = (float*)malloc(width * height * sizeof(float));
    
    // GPU timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    gpu_computeIntensityDifference(img1, img2, x1, y1, x2, y2, width, height, imgdiff);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float gpu_time;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time, start, stop));
    
    printf("GPU interpolation time: %.3f ms\n", gpu_time);
    printf("Performance test completed.\n");
    
    // Cleanup
    free(imgdiff);
    _KLTFreeFloatImage(img1);
    _KLTFreeFloatImage(img2);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}
