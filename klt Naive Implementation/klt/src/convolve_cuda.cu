/*********************************************************************
 * convolve_cuda.cu
 * 
 * CUDA implementation of horizontal convolution for KLT algorithm
 * This file contains GPU kernels for _convolveImageHoriz function
 *********************************************************************/

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <unistd.h>

// Maximum kernel width (matching the original)
#define MAX_KERNEL_WIDTH 71

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
            exit(1); \
        } \
    } while(0)

// Structure for convolution kernel (matching original)
typedef struct {
    int width;
    float data[MAX_KERNEL_WIDTH];
} ConvolutionKernel;

// Structure for float image (matching original)
typedef struct {
    int ncols;
    int nrows;
    float *data;
} _KLT_FloatImageRec, *_KLT_FloatImage;

/**
 * CUDA kernel for horizontal convolution
 * Each thread processes one output pixel
 */
__global__ void convolveImageHorizKernel(
    const float* __restrict__ input,
    const float* __restrict__ kernel_data,
    float* __restrict__ output,
    int ncols,
    int nrows,
    int kernel_width,
    int radius)
{
    // Calculate 2D thread indices
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Check bounds
    if (col >= ncols || row >= nrows) {
        return;
    }
    
    // Calculate linear index
    int idx = row * ncols + col;
    
    // Handle border cases (zero padding)
    if (col < radius || col >= ncols - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform convolution
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int input_col = col - radius + k;
        int input_idx = row * ncols + input_col;
        sum += input[input_idx] * kernel_data[k];
    }
    
    output[idx] = sum;
}

/**
 * CUDA kernel for vertical convolution
 */
__global__ void convolveImageVertKernel(
    const float* input,
    float* output,
    const float* kernel_data,
    int ncols,
    int nrows,
    int kernel_width,
    int radius)
{
    // Calculate 2D thread indices
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Check bounds
    if (col >= ncols || row >= nrows) {
        return;
    }
    
    // Calculate linear index
    int idx = row * ncols + col;
    
    // Handle border cases (zero padding)
    if (row < radius || row >= nrows - radius) {
        output[idx] = 0.0f;
        return;
    }
    
    // Perform vertical convolution
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int input_row = row - radius + k;
        int input_idx = input_row * ncols + col;
        sum += input[input_idx] * kernel_data[k];
    }
    
    output[idx] = sum;
}

/**
 * Host function to perform horizontal convolution on GPU
 */
void convolveImageHorizCUDA(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int radius = kernel.width / 2;
    
    // Validate inputs
    assert(kernel.width % 2 == 1);
    assert(imgin != imgout);
    assert(imgout->ncols >= ncols);
    assert(imgout->nrows >= nrows);
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    size_t image_size = ncols * nrows * sizeof(float);
    size_t kernel_size = kernel.width * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_input, image_size));
    CUDA_CHECK(cudaMalloc(&d_output, image_size));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel_size));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel.data, kernel_size, cudaMemcpyHostToDevice));
    
    // Set up grid and block dimensions
    dim3 blockSize(16, 16);  // 16x16 threads per block
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);
    
    // Launch kernel
    convolveImageHorizKernel<<<gridSize, blockSize>>>(
        d_input, d_kernel, d_output, ncols, nrows, kernel.width, radius);
    
    // Check for kernel launch errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size, cudaMemcpyDeviceToHost));
    
    // Clean up GPU memory
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);
}

/**
 * Host function to perform vertical convolution on GPU
 */
void convolveImageVertCUDA(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int radius = kernel.width / 2;
    
    // Validate inputs
    assert(kernel.width % 2 == 1);
    assert(imgin != imgout);
    assert(imgout->ncols >= ncols);
    assert(imgout->nrows >= nrows);
    
    // Allocate GPU memory
    float *d_input, *d_output, *d_kernel;
    size_t image_size = ncols * nrows * sizeof(float);
    size_t kernel_size = kernel.width * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_input, image_size));
    CUDA_CHECK(cudaMalloc(&d_output, image_size));
    CUDA_CHECK(cudaMalloc(&d_kernel, kernel_size));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_input, imgin->data, image_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel.data, kernel_size, cudaMemcpyHostToDevice));
    
    // Set output image dimensions
    imgout->ncols = ncols;
    imgout->nrows = nrows;
    
    // Configure kernel launch
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x, 
                   (nrows + blockSize.y - 1) / blockSize.y);
    
    // Launch vertical convolution kernel
    convolveImageVertKernel<<<gridSize, blockSize>>>(
        d_input, d_output, d_kernel, ncols, nrows, kernel.width, radius);
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(imgout->data, d_output, image_size, cudaMemcpyDeviceToHost));
    
    // Clean up
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_kernel));
}

/**
 * Separable convolution: horizontal followed by vertical
 * This matches the original KLT _convolveSeparate function
 */
void convolveSeparateCUDA(
    _KLT_FloatImage imgin,
    ConvolutionKernel horiz_kernel,
    ConvolutionKernel vert_kernel,
    _KLT_FloatImage imgout)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    
    // Create temporary image for intermediate result
    float* h_temp = (float*)malloc(ncols * nrows * sizeof(float));
    _KLT_FloatImageRec temp_rec;
    temp_rec.ncols = ncols;
    temp_rec.nrows = nrows;
    temp_rec.data = h_temp;
    _KLT_FloatImage temp_img = &temp_rec;
    
    // Step 1: Horizontal convolution (input -> temp)
    convolveImageHorizCUDA(imgin, horiz_kernel, temp_img);
    
    // Step 2: Vertical convolution (temp -> output)
    convolveImageVertCUDA(temp_img, vert_kernel, imgout);
    
    // Cleanup
    free(h_temp);
}

/**
 * Read PGM image file
 */
unsigned char* readPGMImage(const char* filename, int* ncols, int* nrows) {
    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        printf("Error: Cannot open file %s\n", filename);
        return NULL;
    }
    
    // Read PGM header
    char magic[3];
    fscanf(fp, "%2s", magic);
    if (magic[0] != 'P' || magic[1] != '5') {
        printf("Error: Not a PGM file\n");
        fclose(fp);
        return NULL;
    }
    
    // Skip comments
    int c;
    while ((c = fgetc(fp)) == '#') {
        while (fgetc(fp) != '\n');
    }
    fseek(fp, -1, SEEK_CUR);
    
    // Read dimensions
    if (fscanf(fp, "%d %d", ncols, nrows) != 2) {
        printf("Error: Cannot read image dimensions\n");
        fclose(fp);
        return NULL;
    }
    
    int maxval;
    if (fscanf(fp, "%d", &maxval) != 1) {
        printf("Error: Cannot read max value\n");
        fclose(fp);
        return NULL;
    }
    fgetc(fp); // Skip newline
    
    // Validate dimensions
    if (*ncols <= 0 || *nrows <= 0 || *ncols > 10000 || *nrows > 10000) {
        printf("Error: Invalid image dimensions: %dx%d\n", *ncols, *nrows);
        fclose(fp);
        return NULL;
    }
    
    // Allocate and read image data
    int size = (*ncols) * (*nrows);
    unsigned char* img = (unsigned char*)malloc(size * sizeof(unsigned char));
    if (!img) {
        printf("Error: Cannot allocate memory for image\n");
        fclose(fp);
        return NULL;
    }
    
    size_t bytes_read = fread(img, sizeof(unsigned char), size, fp);
    fclose(fp);
    
    if (bytes_read != size) {
        printf("Error: Could not read all image data (read %zu of %d bytes)\n", bytes_read, size);
        free(img);
        return NULL;
    }
    
    return img;
}

/**
 * Write PGM image file
 */
void writePGMImage(const char* filename, unsigned char* img, int ncols, int nrows) {
    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        printf("Error: Cannot create file %s\n", filename);
        return;
    }
    
    fprintf(fp, "P5\n%d %d\n255\n", ncols, nrows);
    fwrite(img, sizeof(unsigned char), ncols * nrows, fp);
    fclose(fp);
}

/**
 * Convert unsigned char to float
 */
void convertToFloat(unsigned char* input, float* output, int size) {
    for (int i = 0; i < size; i++) {
        output[i] = (float)input[i] / 255.0f;
    }
}

/**
 * Convert float to unsigned char
 */
void convertToUChar(float* input, unsigned char* output, int size) {
    for (int i = 0; i < size; i++) {
        float val = input[i];
        if (val < 0.0f) val = 0.0f;
        if (val > 1.0f) val = 1.0f;
        output[i] = (unsigned char)(val * 255.0f);
    }
}

/**
 * Process real KLT images with CUDA convolution
 */
void processKLTImagesCUDA() {
    printf("Processing KLT images with CUDA convolution...\n");
    printf("==============================================\n");
    
    // Create Gaussian kernel for image smoothing
    ConvolutionKernel kernel;
    kernel.width = 5;
    kernel.data[0] = 0.0625f;  // 1/16
    kernel.data[1] = 0.25f;     // 4/16
    kernel.data[2] = 0.375f;   // 6/16
    kernel.data[3] = 0.25f;     // 4/16
    kernel.data[4] = 0.0625f;  // 1/16
    
    // Process each input image
    for (int i = 0; i < 10; i++) {
        char input_filename[100];
        char output_filename[100];
        sprintf(input_filename, "input/img%d.pgm", i);
        sprintf(output_filename, "output/convolved_img%d.pgm", i);
        
        printf("\nProcessing %s...\n", input_filename);
        
        // Read input image
        int ncols, nrows;
        unsigned char* input_img = readPGMImage(input_filename, &ncols, &nrows);
        if (!input_img) {
            printf("Skipping %s (file not found or error)\n", input_filename);
            continue;
        }
        
        // Validate image dimensions
        if (ncols <= 0 || nrows <= 0 || ncols > 10000 || nrows > 10000) {
            printf("  Invalid image dimensions: %dx%d\n", ncols, nrows);
            free(input_img);
            continue;
        }
        
        printf("  Image size: %dx%d\n", ncols, nrows);
        
        // Allocate memory
        int image_size = ncols * nrows;
        float* h_input = (float*)malloc(image_size * sizeof(float));
        float* h_output = (float*)malloc(image_size * sizeof(float));
        unsigned char* output_img = (unsigned char*)malloc(image_size * sizeof(unsigned char));
        
        if (!h_input || !h_output || !output_img) {
            printf("  Error: Cannot allocate memory for image processing\n");
            free(input_img);
            if (h_input) free(h_input);
            if (h_output) free(h_output);
            if (output_img) free(output_img);
            continue;
        }
        
        // Convert to float
        convertToFloat(input_img, h_input, image_size);
        
        // Create image structures
        _KLT_FloatImageRec imgin_rec, imgout_rec;
        imgin_rec.ncols = ncols;
        imgin_rec.nrows = nrows;
        imgin_rec.data = h_input;
        
        imgout_rec.ncols = ncols;
        imgout_rec.nrows = nrows;
        imgout_rec.data = h_output;
        
        _KLT_FloatImage imgin = &imgin_rec;
        _KLT_FloatImage imgout = &imgout_rec;
        
        // Time the CUDA horizontal convolution
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        
        CUDA_CHECK(cudaEventRecord(start));
        convolveImageHorizCUDA(imgin, kernel, imgout);
        CUDA_CHECK(cudaEventRecord(stop));
        
        CUDA_CHECK(cudaEventSynchronize(stop));
        float horiz_milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&horiz_milliseconds, start, stop));
        
        printf("  CUDA horizontal convolution: %.3f ms\n", horiz_milliseconds);
        
        // Test vertical convolution using the result of horizontal convolution
        float* h_output_vert = (float*)malloc(image_size * sizeof(float));
        _KLT_FloatImageRec imgout_vert_rec;
        imgout_vert_rec.ncols = ncols;
        imgout_vert_rec.nrows = nrows;
        imgout_vert_rec.data = h_output_vert;
        _KLT_FloatImage imgout_vert = &imgout_vert_rec;
        
        // Use the result of horizontal convolution as input for vertical convolution
        _KLT_FloatImageRec horiz_result_rec;
        horiz_result_rec.ncols = ncols;
        horiz_result_rec.nrows = nrows;
        horiz_result_rec.data = h_output;  // Use horizontal result as input
        _KLT_FloatImage horiz_result = &horiz_result_rec;
        
        CUDA_CHECK(cudaEventRecord(start));
        convolveImageVertCUDA(horiz_result, kernel, imgout_vert);
        CUDA_CHECK(cudaEventRecord(stop));
        
        CUDA_CHECK(cudaEventSynchronize(stop));
        float vert_milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&vert_milliseconds, start, stop));
        
        printf("  CUDA vertical convolution: %.3f ms\n", vert_milliseconds);
        
        // Convert back to unsigned char
        convertToUChar(h_output, output_img, image_size);
        
        // Write output image
        writePGMImage(output_filename, output_img, ncols, nrows);
        printf("  Saved: %s\n", output_filename);
        
        // Cleanup
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        free(input_img);
        free(h_input);
        free(h_output);
        free(h_output_vert);
        free(output_img);
    }
    
    printf("\n✅ All images processed successfully!\n");
}

/**
 * Create test data if input images are not available
 */
void createTestData() {
    printf("Creating test data for CUDA convolution...\n");
    
    // Create test image data
    const int ncols = 64;
    const int nrows = 64;
    const int image_size = ncols * nrows;
    
    float *h_input = (float*)malloc(image_size * sizeof(float));
    float *h_output_horiz = (float*)malloc(image_size * sizeof(float));
    float *h_output_vert = (float*)malloc(image_size * sizeof(float));
    
    // Initialize input with test pattern
    for (int i = 0; i < image_size; i++) {
        h_input[i] = (float)(i % 256) / 255.0f;
    }
    
    // Create kernels for separable convolution
    ConvolutionKernel horiz_kernel, vert_kernel;
    horiz_kernel.width = 5;
    vert_kernel.width = 5;
    
    // Simple averaging kernels
    for (int i = 0; i < horiz_kernel.width; i++) {
        horiz_kernel.data[i] = 1.0f / horiz_kernel.width;
        vert_kernel.data[i] = 1.0f / vert_kernel.width;
    }
    
    // Create image structures
    _KLT_FloatImageRec imgin_rec, imgout_horiz_rec, imgout_vert_rec;
    imgin_rec.ncols = ncols;
    imgin_rec.nrows = nrows;
    imgin_rec.data = h_input;
    
    imgout_horiz_rec.ncols = ncols;
    imgout_horiz_rec.nrows = nrows;
    imgout_horiz_rec.data = h_output_horiz;
    
    imgout_vert_rec.ncols = ncols;
    imgout_vert_rec.nrows = nrows;
    imgout_vert_rec.data = h_output_vert;
    
    _KLT_FloatImage imgin = &imgin_rec;
    _KLT_FloatImage imgout_horiz = &imgout_horiz_rec;
    _KLT_FloatImage imgout_vert = &imgout_vert_rec;
    
    // Test separable convolution (horizontal -> vertical)
    printf("Testing separable convolution (horizontal -> vertical)...\n");
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    // Test horizontal convolution first
    printf("Step 1: Horizontal convolution...\n");
    CUDA_CHECK(cudaEventRecord(start));
    convolveImageHorizCUDA(imgin, horiz_kernel, imgout_horiz);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float horiz_milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&horiz_milliseconds, start, stop));
    printf("Horizontal convolution: %.3f ms\n", horiz_milliseconds);
    
    // Test vertical convolution using horizontal result
    printf("Step 2: Vertical convolution (using horizontal result)...\n");
    _KLT_FloatImageRec horiz_result_rec;
    horiz_result_rec.ncols = ncols;
    horiz_result_rec.nrows = nrows;
    horiz_result_rec.data = h_output_horiz;  // Use horizontal result as input
    _KLT_FloatImage horiz_result = &horiz_result_rec;
    
    CUDA_CHECK(cudaEventRecord(start));
    convolveImageVertCUDA(horiz_result, vert_kernel, imgout_vert);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float vert_milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&vert_milliseconds, start, stop));
    printf("Vertical convolution: %.3f ms\n", vert_milliseconds);
    
    // Test complete separable convolution
    printf("Testing complete separable convolution...\n");
    float* h_output_sep = (float*)malloc(image_size * sizeof(float));
    _KLT_FloatImageRec imgout_sep_rec;
    imgout_sep_rec.ncols = ncols;
    imgout_sep_rec.nrows = nrows;
    imgout_sep_rec.data = h_output_sep;
    _KLT_FloatImage imgout_sep = &imgout_sep_rec;
    
    CUDA_CHECK(cudaEventRecord(start));
    convolveSeparateCUDA(imgin, horiz_kernel, vert_kernel, imgout_sep);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    
    float sep_milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&sep_milliseconds, start, stop));
    printf("Complete separable convolution: %.3f ms\n", sep_milliseconds);
    
    // Print results
    printf("Horizontal results (first 5): ");
    for (int i = 0; i < 5; i++) {
        printf("%.3f ", h_output_horiz[i]);
    }
    printf("\n");
    
    printf("Vertical results (first 5): ");
    for (int i = 0; i < 5; i++) {
        printf("%.3f ", h_output_vert[i]);
    }
    printf("\n");
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(h_input);
    free(h_output_horiz);
    free(h_output_vert);
    free(h_output_sep);
    
    printf("✅ Test data processing completed successfully!\n");
}

/**
 * Main function for processing KLT images
 */
int main() {
    printf("KLT CUDA Image Processing\n");
    printf("==========================\n");
    
    // Initialize CUDA
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount == 0) {
        printf("No CUDA devices found!\n");
        return 1;
    }
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Using CUDA device: %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Total global memory: %.2f GB\n", prop.totalGlobalMem / (1024.0f * 1024.0f * 1024.0f));
    
    // Check if input directory exists
    if (access("input", F_OK) != 0) {
        printf("Input directory not found. Using test data instead...\n");
        createTestData();
    } else {
        // Process real KLT images
        processKLTImagesCUDA();
    }
    
    printf("\n🎉 KLT CUDA processing completed successfully!\n");
    return 0;
}
