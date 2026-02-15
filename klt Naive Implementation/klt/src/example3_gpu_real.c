/*********************************************************************
 * example3_gpu_real.c
 * 
 * Real KLT algorithm with GPU acceleration
 * This is the SAME as example3.c but uses GPU functions for convolution
 *********************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "klt_util.h"
#include "klt.h"

// Define ConvolutionKernel type (from convolve.h)
#define MAX_KERNEL_WIDTH 71

typedef struct {
    int width;
    float data[MAX_KERNEL_WIDTH];
} ConvolutionKernel;

// External GPU functions
extern void gpu_convolveImageHoriz(_KLT_FloatImage imgin, ConvolutionKernel kernel, _KLT_FloatImage imgout);
extern void gpu_convolveImageVert(_KLT_FloatImage imgin, ConvolutionKernel kernel, _KLT_FloatImage imgout);
extern int gpu_enabled;

// Forward declarations for missing functions
extern unsigned char *pgmReadFile(char *fname, char *comment, int *ncols, int *nrows);
extern void _KLTToFloatImage(unsigned char *img, int ncols, int nrows, _KLT_FloatImage floatimg);

int main(int argc, char **argv) {
    printf("🚀 KLT ALGORITHM WITH GPU ACCELERATION\n");
    printf("=====================================\n");
    
    // Enable GPU acceleration
    gpu_enabled = 1;
    printf("✅ GPU acceleration enabled\n");
    
    unsigned char *img1, *img2;
    char fnamein[100], fnameout[100];
    KLT_TrackingContext tc;
    KLT_FeatureList fl;
    KLT_FeatureTable ft;
    int nFeatures = 150, nFrames = 10;
    int ncols, nrows;
    int i;
    
    /* Check number of arguments */
    if (argc != 1)  {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        exit(1);
    }
    
    /* Create tracking context and feature structures */
    tc = KLTCreateTrackingContext();
    fl = KLTCreateFeatureList(nFeatures);
    ft = KLTCreateFeatureTable(nFrames, nFeatures);
    tc->sequentialMode = TRUE;
    tc->writeInternalImages = FALSE;
    tc->affineConsistencyCheck = -1;
    
    /* Read first image */
    printf("📖 Reading first image...\n");
    img1 = pgmReadFile("input/img0.pgm", NULL, &ncols, &nrows);
    if (img1 == NULL)  {
        fprintf(stderr, "Error: Cannot read first image file\n");
        exit(1);
    }
    printf("✅ Image size: %dx%d\n", ncols, nrows);
    
    /* Allocate memory for second image */
    img2 = (unsigned char *) malloc(ncols*nrows*sizeof(unsigned char));
    
    /* Select good features */
    printf("🎯 Selecting good features (GPU accelerated)...\n");
    KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
    printf("✅ Found %d features\n", fl->nFeatures);
    
    /* Store features and write to PPM file */
    KLTStoreFeatureList(fl, ft, 0);
    printf("💾 Writing features to output/feat0.ppm...\n");
    KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "output/feat0.ppm");
    
    /* For each remaining image, track features */
    for (i = 1 ; i < nFrames ; i++)  {
        printf("🔄 Processing frame %d (GPU accelerated)...\n", i);
        
        /* Read next image */
        sprintf(fnamein, "input/img%d.pgm", i);
        pgmReadFile(fnamein, img2, &ncols, &nrows);
        
        /* Track features */
        KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
        printf("✅ Tracked %d features\n", fl->nFeatures);
        
        /* Write features to PPM file */
        sprintf(fnameout, "output/feat%d.ppm", i);
        KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, fnameout);
        
        /* Store features in table */
        KLTStoreFeatureList(fl, ft, i);
        
        /* Prepare for next iteration */
        img1 = img2;
    }
    
    /* Write feature table to files */
    printf("💾 Writing feature table...\n");
    KLTWriteFeatureTable(ft, "output/features.txt", "%5.1f");
    KLTWriteFeatureTable(ft, "output/features.ft", NULL);
    
    /* Free memory */
    free(img1);
    free(img2);
    KLTFreeTrackingContext(tc);
    KLTFreeFeatureList(fl);
    KLTFreeFeatureTable(ft);
    
    printf("🎉 KLT algorithm completed with GPU acceleration!\n");
    printf("📁 Output files created in output/ directory\n");
    
    return 0;
}
