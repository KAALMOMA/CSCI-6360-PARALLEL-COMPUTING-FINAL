#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<stdbool.h>
#include<math.h>
#include<limits.h>
#include<cuda.h>
#include<cuda_runtime.h>

extern "C" 
{
double hashA(int row, int col, int A_cols, int randseed);
void setupB(double **B,  int A_cols, int B_cols, int myrank);
void setupLocals(double **local_A, double **local_C, int localrows, int start, int A_cols, int B_cols, int randseed);
void cuda_multiply(double *local_A, double *B, double *local_C, int localrows, int A_cols, int B_cols);
void cleanup(double *local_A, double *B, double *local_C);
}


double hashA(int row, int col, int A_cols, int randseed) {
	unsigned int hash = row * A_cols + col + randseed;
	hash ^= hash >> 14;
	hash *= 3719737;
	hash ^= hash >> 12;
	hash *= 1283923;
	hash ^= hash >> 18;
	return (double)hash / UINT_MAX;
}

void setupB(double **B,  int A_cols, int B_cols, int myrank) {
  cudaSetDevice( myrank % 6 );

  cudaMallocManaged((double**)B, (A_cols * B_cols)*sizeof(double));
  for (int i = 0; i < A_cols; i++) {
  	for (int j = 0; j < B_cols; j++) {
  		(*B)[i * B_cols + j] = (double)rand() / RAND_MAX;
	}
  }
}

void setupLocals(double **local_A, double **local_C, int localrows, int start, int A_cols, int B_cols, int randseed) {
  cudaMallocManaged((double**)local_A, (localrows * A_cols)*sizeof(double));
  for (int i = 0; i < localrows; i++) {
  	for (int j = 0; j < A_cols; j++) {
  		(*local_A)[i * A_cols + j] = hashA(start + i, j, A_cols, randseed);
	}
  }

  cudaMallocManaged((double**)local_C, (localrows * B_cols)*sizeof(double));
}

__global__
void multiply(double *local_A, double *B, double *local_C, int localrows, int A_cols, int B_cols) {

	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < localrows && col < B_cols) {
        double sum = 0.0;
        for (int i = 0; i < A_cols; i++) {
            sum += local_A[row * A_cols + i] * B[i * B_cols + col];
        }
        local_C[row * B_cols + col] = sum;
    }
}

void cuda_multiply(double *local_A, double *B, double *local_C, int localrows, int A_cols, int B_cols) {
	dim3 block(16, 16);
	dim3 grid((B_cols + 15) / 16, (localrows + 15) / 16);
	multiply<<<grid, block>>>(local_A, B, local_C, localrows, A_cols, B_cols);
	cudaDeviceSynchronize();
}

void cleanup(double *local_A, double *B, double *local_C) {
	cudaFree(local_A);
	cudaFree(B);
	cudaFree(local_C);
}