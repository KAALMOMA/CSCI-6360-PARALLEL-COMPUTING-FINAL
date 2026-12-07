#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<stdbool.h>
#include<math.h>
#include<mpi.h>

typedef unsigned long long ticks;

extern double hashA(int row, int col, int A_cols, int randseed);
extern void setupB(double **B,  int A_cols, int B_cols, int myrank);
extern void setupLocals(double **local_A, double **local_C, int localrows, int start, int A_cols, int B_cols, int randseed);
extern void cuda_multiply(double *local_A, double *B, double *local_C, int localrows, int A_cols, int B_cols);
extern void cleanup(double *local_A, double *B, double *local_C);

// IBM POWER9 System clock with 512MHZ resolution.
static __inline__ ticks getticks(void)
{
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}


//.exe A_rows A_cols B_cols randomnum
int main(int argc, char** argv)
{
  int npes, myrank;
  MPI_Init(&argc, &argv);

  if (argc != 5) {
    fprintf(stderr, "Error: Wrong Input Arguments\n");
    MPI_Finalize();
    return 1;
  }
 
  int A_rows = atoi(argv[1]);
  int A_cols = atoi(argv[2]);
  int B_cols = atoi(argv[3]);
  int randseed = atoi(argv[4]);

  double *local_A = NULL; 
  double *B = NULL;
  double *local_C = NULL;
  double *C = NULL;

  ticks starttime = 0;
  ticks finishtime = 0;

  MPI_Comm_size(MPI_COMM_WORLD, &npes);
  MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

  setupB(&B, A_cols, B_cols, myrank);

  if (myrank == 0) {
  	C = malloc((A_rows * B_cols) * sizeof(double));
  }


  int local_rows = (A_rows / npes);
  if (myrank < (A_rows % npes)) {
  	local_rows++;
  }
  int start = 0;
  int i = 0;
  while (i < myrank) {
  	start += (A_rows / npes);
  	if (i < (A_rows % npes)) {
  		start++;
 		}
 		i++;
  }

  int recv[npes];
  i = 0;
  while (i < npes) {
  	if (i < (A_rows % npes)) {recv[i] = ((A_rows / npes) + 1) * B_cols;}
  	else {recv[i] = (A_rows / npes) * B_cols;}
  	i++;
  }
  int dis[npes];
  dis[0] = 0;
  i = 1;
  while (i < npes) {
  	dis[i] = dis[i-1] + recv[i-1];
  	i++;
  }
  
  if (local_rows != 0) {setupLocals(&local_A, &local_C, local_rows, start, A_cols, B_cols, randseed);}

  MPI_Barrier(MPI_COMM_WORLD);
  if (myrank == 0) {starttime = getticks();}

  if (local_rows != 0) {cuda_multiply(local_A, B, local_C, local_rows, A_cols, B_cols);}
 
  MPI_Gatherv(local_C, local_rows * B_cols, MPI_DOUBLE, C, recv, dis, MPI_DOUBLE, 0, MPI_COMM_WORLD);

  if (myrank == 0) {
  	finishtime = getticks();
  	printf("Total time multiplying is %lf seconds \n", (double)(finishtime - starttime) / (double)512000000.0);

  	int test = 0;
  	printf("Commensing Serial Validation of Result: \n");

  	for (int i = 0; i < A_rows; i++) {
  		for (int j = 0; j < B_cols; j++) {
  			double C_val = 0;
  			for (int k = 0; k < A_cols; k++) {
  				C_val += hashA(i,k,A_cols,randseed) * B[k * B_cols + j];
  			}
  			if (fabs(C[i * B_cols + j] - C_val) > 1e-9 * fabs(C_val)) {
  				test = 1;
  				printf("Validation Failed. Parallel C is %lf but Serial C is %lf\n", C[i * B_cols + j], C_val);
  			}
  		}
  	}
  	if (test == 0) {
  		printf("Validation Succeeded.\n");
  	}

  }

  cleanup(local_A, B, local_C);

  if (myrank == 0) {
  	free(C);
  }

  MPI_Finalize();
  return 0;
}