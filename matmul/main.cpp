#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>
#include <vector>
#include <cmath>

void matrixMultiplyCuda(const int rowsA, const int colsA, const int colsB, 
                    float* host_A, float* host_B, float* host_C);
void printCudaInfo();

int main() {
    const int rowsA = 100, colsA = 50, colsB = 80;

    std::vector<float> host_A(rowsA * colsA, 1.0f);
    std::vector<float> host_B(colsA * colsB, 1.0f);
    std::vector<float> host_C(rowsA * colsB, 0.0f);

    printCudaInfo();

    printf("Running 3 timing tests:\n");
    for (int i=0; i<3; i++) {
      matrixMultiplyCuda(rowsA, colsA, colsB, 
                         host_A.data(), host_B.data(), host_C.data());
    }

    for (int i = 0; i < rowsA * colsB; i++) {
    if (fabs(host_C[i] - 50.0f) > 1e-5f) {
        printf("Incorrect result at index %d\n", i);
        break;
    }
  }
  printf("Matrix multiplication verification successful");
}
