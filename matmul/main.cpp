#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>
#include <vector>
#include <cmath>

void matrixMultiplyCuda(const int rowsA, const int colsA, const int colsB, 
                    const float* host_A, const float* host_B, float* host_C);
void printCudaInfo();

int main() {
    int matrixSize = 1024;
    const int rowsA = matrixSize, colsA = matrixSize, colsB = matrixSize;

    std::vector<float> host_A(rowsA * colsA, 1.0f);
    std::vector<float> host_B(colsA * colsB, 1.0f);
    std::vector<float> host_C(rowsA * colsB, 0.0f);

    printCudaInfo();

    matrixMultiplyCuda(rowsA, colsA, colsB, 
                         host_A.data(), host_B.data(), host_C.data());

    bool success = true;

    for (int i = 0; i < rowsA * colsB; i++) {
        if (fabs(host_C[i] - matrixSize) > 1e-5f) {
            printf("Incorrect result at index %d: got %f, expected %d\n",
                  i, host_C[i], matrixSize);

            success = false;
            break;
        }
    }

    if (success) {
        printf("Matrix multiplication verification successful\n");
    } else {
        printf("Matrix multiplication verification FAILED\n");
        return 1;
    }

    return 0;
}
