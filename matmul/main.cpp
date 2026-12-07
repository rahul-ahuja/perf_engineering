#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>
#include <vector>
#include <cmath>


void matrixMultiplyCuda(const int rowsA, const int colsA, const int colsB, 
                    const float* host_A, const float* host_B, float* host_C,
                    int NumThreads_x, int NumThreads_y, int iterations);

void tileMatrixMultiply(const int rowsA, const int colsA, const int colsB, 
                        const float* host_A, const float* host_B, float* host_C, int iterations);
void printCudaInfo();

void usage(const char* progname) {
    printf("Usage: %s [options]\n", progname);
    printf("Program Options:\n");
    printf("    -x  --BlockSize_x <INT> Number of Threads Per Block in x\n");
    printf("    -y  --BlockSize_y <INT> Number of Threads Per Block in y\n");
    printf("    -?  --help            This message\n");
}


int main(int argc, char** argv) {
    int matrixSize = 1024;
    int NumThreads_x = 32;
    int NumThreads_y = 32;
    int iterations = 10;
    int isTiled = 0;

    const int rowsA = matrixSize, colsA = matrixSize, colsB = matrixSize;

    // parse command line options
    int opt;
    static struct option long_options[] = {
        {"blocksize_x", required_argument, 0, 'x'},
        {"blocksize_y", required_argument, 0, 'y'},
        {"tiled", no_argument, 0, 't'},
        {"help", no_argument, 0, '?'},
        {0, 0, 0, 0}
    };
    while ((opt = getopt_long(argc, argv, "?x:y:", long_options, NULL)) != EOF) {
        switch(opt) {
            case 'x':
                NumThreads_x = atoi(optarg);
                break;
            case 'y':
                NumThreads_y = atoi(optarg);
                break;
            case 'tiled':
                isTiled = 1;
                break;
            case '?':
            default:
                usage(argv[0]);
                return 1;
        }
    }

    std::vector<float> host_A(rowsA * colsA, 1.0f);
    std::vector<float> host_B(colsA * colsB, 1.0f);
    std::vector<float> host_C(rowsA * colsB, 0.0f);

    printCudaInfo();

    if (!isTiled) {
        matrixMultiplyCuda(rowsA, colsA, colsB, 
                        host_A.data(), host_B.data(), host_C.data(), 
                        NumThreads_x, NumThreads_y, iterations);
    }

    else {
        tileMatrixMultiply(rowsA, colsA, colsB, 
                            host_A.data(), host_B.data(), host_C.data(), iterations);
    }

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