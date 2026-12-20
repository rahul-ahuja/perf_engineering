#include <iostream>
#include <unistd.h>
#include <chrono>

#include "matmul.h"

int main(int argc, char** argv) {

    using clock = std::chrono::steady_clock;

    const int kMatrixSize = 2000;
    const int iterations = 1;

    int optchar = 0;
    int should_print = 0;
    while ((optchar = getopt(argc, argv, "p")) != -1) {
        switch(optchar) {
            case 'p':
                should_print = 1;
                break;
            
            default:
                printf("Ignoring unrecognized option: %c\n", optchar);
                continue;
        }
    }

    unsigned int randomSeed = 1;
    matrix* A = make_matrix(kMatrixSize, kMatrixSize, rand_r(&randomSeed) % 10);
    matrix* B = make_matrix(kMatrixSize, kMatrixSize, rand_r(&randomSeed) % 10);
    matrix* C = make_matrix(kMatrixSize, kMatrixSize, rand_r(&randomSeed) % 10);
    
    if (should_print) {
        std::cout << "Matrix A: \n";
        print_matrix(A);

        std::cout << "Matrix B: \n";
        print_matrix(B);
    }

    std::cout << "Running matrix_multiply_run()...\n";


    auto start = clock::now();

    for (int i = 0; i < iterations; ++i) 
        matrix_multiply_run(A, B, C);

    auto end = clock::now();
    auto totalMs = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Average execution time: "<< totalMs/iterations << " milliseconds\n";


    if (should_print) {
        std::cout << "Result Matrix C: \n";
        print_matrix(C);
    }

    free_matrix(A);
    free_matrix(B);
    free_matrix(C);
}