#include <iostream>
#include <string>

#include "matmul.h"

// Always use the same seed, so that our tests are repeatable.
unsigned int randomSeed = 1;

matrix* make_matrix(const int rows, const int cols) {
    matrix* new_matrix = new matrix();
    new_matrix->cols = cols;
    new_matrix->rows = rows;
    new_matrix->values = new int*[rows]{};
    
    for (int i = 0; i < rows; ++i) {
        new_matrix->values[i] = new int[cols]{};
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            new_matrix->values[i][j] = rand_r(&randomSeed) % 10;
        }
    }

    return new_matrix;
}

void free_matrix(matrix* mat) {
    for (int i = 0; i < mat->rows;++i) {
        delete[] mat->values[i];
    }
    delete[] mat->values;
    delete mat;
}

void print_matrix(const matrix* mat) {
    std::cout << "---Matrix---\n";
    for (int i = 0; i < mat->rows; i++) {
        for (int j = 0; j < mat->cols; ++j) {
            std::cout << mat->values[i][j] << " ";
        }
        std::cout << "\n";
    }
    std::cout << "------------\n";
}

void matrix_multiply_run(const matrix* A, const matrix* B, matrix* C) {
    for (int i = 0; i < A->rows; ++i) {
        for (int k = 0; k < A->cols; ++k) {
            for (int j = 0; j < B->cols; ++j) {
            
                C->values[i][j] += A->values[i][k] * B->values[k][j];
            }
        }
    }
}