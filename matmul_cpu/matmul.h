#pragma once

struct matrix {
    int rows;
    int cols;
    int** values;
};

void matrix_multiply_run(const matrix* A, const matrix* B, matrix* C);

matrix* make_matrix(const int rows, const int cols, unsigned int value);

void free_matrix(matrix* mat);

void print_matrix(const matrix* mat);