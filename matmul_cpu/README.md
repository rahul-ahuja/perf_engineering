### Instructions to perform matrix multiplication

`make clean` // remove object files from the build

`make`


### Performance Analysis

Default matrix multiplication takes the following;
`Average execution time: 18828.1 milliseconds`

We can change the order of the loops in this program without affecting its correctness. Below is the default function;

```
void matrix_multiply_run(const matrix* A, const matrix* B, matrix* C) {
    for (int i = 0; i < A->rows; ++i) {
        for (int j = 0; j < B->cols; ++j) {
            for (int k = 0; k < A->cols; ++k) {
                C->values[i][j] += A->values[i][k] * B->values[k][j];
            }
        }
    }
}
```

Below is the modified function with changed order of the loops; bringing down the execution time as follows;
`Average execution time: 5200.2 milliseconds`

```
void matrix_multiply_run(const matrix* A, const matrix* B, matrix* C) {
    for (int i = 0; i < A->rows; ++i) {
        for (int k = 0; k < A->cols; ++k) {
            for (int j = 0; j < B->cols; ++j) {
            
                C->values[i][j] += A->values[i][k] * B->values[k][j];
            }
        }
    }
}
```

In this matrix multiplication code, matrices are laid out in memory in row-major order. Access patterns for order i, k, j offers the best cache spatial locality as shown in the below slides taken from MIT Performance Engineering [link](https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/lecture-1-introduction-and-matrix-multiplication/)

![Loop ijk](images/slide.png)

![Loop ikj](images/slide2.png)



### Best Practices for Debugging

While running the program, if a segmentation fault, bus error, or assertion
failures are encountered, the debugging tool GDB or setting breakpoint can be used.
We can build the program in a Debug mode by following command which compiles without any optimizations;

`make DEBUG=1`

Once we have created a debug build, we can start a debugging session by following; to run assertion statements in the debug mode

`gdb --args ./main`
`(gdb) r`
`(gdb) bt`

Valgrind is memory checker tool; there can be initialized variables which are unused or avoid memory leaks.

`valgrind --leak-check=full ./main -p`