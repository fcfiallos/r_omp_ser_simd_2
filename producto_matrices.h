#ifndef PRODUCTO_MATRICES_H
#define PRODUCTO_MATRICES_H

void producto_matrices_serial(const float *A, const float *B, float *C, const int n);
void producto_matrices_omp(const float *A, const float *B, float *C, const int n);
void producto_matrices_simd(const float *A, const float *B, float *C, const int n);

#endif