#ifndef REDUCCION_VECTOR_H
#define REDUCCION_VECTOR_H

float reduccion_vector_serial(const float *vector, const int n);
float reduccion_vector_simd(const float *vector, const int n);
float reduccion_vector_omp(const float *vector, const int n);
#endif