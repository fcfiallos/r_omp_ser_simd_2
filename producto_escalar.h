#ifndef PRODUCTO_ESCALAR_H
#define PRODUCTO_ESCALAR_H

float producto_escalar_serial(const float* a, const float* b, int n);
float producto_escalar_omp(const float* a, const float* b, int n);
float producto_escalar_simd(const float* a, const float* b, int n);


#endif