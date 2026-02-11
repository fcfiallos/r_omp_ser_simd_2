#include <immintrin.h>
#include "producto_escalar.h"
#include <omp.h>
#include <cmath>
#include <algorithm>

float producto_escalar_serial(const float* a, const float* b, int n) {
    float resultado = 0.0f;
    for (int i = 0; i < n; ++i) {
        resultado += a[i] * b[i];
    }
    return resultado;
}

float producto_escalar_omp(const float* a, const float* b, int n) {
    float resultado = 0.0f;
    #pragma omp parallel 
    {
        int id = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        int delta = std::ceil(n*1.0 / num_threads);
        int start = id * delta;
        int end = std::min(start + delta, n);
        float resultado_local = 0.0f;
        for (int i = start; i < end; ++i) {
            resultado_local += a[i] * b[i];
        }
        #pragma omp critical
        {
            resultado += resultado_local;
        }
    }
    return resultado;
}

float producto_escalar_simd(const float* a, const float* b, int n) {
    float resultado = 0.0f;
    int i = 0;
    __m256 sum = _mm256_setzero_ps(); 
    for (; i <= n - 8; i += 8) {
        __m256 vec_a = _mm256_loadu_ps(&a[i]); 
        __m256 vec_b = _mm256_loadu_ps(&b[i]); 
        __m256 prod = _mm256_mul_ps(vec_a, vec_b); 
        sum = _mm256_add_ps(sum, prod); 
    }

    float temp[8];
    _mm256_storeu_ps(temp, sum);
    for (int j = 0; j < 8; ++j) {
        resultado += temp[j];
    }

    for (; i < n; ++i) {
        resultado += a[i] * b[i];
    }

    return resultado;
}
