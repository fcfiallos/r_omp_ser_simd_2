#include "producto_matrices.h"
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>

void producto_matrices_serial(const float *A, const float *B, float *C, const int n)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            float suma = 0.0f;
            for (int k = 0; k < n; ++k)
            {
                suma += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = suma;
        }
    }
}

void producto_matrices_omp(const float *A, const float *B, float *C, const int n)
{
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        int delta = std::ceil((n * 1.0f) / num_threads);
        int inicio = id * delta;
        int fin = std::min(inicio + delta, n);
        for (int i = inicio; i < fin; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                float suma = 0.0f;
                for (int k = 0; k < n; ++k)
                {
                    suma += A[i * n + k] * B[k * n + j];
                }
                C[i * n + j] = suma;
            }
        }
    }
}

void producto_matrices_simd(const float *A, const float *B, float *C, const int n)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            __m256 suma = _mm256_setzero_ps();
            int k;
            for (k = 0; k <= n - 8; k += 8)
            {
                __m256 vecA = _mm256_loadu_ps(&A[i * n + k]);
                __m256 vecB = _mm256_loadu_ps(&B[k * n + j]);
                suma = _mm256_add_ps(suma, _mm256_mul_ps(vecA, vecB));
            }
            float resultado[8];
            _mm256_storeu_ps(resultado, suma);
            float total = resultado[0] + resultado[1] + resultado[2] + resultado[3] + resultado[4] + resultado[5] + resultado[6] + resultado[7];
            for (; k < n; ++k)
            {
                total += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = total;
        }
    }
}