#include "reduccion_vector.h"
#include <cmath>
#include <omp.h>
#include <immintrin.h>

float reduccion_vector_serial(const float *vector, const int n)
{
    float resultado = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        resultado = resultado + vector[i];
    }
    return resultado;
}

float reduccion_vector_simd(const float *vector, const int n)
{
    __m256 resultado = _mm256_setzero_ps();
    int i;
    for (i = 0; i <= n - 8; i += 8)
    {
        __m256 vec = _mm256_loadu_ps(&vector[i]);
        resultado = _mm256_add_ps(resultado, vec);
    }
    float suma[8];
    _mm256_storeu_ps(suma, resultado);
    float total = suma[0] + suma[1] + suma[2] + suma[3] + suma[4] + suma[5] + suma[6] + suma[7];
    for (; i < n; ++i)
    {
        total += vector[i];
    }
    return total;
}

float reduccion_vector_omp(const float *vector, const int n)
{
    float resultado = 0.0f;
#pragma omp parallel
    {
        float suma_local = 0.0f;
        int id = omp_get_thread_num();
        int num_threads = omp_get_num_threads();
        int delta = std::ceil((n * 1.0f) / num_threads);
        int inicio = id * delta;
        int fin = std::min(inicio + delta, n);
        for (int i = inicio; i < fin; ++i)
        {
            suma_local += vector[i];
        }
#pragma omp critical
        {
            resultado += suma_local;
        }
    }
    return resultado;
}