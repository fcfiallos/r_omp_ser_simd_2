#include "implementaciones_BLUR.h"
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <cmath>
/*
Considerar una imagen en formato RGBA, el efecto BLUR se consigue aplicando a cada pixel
el promedio de un conjunto de pixeles vecinos. */

void calcular_efecto_BLUR_serial(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto)
{
    for (uint32_t y = 0; y < alto; ++y)
    {
        for (uint32_t x = 0; x < ancho; ++x)
        {
            uint32_t sum_r = 0, sum_g = 0, sum_b = 0, sum_a = 0;
            uint32_t count = 0;

            // Iterar sobre los vecinos del pixel actual
            for (int j = -1; j <= 1; ++j)
            {
                for (int i = -1; i <= 1; ++i)
                {
                    int neighbor_x = std::clamp<int>(x + i, 0, ancho - 1);
                    int neighbor_y = std::clamp<int>(y + j, 0, alto - 1);
                    uint32_t index = (neighbor_y * ancho + neighbor_x) * 4;

                    sum_r += imagen_entrada[index];
                    sum_g += imagen_entrada[index + 1];
                    sum_b += imagen_entrada[index + 2];
                    sum_a += imagen_entrada[index + 3];
                    count++;
                }
            }

            uint32_t output_index = (y * ancho + x) * 4;
            imagen_salida[output_index] = static_cast<unsigned char>(sum_r / count);
            imagen_salida[output_index + 1] = static_cast<unsigned char>(sum_g / count);
            imagen_salida[output_index + 2] = static_cast<unsigned char>(sum_b / count);
            imagen_salida[output_index + 3] = static_cast<unsigned char>(sum_a / count);
        }
    }
}

// vecotrizacion simd 8 bits
void calcular_efecto_BLUR_simd(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto)
{
    for (uint32_t y = 0; y < alto; ++y)
    {
        for (uint32_t x = 0; x < ancho; ++x)
        {
            __m256i sum_r = _mm256_setzero_si256();
            __m256i sum_g = _mm256_setzero_si256();
            __m256i sum_b = _mm256_setzero_si256();
            __m256i sum_a = _mm256_setzero_si256();
            uint32_t count = 0;

            for (int j = -1; j <= 1; ++j)
            {
                for (int i = -1; i <= 1; ++i)
                {
                    int neighbor_x = std::clamp<int>(x + i, 0, ancho - 1);
                    int neighbor_y = std::clamp<int>(y + j, 0, alto - 1);
                    uint32_t index = (neighbor_y * ancho + neighbor_x) * 4;

                    __m128i pixel = _mm_loadu_si128(reinterpret_cast<const __m128i *>(&imagen_entrada[index]));
                    sum_r = _mm256_add_epi32(sum_r, _mm256_cvtepu8_epi32(pixel));
                    sum_g = _mm256_add_epi32(sum_g, _mm256_cvtepu8_epi32(_mm_srli_si128(pixel, 1)));
                    sum_b = _mm256_add_epi32(sum_b, _mm256_cvtepu8_epi32(_mm_srli_si128(pixel, 2)));
                    sum_a = _mm256_add_epi32(sum_a, _mm256_cvtepu8_epi32(_mm_srli_si128(pixel, 3)));
                    count++;
                }
            }

            uint32_t output_index = (y * ancho + x) * 4;
            imagen_salida[output_index] = static_cast<unsigned char>(_mm256_extract_epi32(sum_r, 0) / count);
            imagen_salida[output_index + 1] = static_cast<unsigned char>(_mm256_extract_epi32(sum_g, 0) / count);
            imagen_salida[output_index + 2] = static_cast<unsigned char>(_mm256_extract_epi32(sum_b, 0) / count);
            imagen_salida[output_index + 3] = static_cast<unsigned char>(_mm256_extract_epi32(sum_a, 0) / count);
        }
    }
}

void calcular_efecto_BLUR_omp(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto)
{
#pragma omp parallel
    {
        int num_threads = omp_get_num_threads();
        int thread_id = omp_get_thread_num();
        int delta = std::ceil(alto * 1.0f / num_threads);
        int start_row = thread_id * delta;
        int end_row = std::min(start_row + delta, static_cast<int>(alto));

        for (uint32_t y = start_row; y < end_row; ++y)
        {
            for (uint32_t x = 0; x < ancho; ++x)
            {
                uint32_t sum_r = 0, sum_g = 0, sum_b = 0, sum_a = 0;
                uint32_t count = 0;

                for (int j = -1; j <= 1; ++j)
                {
                    for (int i = -1; i <= 1; ++i)
                    {
                        int neighbor_x = std::clamp<int>(x + i, 0, ancho - 1);
                        int neighbor_y = std::clamp<int>(y + j, 0, alto - 1);
                        uint32_t index = (neighbor_y * ancho + neighbor_x) * 4;

                        sum_r += imagen_entrada[index];
                        sum_g += imagen_entrada[index + 1];
                        sum_b += imagen_entrada[index + 2];
                        sum_a += imagen_entrada[index + 3];
                        count++;
                    }
                }

                uint32_t output_index = (y * ancho + x) * 4;
                imagen_salida[output_index] = static_cast<unsigned char>(sum_r / count);
                imagen_salida[output_index + 1] = static_cast<unsigned char>(sum_g / count);
                imagen_salida[output_index + 2] = static_cast<unsigned char>(sum_b / count);
                imagen_salida[output_index + 3] = static_cast<unsigned char>(sum_a / count);
            }
        }
    }
}