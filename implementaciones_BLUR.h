#ifndef IMPLEMENTACIONES_BLUR_H
#define IMPLEMENTACIONES_BLUR_H
#include <cstdint>

void calcular_efecto_BLUR_serial(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto);
void calcular_efecto_BLUR_simd(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto);
void calcular_efecto_BLUR_omp(const unsigned char *imagen_entrada, unsigned char *imagen_salida, uint32_t ancho, uint32_t alto);

#endif // IMPLEMENTACIONES_BLUR_H