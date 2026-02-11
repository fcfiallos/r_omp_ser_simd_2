#include <iostream>
#include "producto_escalar.h"
#include <vector>
#include <fmt/core.h>
#include "reduccion_vector.h"

#include "producto_matrices.h"

void imprimir_matriz(const std::vector<float>& matriz, int n) {
    //imprimir 10 primeras filas y columnas de la matriz
    fmt::print("[\n");
     for (int i = 0; i < std::min(n, 10); ++i) {
        for (int j = 0; j < std::min(n, 10); ++j) {
            fmt::println("{:.2f} ", matriz[i * n + j]);
        }
        fmt::print("\n");
    }
    fmt::print("]\n");
}

int main()
{
    int n = 1000000;
    std::vector<float> a(n, 1.0f);
    std::vector<float> b(n, 2.0f);

    float resultado_serial = producto_escalar_serial(a.data(), b.data(), n);
    float resultado_omp = producto_escalar_omp(a.data(), b.data(), n);
    float resultado_simd = producto_escalar_simd(a.data(), b.data(), n);

    fmt::print("Resultado Serial: {}\n", resultado_serial);
    fmt::print("Resultado OMP: {}\n", resultado_omp);
    fmt::print("Resultado SIMD: {}\n", resultado_simd);

    float resultado_reduccion = reduccion_vector_omp(a.data(), n);
    fmt::print("Resultado Reducción OMP: {}\n", resultado_reduccion);

    float resultado_reduccion_simd = reduccion_vector_simd(a.data(), n);
    fmt::print("Resultado Reducción SIMD: {}\n", resultado_reduccion_simd);

    float resultado_reduccion_serial = reduccion_vector_serial(a.data(), n);
    fmt::print("Resultado Reducción Serial: {}\n", resultado_reduccion_serial);

    int m = 512;
    std::vector<float> A(m * m, 1.0f);
    std::vector<float> B(m * m, 1.0f);
    std::vector<float> C_serial(m * m, 0.0f);
    std::vector<float> C_omp(m * m, 0.0f);
    std::vector<float> C_simd(m * m, 0.0f);

    producto_matrices_serial(A.data(), B.data(), C_serial.data(), m);
    imprimir_matriz(C_serial, m);
    
    producto_matrices_omp(A.data(), B.data(), C_omp.data(), m);
    imprimir_matriz(C_omp, m);

    producto_matrices_simd(A.data(), B.data(), C_simd.data(), m);

    imprimir_matriz(C_simd, m);

    return 0;
}