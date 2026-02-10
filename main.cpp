#include <iostream>
#include <vector>
#include "implementaciones_BLUR.h"
#include <omp.h>
#include <cstdint>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

int main()
{
    const char* input_image_path = "pareja.jpg";
    const char* output_image_path_serial = "output_blur_serial.png";
    const char* output_image_path_simd = "output_blur_simd.png";
    const char* output_image_path_omp = "output_blur_omp.png";

    int width, height, channels;
    unsigned char* input_image = stbi_load(input_image_path, &width, &height, &channels, 4);
    if (!input_image)
    {
        std::cerr << "Error al cargar la imagen: " << stbi_failure_reason() << std::endl;
        return 1;
    }

    std::vector<unsigned char> output_image_serial(width * height * 4);
    std::vector<unsigned char> output_image_simd(width * height * 4);
    std::vector<unsigned char> output_image_omp(width * height * 4);

    calcular_efecto_BLUR_serial(input_image, output_image_serial.data(), width, height);
    calcular_efecto_BLUR_simd(input_image, output_image_simd.data(), width, height);
    calcular_efecto_BLUR_omp(input_image, output_image_omp.data(), width, height);

    stbi_write_png(output_image_path_serial, width, height, 4, output_image_serial.data(), width * 4);
    stbi_write_png(output_image_path_simd, width, height, 4, output_image_simd.data(), width * 4);
    stbi_write_png(output_image_path_omp, width, height, 4, output_image_omp.data(), width * 4);

    stbi_image_free(input_image);
    return 0;
}

