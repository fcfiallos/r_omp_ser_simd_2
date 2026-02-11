cmake_minimum_required(VERSION 3.16)

project(FractalJulia)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -fopenmp ")

find_package(fmt CONFIG REQUIRED)
find_package(Stb REQUIRED)

include_directories(${STB_INCLUDE_DIR})

add_executable(fractal_julia main.cpp implementaciones_BLUR.cpp
)

target_link_libraries(fractal_julia PRIVATE
    fmt::fmt
)

add_executable(rep2 main_2.cpp
    producto_escalar.cpp
    reduccion_vector.cpp
    producto_matrices.cpp
)

target_link_libraries(rep2 PRIVATE
    fmt::fmt
)

