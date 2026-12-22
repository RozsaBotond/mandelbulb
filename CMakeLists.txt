cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(mandelbulb LANGUAGES CXX CUDA)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MANDELBULB_BUILD_TESTS "Build the tests" ON)
option(MANDELBULB_BUILD_TOOLS "Build CLI tools" ON)

find_package(CUDAToolkit REQUIRED)

file(GLOB MANDELBULB_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/lib/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/lib/*.cu
)
list(REMOVE_ITEM MANDELBULB_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/lib/main.cpp)

add_library(mandelbulb STATIC ${MANDELBULB_SOURCES})
target_include_directories(mandelbulb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/lib/headers)
target_compile_features(mandelbulb PUBLIC cxx_std_23 cuda_std_20)
target_compile_options(mandelbulb PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(mandelbulb PUBLIC CUDA::cudart)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/lib/main.cpp)
    add_executable(mandelbulb_app lib/main.cpp)
    target_link_libraries(mandelbulb_app PRIVATE mandelbulb)
endif()

if(MANDELBULB_BUILD_TOOLS)
    include(FetchContent)
    FetchContent_Declare(
        cli11
        GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
        GIT_TAG v2.5.0
        GIT_SHALLOW TRUE
        SYSTEM
    )
    set(CLI11_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CLI11_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(CLI11_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cli11)

    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/render.cpp)
        add_executable(mandelbulb_render tools/render.cpp)
        target_compile_options(mandelbulb_render PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        )
        target_link_libraries(mandelbulb_render PRIVATE mandelbulb CLI11::CLI11)
    endif()

    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/bench.cpp)
        add_executable(mandelbulb_bench tools/bench.cpp)
        target_compile_options(mandelbulb_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        )
        target_link_libraries(mandelbulb_bench PRIVATE mandelbulb CLI11::CLI11)
    endif()
endif()

if(MANDELBULB_BUILD_TESTS)
    enable_testing()

    foreach(name valueTypesTest volumeCacheTest)
        add_executable(${name} tests/${name}.cpp)
        target_compile_options(${name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
        )
        target_link_libraries(${name} PRIVATE mandelbulb)
        add_test(NAME ${name} COMMAND ${name})
    endforeach()

    foreach(name voxelizerTest rendererTest fractalSessionTest)
        add_executable(${name} tests/${name}.cpp)
        target_compile_options(${name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
        )
        target_link_libraries(${name} PRIVATE mandelbulb)
        add_test(NAME ${name} COMMAND ${name})
        set_tests_properties(${name} PROPERTIES LABELS gpu)
    endforeach()
endif()
