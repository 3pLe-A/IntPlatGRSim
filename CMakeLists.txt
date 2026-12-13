# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.22)
project(genrel VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Kokkos 4.0 REQUIRED)          # -DKokkos_ROOT=...; CUDA builds need its nvcc_wrapper
find_package(HDF5 REQUIRED COMPONENTS C)   # -DHDF5_ROOT=...

add_library(genrel_core INTERFACE)
target_include_directories(genrel_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(genrel_core INTERFACE Kokkos::kokkos)

add_library(genrel_lib STATIC src/io.cpp src/scenarios.cpp src/render.cpp)
target_include_directories(genrel_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${HDF5_INCLUDE_DIRS})
target_link_libraries(genrel_lib PUBLIC genrel_core ${HDF5_C_LIBRARIES})

add_executable(genrel_run apps/genrel_run.cpp)
target_link_libraries(genrel_run PRIVATE genrel_lib)

add_executable(genrel_render apps/genrel_render.cpp)
target_link_libraries(genrel_render PRIVATE genrel_lib)

include(CTest)
if(BUILD_TESTING)
  add_executable(genrel_tests tests/genrel_tests.cpp)
  target_link_libraries(genrel_tests PRIVATE genrel_lib)
  foreach(t metric_identity schwarzschild_isco kerr_isco photon_sphere perihelion conservation cpu_gpu hdf5_roundtrip
            cosmo_analytic flrw_redshift kasner sds star_tov)
    add_test(NAME ${t} COMMAND genrel_tests ${t})
  endforeach()
endif()
