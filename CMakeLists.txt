cmake_minimum_required(VERSION 3.0 FATAL_ERROR)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 61)     # sm_61 = gtx1070
project (GenitorII LANGUAGES CXX CUDA)

set( GENITOR2_SRC
    src/main.cpp
    src/Genetic.cpp
    src/SNN.cpp
    src/Semiring.cpp
    src/tensormult.cu
    )

set( GENITOR2_HEADERS
     include/Genetic.h
     include/SNN.h
     include/Semiring.h
     include/Config.h
     include/nlohmann/json.hpp
     include/tensormult.cuh
     include/cuda_helper.cuh
    )
cmake_policy(SET CMP0054 NEW)
add_executable(GenitorII ${GENITOR2_SRC} ${GENITOR2_HEADERS} )
target_include_directories(GenitorII PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if (MSVC)
	set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT GenitorII)
endif (MSVC)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
target_link_libraries(GenitorII "${TORCH_LIBRARIES}")
