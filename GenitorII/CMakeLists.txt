cmake_minimum_required (VERSION 2.8.11)
set( GENITOR2_SRC
    src/Genetic.cpp
	src/equations.cpp
	src/Semiring.cpp
	src/forward.cpp
	)

set( GENITOR2_HEADERS        
     include/Genetic.h
	 include/equations.h
	 include/Semiring.h
	 include/forward.h
	 )


find_package(Torch REQUIRED)

add_library(genitor2 ${GENITOR2_SRC} ${GENITOR2_HEADERS} )
target_link_libraries(genitor2 "${TORCH_LIBRARIES}")
set_property(TARGET genitor2 PROPERTY CXX_STANDARD 14)

target_include_directories(genitor2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
message(${CMAKE_CURRENT_SOURCE_DIR}/include)