cmake_minimum_required (VERSION 2.8.11)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project (GA4GPU)
set( MAIN_SRC
    src/main.cpp
)

add_executable (GA4GPU ${MAIN_SRC})
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT GA4GPU)
add_subdirectory (GenitorII)
target_link_libraries(GA4GPU genitor2)
