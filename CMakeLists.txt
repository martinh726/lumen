cmake_minimum_required(VERSION 3.20)
project(lumen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

# Engine as a library so the CLI, tests and python bindings can all use it
add_library(lumen_core
  src/loader.cpp
)
target_include_directories(lumen_core PUBLIC src)

# CLI
add_executable(engine src/main.cpp)
target_link_libraries(engine PRIVATE lumen_core)

# Tests, googletest gets downloaded on first configure
option(LUMEN_BUILD_TESTS "Build tests" ON)
if(LUMEN_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_subdirectory(tests)
endif()
