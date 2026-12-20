cmake_minimum_required(VERSION 3.20)

project(warehouse_amr_engine
  VERSION 0.1.0
  DESCRIPTION "Autonomous Warehouse Mobile Robot navigation, perception, ML/RL & manipulation engine"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AMR_BUILD_TESTS "Build GoogleTest unit tests" ON)
option(AMR_BUILD_DEMO "Build the amr_engine demo binary" ON)
option(AMR_ENABLE_SANITIZERS "Enable ASan/UBSan in Debug builds" OFF)
option(AMR_ENABLE_MPI "Build distributed MPI Monte Carlo fleet sweep if MPI is found" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerWarnings)
include(EnsureEigen)

amr_ensure_eigen()

if(AMR_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_subdirectory(src)

if(AMR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

message(STATUS "warehouse_amr_engine ${PROJECT_VERSION} (${CMAKE_BUILD_TYPE})")
