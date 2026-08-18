# Locate Eigen3. Prefer a system install (apt/brew); otherwise fetch the
# header-only 3.4.0 tree without running Eigen's own CMake (avoids tests/docs).

function(amr_ensure_eigen)
  if(TARGET Eigen3::Eigen)
    return()
  endif()

  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    message(STATUS "Found system Eigen3: ${EIGEN3_INCLUDE_DIR}")
    return()
  endif()

  include(FetchContent)
  FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
  )
  FetchContent_GetProperties(eigen)
  if(NOT eigen_POPULATED)
    message(STATUS "Eigen3 not found on system; fetching 3.4.0")
    cmake_policy(PUSH)
    cmake_policy(SET CMP0169 OLD)
    FetchContent_Populate(eigen)
    cmake_policy(POP)
  endif()

  add_library(amr_eigen INTERFACE)
  target_include_directories(amr_eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
  add_library(Eigen3::Eigen ALIAS amr_eigen)
endfunction()
