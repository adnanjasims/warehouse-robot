include(FetchContent)

set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

add_executable(amr_unit_tests
  test_math.cpp
  test_occupancy_grid.cpp
  test_ekf.cpp
  test_fleet_and_planning.cpp
)

target_link_libraries(amr_unit_tests
  PRIVATE
    amr_core
    GTest::gtest_main
)

amr_set_strict_warnings(amr_unit_tests)

include(GoogleTest)
gtest_discover_tests(amr_unit_tests
  DISCOVERY_TIMEOUT 30
  PROPERTIES
    TIMEOUT 60
)
