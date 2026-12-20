set(AMR_CORE_SOURCES
  core/math.cpp
  perception/occupancy_grid.cpp
  state_estimation/ekf.cpp
  planning/global_planner.cpp
  planning/local_planner.cpp
  fleet/mission_dispatcher.cpp
)

add_library(amr_core ${AMR_CORE_SOURCES})
add_library(amr::core ALIAS amr_core)

target_include_directories(amr_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(amr_core PUBLIC Eigen3::Eigen)
target_compile_features(amr_core PUBLIC cxx_std_20)
amr_set_strict_warnings(amr_core)

# Release loops are hot-path (EKF predict/update, raycasts). Keep NDEBUG on
# Eigen asserts in Release; leave them on in Debug.
target_compile_definitions(amr_core
  PUBLIC
    AMR_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    AMR_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    AMR_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

if(AMR_BUILD_DEMO)
  add_executable(amr_engine app/main.cpp)
  target_link_libraries(amr_engine PRIVATE amr_core)
  amr_set_strict_warnings(amr_engine)
endif()

if(AMR_ENABLE_MPI)
  find_package(MPI QUIET COMPONENTS CXX)
  if(MPI_CXX_FOUND)
    message(STATUS "Found MPI: ${MPI_CXX_COMPILER} - building amr_mpi_sweep")
    add_executable(amr_mpi_sweep app/mpi_fleet_sweep.cpp)
    target_link_libraries(amr_mpi_sweep PRIVATE amr_core MPI::MPI_CXX)
    amr_set_strict_warnings(amr_mpi_sweep)
  else()
    message(STATUS "MPI not found; skipping amr_mpi_sweep target")
  endif()
endif()
