# Strict warning policy for production C++20 targets.
# Eigen / third-party headers must be included as SYSTEM so their
# diagnostics do not fail the build under -Werror.

function(amr_set_strict_warnings target)
  if(NOT TARGET ${target})
    message(FATAL_ERROR "amr_set_strict_warnings: target '${target}' does not exist")
  endif()

  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /WX /permissive-)
  else()
    target_compile_options(${target} PRIVATE
      -Wall
      -Wextra
      -Werror
      -pedantic
      -Wshadow
      -Wnon-virtual-dtor
      -Wold-style-cast
      -Wcast-align
      -Wunused
      -Woverloaded-virtual
      -Wconversion
      -Wsign-conversion
      -Wnull-dereference
      -Wformat=2
    )
  endif()
endfunction()
