cmake_minimum_required(VERSION 3.24)
project(MaelstromNativeChecks LANGUAGES CXX)

find_package(CUDAToolkit 13 REQUIRED)
include(CTest)

function(add_bridge_tool target source)
    add_executable(${target} ${source})
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF)
    target_include_directories(${target} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
endfunction()

# The bridge resolves the Driver API at runtime. These tools need the toolkit
# headers at build time and use the same bridge source as Cargo.
add_bridge_tool(compact_grid_bench compact_grid_bench.cpp)
add_bridge_tool(compact_grid_resources compact_grid_resources.cpp)

if(BUILD_TESTING)
    add_bridge_tool(maelstrom_native_tests tests.cpp)
    # The injected-driver checks use assert, including in Release builds.
    target_compile_options(maelstrom_native_tests PRIVATE -UNDEBUG)
    add_test(NAME bridge_faults COMMAND maelstrom_native_tests)
endif()
