cmake_minimum_required(VERSION 3.18)
project(CUDALearningProject LANGUAGES CXX CUDA)

# Require C++11
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Set CUDA architecture (adjust based on your GPU)
# Common values: 60 (Pascal), 70 (Volta), 75 (Turing), 80 (Ampere), 86 (RTX 30xx)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80)
endif()

# CUDA compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# Find all .cu files in examples directory
file(GLOB EXAMPLE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cu")

# Create executable for each example
foreach(EXAMPLE_SOURCE ${EXAMPLE_SOURCES})
    # Get filename without extension
    get_filename_component(EXAMPLE_NAME ${EXAMPLE_SOURCE} NAME_WE)
    
    # Add executable
    add_executable(${EXAMPLE_NAME} ${EXAMPLE_SOURCE})
    
    # Set properties
    set_target_properties(${EXAMPLE_NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    
    # Add to install targets
    install(TARGETS ${EXAMPLE_NAME} DESTINATION bin)
endforeach()

# Print configuration info
message(STATUS "CUDA Toolkit: ${CUDA_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

# Custom target to list all examples
add_custom_target(list_examples
    COMMAND ${CMAKE_COMMAND} -E echo "Available examples:"
    COMMAND ${CMAKE_COMMAND} -E echo ""
    VERBATIM
)

foreach(EXAMPLE_SOURCE ${EXAMPLE_SOURCES})
    get_filename_component(EXAMPLE_NAME ${EXAMPLE_SOURCE} NAME_WE)
    add_custom_command(TARGET list_examples
        COMMAND ${CMAKE_COMMAND} -E echo "  - ${EXAMPLE_NAME}"
        VERBATIM
    )
endforeach()
