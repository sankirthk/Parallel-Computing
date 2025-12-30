cmake_minimum_required(VERSION 3.20)

project(HDR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

# Only enable CUDA on supported platforms
if (WIN32)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_executable(HDR hdr.cu)
else()
    # macOS / Linux without CUDA: dummy C++ target for editing
    add_executable(HDR hdr_stub.cpp
            hdr_stub.cpp)
endif()

target_link_libraries(HDR PRIVATE ${OpenCV_LIBS})