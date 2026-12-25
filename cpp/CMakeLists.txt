cmake_minimum_required(VERSION 3.16)
project(erfnet_lane LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Directory of the ONNX Runtime release")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui calib3d)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS ${ONNXRUNTIME_ROOT}/include REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib REQUIRED)

add_library(erfnet_lane STATIC src/camera.cpp src/lane_detector.cpp src/lane_fit.cpp src/marking.cpp)
target_include_directories(erfnet_lane PUBLIC include ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(erfnet_lane PUBLIC ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY})
target_compile_options(erfnet_lane PRIVATE -Wall -Wextra)

add_executable(lane_demo src/main.cpp)
target_link_libraries(lane_demo PRIVATE erfnet_lane)
target_compile_options(lane_demo PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_lane_fit tests/test_lane_fit.cpp)
target_link_libraries(test_lane_fit PRIVATE erfnet_lane)
add_test(NAME lane_fit COMMAND test_lane_fit)

add_executable(test_marking tests/test_marking.cpp)
target_link_libraries(test_marking PRIVATE erfnet_lane)
add_test(NAME marking COMMAND test_marking ${CMAKE_CURRENT_SOURCE_DIR}/camera_example.cfg)
