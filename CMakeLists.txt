cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(cifar_resnet_activations)

find_package(Torch REQUIRED)

add_executable(cifar_resnet_activations main.cpp)
target_link_libraries(cifar_resnet_activations "${TORCH_LIBRARIES}")
set_property(TARGET cifar_resnet_activations PROPERTY CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")