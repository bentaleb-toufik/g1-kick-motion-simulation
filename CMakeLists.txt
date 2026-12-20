cmake_minimum_required(VERSION 3.16)
project(g1_kick_motion_sim LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(tsid REQUIRED)

# MuJoCo: set MUJOCO_ROOT to the MuJoCo install dir
if(NOT DEFINED MUJOCO_ROOT)
  set(MUJOCO_ROOT "$ENV{HOME}/mujoco-3.16.0" CACHE PATH "MuJoCo root")
endif()
find_library(MUJOCO_LIBRARY mujoco HINTS "${MUJOCO_ROOT}/lib" "${MUJOCO_ROOT}/bin" REQUIRED)
find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h HINTS "${MUJOCO_ROOT}/include" REQUIRED)

find_package(OpenGL QUIET)
find_package(glfw3 QUIET)

add_library(tsid_wbc STATIC src/wbc/tsid_wbc.cpp)
target_include_directories(tsid_wbc PUBLIC include)
target_link_libraries(tsid_wbc PUBLIC pinocchio::pinocchio tsid::tsid Eigen3::Eigen)
target_compile_options(tsid_wbc PRIVATE -Wall -Wextra -O2)

add_executable(g1_kick_motion apps/g1_kick_motion.cpp)
target_include_directories(g1_kick_motion PRIVATE ${MUJOCO_INCLUDE_DIR})
target_link_libraries(g1_kick_motion PRIVATE tsid_wbc ${MUJOCO_LIBRARY})
target_compile_options(g1_kick_motion PRIVATE -Wall -Wextra -O2)

if(glfw3_FOUND)
  target_compile_definitions(g1_kick_motion PRIVATE RP1_HAS_GLFW_VIEWER=1)
  target_link_libraries(g1_kick_motion PRIVATE glfw)
endif()
