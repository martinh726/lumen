add_executable(lumen_tests
  test_loader.cpp
  test_ops.cpp
)
target_link_libraries(lumen_tests PRIVATE lumen_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(lumen_tests WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
