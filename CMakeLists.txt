cmake_minimum_required(VERSION 4.1)

project(libllm VERSION 0.2.0 LANGUAGES C CXX)

option(LLM_BUILD_TESTS "Build libllm tests" ON)
option(LLM_BUILD_EXAMPLES "Build libllm examples" ON)
option(LLM_BUILD_E2E "Build real API end-to-end tests" ON)
option(LLM_BUILD_ASAN "Build with AddressSanitizer/UBSan" OFF)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
  message(FATAL_ERROR "libllm requires GCC 16+ for C++26")
endif()

find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
find_package(ZLIB QUIET)
find_package(nlohmann_json QUIET)

include(FetchContent)

if(NOT nlohmann_json_FOUND)
  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

set(BOOST_VERSION "1.92.0" CACHE STRING "Boost version to fetch")
FetchContent_Declare(boost
  URL https://github.com/boostorg/boost/releases/download/boost-${BOOST_VERSION}/boost-${BOOST_VERSION}-cmake.tar.xz
  URL_HASH SHA256=9bed76128d4e46755dbe818487788c6fceb6f72b378f4daa49b7e1e600d9088d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  EXCLUDE_FROM_ALL
  SYSTEM)
# Switches of the dependencies' own CMake files. They are plain variables on purpose: they apply
# to the dependency subdirectories only and neither show up in, nor override anything in, the
# cache of a project that adds libllm.
set(BOOST_INCLUDE_LIBRARIES "asio;beast")
set(BOOST_ENABLE_CMAKE ON)
set(BOOST_INSTALL OFF)
set(BUILD_TESTING OFF)
FetchContent_MakeAvailable(boost)

find_package(yyjson QUIET)
if(NOT yyjson_FOUND)
  if(DEFINED FETCHCONTENT_SOURCE_DIR_YYJSON AND NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_YYJSON}/src/yyjson.c")
    unset(FETCHCONTENT_SOURCE_DIR_YYJSON CACHE)
  endif()
  FetchContent_Declare(yyjson
    URL https://github.com/ibireme/yyjson/archive/refs/tags/0.12.0.tar.gz
    URL_HASH SHA256=b16246f617b2a136c78d73e5e2647c6f1de1313e46678062985bdcf1f40bb75d
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    EXCLUDE_FROM_ALL
    SYSTEM)
  set(YYJSON_BUILD_TESTS OFF)
  set(YYJSON_INSTALL OFF)
  FetchContent_MakeAvailable(yyjson)
endif()

if(yyjson_FOUND)
  if(TARGET yyjson::yyjson)
    set(LLM_YYJSON_TARGET yyjson::yyjson)
  elseif(TARGET yyjson)
    set(LLM_YYJSON_TARGET yyjson)
  endif()
else()
  FetchContent_GetProperties(yyjson)
  add_library(llm_yyjson OBJECT ${yyjson_SOURCE_DIR}/src/yyjson.c)
  target_include_directories(llm_yyjson PRIVATE ${yyjson_SOURCE_DIR}/src)
  set_target_properties(llm_yyjson PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(LLM_BUILD_ASAN)
    target_compile_options(llm_yyjson PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  endif()
  set(LLM_YYJSON_INCLUDE ${yyjson_SOURCE_DIR}/src)
endif()

set(LLM_SOURCES
  src/error.cpp
  src/json.cpp
  src/schema.cpp
  src/endpoint.cpp
  src/types.cpp
  src/stream.cpp
  src/client.cpp
  src/conversation.cpp
  src/tools.cpp
  src/transport_beast.cpp
  src/detail/yyjson_codec.cpp
  src/detail/base64.cpp
  src/detail/url.cpp
  src/detail/zlib_codec.cpp
  src/detail/sse_parser.cpp
  src/detail/connection_pool.cpp
  src/detail/http_error.cpp
  src/detail/defaults_merge.cpp
  src/detail/protocol_common.cpp
  src/detail/pipeline.cpp
  src/protocol/openai_chat.cpp
  src/protocol/openai_responses.cpp
  src/protocol/anthropic.cpp
  src/protocol/gemini.cpp)

add_library(llm ${LLM_SOURCES})
add_library(llm::llm ALIAS llm)

target_include_directories(llm
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(DEFINED LLM_YYJSON_INCLUDE)
  target_include_directories(llm SYSTEM PRIVATE ${LLM_YYJSON_INCLUDE})
endif()

target_link_libraries(llm
  PUBLIC Boost::asio nlohmann_json::nlohmann_json
  PRIVATE Boost::beast OpenSSL::SSL OpenSSL::Crypto Threads::Threads)

if(NOT yyjson_FOUND)
  target_sources(llm PRIVATE $<TARGET_OBJECTS:llm_yyjson>)
elseif(LLM_YYJSON_TARGET)
  target_link_libraries(llm PRIVATE ${LLM_YYJSON_TARGET})
endif()

if(ZLIB_FOUND)
  target_link_libraries(llm PRIVATE ZLIB::ZLIB)
  target_compile_definitions(llm PRIVATE LLM_HAS_ZLIB=1)
  set(LLM_CONFIG_HAS_ZLIB 1)
else()
  target_compile_definitions(llm PRIVATE LLM_HAS_ZLIB=0)
  set(LLM_CONFIG_HAS_ZLIB 0)
endif()
set(LLM_CONFIG_SYSTEM_YYJSON ${yyjson_FOUND})

target_compile_options(llm PRIVATE
  -Wall
  -Wextra
  -Wpedantic
  -Wconversion
  -Wshadow
  -Wno-missing-field-initializers
  -Wno-deprecated-declarations)

if(LLM_BUILD_ASAN)
  target_compile_options(llm PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(llm PUBLIC -fsanitize=address,undefined)
endif()

if(LLM_BUILD_EXAMPLES)
  add_executable(llm_unified_example examples/unified_basic.cpp)
  target_link_libraries(llm_unified_example PRIVATE llm::llm)
  target_compile_options(llm_unified_example PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    -Wno-missing-field-initializers -Wno-deprecated-declarations)

  add_executable(llm_native_example examples/native_protocols.cpp)
  target_link_libraries(llm_native_example PRIVATE llm::llm)
  target_compile_options(llm_native_example PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    -Wno-missing-field-initializers -Wno-deprecated-declarations)
endif()

if(LLM_BUILD_TESTS)
  enable_testing()
  add_executable(llm_tests
    tests/main.cpp
    tests/fake_transport.cpp
    tests/test_core.cpp
    tests/test_openai_chat.cpp
    tests/test_openai_responses.cpp
    tests/test_anthropic.cpp
    tests/test_gemini.cpp
    tests/test_transport_pool.cpp
    tests/test_threading.cpp
    tests/test_stream_parity.cpp)
  target_link_libraries(llm_tests PRIVATE llm::llm)
  target_include_directories(llm_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  if(DEFINED LLM_YYJSON_INCLUDE)
    target_include_directories(llm_tests SYSTEM PRIVATE ${LLM_YYJSON_INCLUDE})
  endif()
  if(ZLIB_FOUND)
    target_link_libraries(llm_tests PRIVATE ZLIB::ZLIB)
  endif()
  target_compile_options(llm_tests PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    -Wno-missing-field-initializers -Wno-deprecated-declarations)
  add_test(NAME llm_tests COMMAND llm_tests)
endif()

if(LLM_BUILD_E2E)
  add_executable(e2e_openrouter tests/e2e_openrouter.cpp)
  target_link_libraries(e2e_openrouter PRIVATE llm::llm)
  target_compile_options(e2e_openrouter PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    -Wno-missing-field-initializers -Wno-deprecated-declarations)
endif()

include(GNUInstallDirs)
install(TARGETS llm
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/llm DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(DEFINED nlohmann_json_SOURCE_DIR)
  install(DIRECTORY ${nlohmann_json_SOURCE_DIR}/include/nlohmann
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/llmConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/llmConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/llm)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/llmConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/llmConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/llmConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/llm)
