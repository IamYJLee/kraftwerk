add_llvm_executable(kraftwerk-server kraftwerk-server.cpp)
llvm_update_compile_flags(kraftwerk-server)
# cpp-httplib needs exceptions and threads.
if(MSVC)
  target_compile_options(kraftwerk-server PRIVATE /EHsc)
else()
  target_compile_options(kraftwerk-server PRIVATE -fexceptions)
endif()
target_include_directories(kraftwerk-server PRIVATE
  ${KRAFTWERK_SOURCE_DIR}/third_party/httplib)
target_compile_definitions(kraftwerk-server PRIVATE
  KRAFTWERK_WEB_DIST="${KRAFTWERK_SOURCE_DIR}/web/dist")
find_package(Threads REQUIRED)
target_link_libraries(kraftwerk-server PRIVATE
  KraftwerkService
  Threads::Threads
  )
