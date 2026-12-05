add_subdirectory(kraftwerk-opt)
if(KRAFTWERK_HAVE_UNICORN) # checks flag semantics against Unicorn
  add_subdirectory(kraftwerk-flagcheck)
endif()
add_subdirectory(kraftwerk-lift)
if(KRAFTWERK_HAVE_UNICORN AND NOT WIN32) # fork-based, runs Unicorn
  add_subdirectory(kraftwerk-difftest)
endif()
add_subdirectory(kraftwerk-server)
add_subdirectory(kraftwerk-dex)
add_subdirectory(kraftwerk-js)
add_subdirectory(kraftwerk-wasm)
