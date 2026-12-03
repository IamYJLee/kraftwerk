configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(KRAFTWERK_TEST_DEPENDS kraftwerk-opt kraftwerk-lift kraftwerk-server kraftwerk-dex kraftwerk-js)
if(KRAFTWERK_HAVE_UNICORN)
  list(APPEND KRAFTWERK_TEST_DEPENDS kraftwerk-flagcheck)
  if(NOT WIN32)
    list(APPEND KRAFTWERK_TEST_DEPENDS kraftwerk-difftest)
  endif()
endif()

add_lit_testsuite(check-kraftwerk "Running the Kraftwerk regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${KRAFTWERK_TEST_DEPENDS}
)
