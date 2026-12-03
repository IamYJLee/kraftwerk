add_mlir_dialect_library(KraftwerkJSDialect
  JSDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/Dialect/JS

  DEPENDS
  MLIRJSOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  KraftwerkJS
  )
