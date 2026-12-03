add_mlir_library(KraftwerkMBA
  ProveCondition.cpp
  SimplifyMBA.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  SiMBA::Core
  )
# The pre-trained proof cache in the source tree (data/proofs-v1.tsv), used
# when no installed share/kraftwerk/proofs-v1.tsv is next to the executable.
target_compile_definitions(obj.KraftwerkMBA PRIVATE
  KRAFTWERK_DATA_DIR="${KRAFTWERK_SOURCE_DIR}/data")
