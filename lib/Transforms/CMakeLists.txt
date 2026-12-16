add_mlir_library(VishapTransforms
  AddProbeCalls.cpp
  AnnotateDistributions.cpp
  InsertQDQ.cpp
  SequentializeNestedParallelLoops.cpp

  DEPENDS
  VishapTransformsPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRQuantDialect
  MLIRQuantUtils
  MLIRSCFDialect
  MLIRSCFTransforms
  VishapAnalysis
  )
