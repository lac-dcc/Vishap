// RUN: vishap-opt --insert-qdq %s | FileCheck %s

// Bias + ReLU + reduce: covers argument, constant, op with region and return.
// No op changes (not even the function signature); values between ops are quantized.

// CHECK-LABEL: func.func @main
// CHECK-SAME:    (%[[ARG:.*]]: tensor<4xf32>) -> tensor<f32>
//
// Argument: Q at the start of the function
// CHECK:         %[[ARG_Q:.*]] = stablehlo.uniform_quantize %[[ARG]] : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f32, 1.000000e+00>>
//
// Constant: stored as i8 with the quantized type, no Q in the IR
// CHECK:         %[[C:.*]] = stablehlo.constant{{.*}}dense<[1, -2, 3, -4]> : tensor<4xi8>{{.*}}tensor<4x!quant.uniform<i8:f32, 1.000000e+00>>
// CHECK-NOT:     stablehlo.uniform_quantize %[[C]]
//
// add: DQ on inputs, op unchanged, Q on output
// CHECK:         %[[ARG_DQ:.*]] = stablehlo.uniform_dequantize %[[ARG_Q]] : (tensor<4x!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<4xf32>
// CHECK:         %[[C_DQ:.*]] = stablehlo.uniform_dequantize %[[C]] : (tensor<4x!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<4xf32>
// CHECK:         %[[ADD:.*]] = stablehlo.add %[[ARG_DQ]], %[[C_DQ]] : tensor<4xf32>
// CHECK:         %[[ADD_Q:.*]] = stablehlo.uniform_quantize %[[ADD]] : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f32, 1.000000e+00>>
//
// maximum
// CHECK:         %[[ADD_DQ:.*]] = stablehlo.uniform_dequantize %[[ADD_Q]]
// CHECK:         %[[MAX:.*]] = stablehlo.maximum %[[ADD_DQ]], %{{.*}} : tensor<4xf32>
// CHECK:         %[[MAX_Q:.*]] = stablehlo.uniform_quantize %[[MAX]]
//
// reduce: the region body stays in f32
// CHECK:         %[[MAX_DQ:.*]] = stablehlo.uniform_dequantize %[[MAX_Q]]
// CHECK:         %[[RED:.*]] = stablehlo.reduce(%[[MAX_DQ]] init: %{{.*}}) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
// CHECK:         %[[RED_Q:.*]] = stablehlo.uniform_quantize %[[RED]] : (tensor<f32>) -> tensor<!quant.uniform<i8:f32, 1.000000e+00>>
//
// return: DQ on its input; the function output stays float
// CHECK:         %[[RED_DQ:.*]] = stablehlo.uniform_dequantize %[[RED_Q]] : (tensor<!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<f32>
// CHECK:         return %[[RED_DQ]] : tensor<f32>

func.func @main(%x: tensor<4xf32>) -> tensor<f32> {
  %c = stablehlo.constant dense<[1.0, -2.0, 3.0, -4.0]> : tensor<4xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<4xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = stablehlo.add %x, %c : tensor<4xf32>
  %1 = stablehlo.maximum %0, %zero : tensor<4xf32>
  %2 = stablehlo.reduce(%1 init: %init) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
  return %2 : tensor<f32>
}

// Only f32 is quantized: the f64 argument gets no Q/DQ and goes straight
// into the convert; the f32 result of the convert is quantized.

// CHECK-LABEL: func.func @f64_not_quantized
// CHECK-SAME:    (%[[X:.*]]: tensor<1xf64>) -> tensor<1xf32>
// CHECK-NOT:     !quant.uniform<i8:f64
// CHECK:         %[[CVT:.*]] = stablehlo.convert %[[X]] : (tensor<1xf64>) -> tensor<1xf32>
// CHECK:         %[[CVT_Q:.*]] = stablehlo.uniform_quantize %[[CVT]] : (tensor<1xf32>) -> tensor<1x!quant.uniform<i8:f32, 1.000000e+00>>
// CHECK:         %[[CVT_DQ:.*]] = stablehlo.uniform_dequantize %[[CVT_Q]]
// CHECK:         return %[[CVT_DQ]] : tensor<1xf32>

func.func @f64_not_quantized(%x: tensor<1xf64>) -> tensor<1xf32> {
  %0 = stablehlo.convert %x : (tensor<1xf64>) -> tensor<1xf32>
  return %0 : tensor<1xf32>
}
