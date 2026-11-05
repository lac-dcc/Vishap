#!/bin/bash

######################### Config #########################

set -e
source "$(dirname "${BASH_SOURCE[0]}")/env_check.sh"

root_dir="$(dirname $(dirname "${BASH_SOURCE[0]}"))"

######################### Arg parsing #########################

# Default values
input_dir=""

# Usage function
usage() {
  cat <<EOF
Usage: $(basename "$0") -d <input-dir> [OPTIONS]

Required arguments:
  -d, --input-dir <dir>       Directory containing input ONNX files

Optional arguments:
  -l, --lambda <int>          Lambda parameter for the quantization script (default: 5).
  -s, --seed   <int>          RNG seed for quantization (default: 42)
  -h, --help                  Display this help message
EOF
  exit "${1:-0}"
}

echo_cmd() {
  echo "$@"
  "$@"
}

lambda=5
seed=42

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--input-dir)
      input_dir="$2"
      shift 2
      ;;
    -l|--lambda)
      lambda="$2"
      shift 2
      ;;
    -s|--seed)
      seed="$2"
      shift 2
      ;;
    -h|--help)
      usage 0
      ;;
    *)
      echo "Error: Unknown option $1" >&2
      usage 1
      ;;
  esac
done

# Validate required arguments
if [[ -z "$input_dir" ]]; then
  echo "Error: --input-dir is required" >&2
  usage 1
fi

if [[ ! -d "$input_dir" ]]; then
  echo "Error: ONNX models directory does not exist: $input_dir" >&2
  exit 1
fi

out_dir="$root_dir/tmp/quant_experiments/"
mkdir -p $out_dir

# Disjoint ImageNet-V2 subsets: calib for quantization, val for compare only.
calib_dir="$root_dir/tmp/val200/split0"
val_dir="$root_dir/tmp/val200/split1"
if [[ ! -d "$calib_dir" ]]; then
  echo "Error: calibration directory does not exist: $calib_dir" >&2
  exit 1
fi
if [[ ! -d "$val_dir" ]]; then
  echo "Error: validation directory does not exist: $val_dir" >&2
  exit 1
fi
# Single calib image for vishap / mixed (must not appear in val_dir).
# mixed_agg, vishap_agg, and calibration use the full calib_dir.
input_image=$(find "$calib_dir" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort | head -1)
if [[ -z "$input_image" ]]; then
  echo "Error: no images found under $calib_dir" >&2
  exit 1
fi
num_images=$(find "$calib_dir" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
echo "Using calibration image (vishap/mixed): $input_image"
echo "Using calibration set (vishap_agg/mixed_agg/calibration): $calib_dir ($num_images images)"
echo "Using validation set for compare: $val_dir"

quantize_script="$root_dir/scripts/ort_quantize.py"

# Each entry: label|extra ort_quantize.py args (after model path)
# label is used for output filenames, compare --type, and section banners.
quant_methods=(
  "vishap|--method vishap --input-file ${input_image} --seed ${seed}"
  "vishap_agg|--method vishap --input-dir ${calib_dir} --num-inputs ${num_images} --seed ${seed}"
  "vishap_p50|--method vishap --input-dir ${calib_dir} --num-inputs ${num_images} --seed ${seed} --range-mode percentile --range-percentile 50"
  "vishap_p100|--method vishap --input-dir ${calib_dir} --num-inputs ${num_images} --seed ${seed} --range-mode percentile --range-percentile 100"
  "mixed_0.25|--method mixed --input-file ${input_image} --preload-ratio 0.25 --seed ${seed}"
  "mixed_0.50|--method mixed --input-file ${input_image} --preload-ratio 0.5 --seed ${seed}"
  "mixed_0.75|--method mixed --input-file ${input_image} --preload-ratio 0.75 --seed ${seed}"
  "mixed_agg_0.25|--method mixed --input-dir ${calib_dir} --num-inputs ${num_images} --preload-ratio 0.25 --seed ${seed}"
  "mixed_agg_0.50|--method mixed --input-dir ${calib_dir} --num-inputs ${num_images} --preload-ratio 0.5 --seed ${seed}"
  "mixed_agg_0.75|--method mixed --input-dir ${calib_dir} --num-inputs ${num_images} --preload-ratio 0.75 --seed ${seed}"
  "mixed_agg_depth_1|--method mixed --lambda $lambda --input-dir ${calib_dir} --num-inputs ${num_images} --static-depth 1 --seed ${seed}"
  "mixed_agg_depth_3|--method mixed --lambda $lambda --input-dir ${calib_dir} --num-inputs ${num_images} --static-depth 3 --seed ${seed}"
  "mixed_agg_depth_5|--method mixed --lambda $lambda --input-dir ${calib_dir} --num-inputs ${num_images} --static-depth 5 --seed ${seed}"
  "mixed_agg_depth_13|--method mixed --lambda $lambda --input-dir ${calib_dir} --num-inputs ${num_images} --static-depth 13 --seed ${seed}"
  "calibration|--method calibration --input-dir ${calib_dir} --seed ${seed}"
  "random|--method random --seed ${seed}"
)
date_string=$(date +%Y%m%d%H%M%S)

######################### Run experiment #########################
for method_spec in "${quant_methods[@]}"; do
  IFS='|' read -r label quant_args <<< "$method_spec"
  echo
  echo "*********************************************************************************"
  echo "Quantize models with ${label}"
  echo "*********************************************************************************"
  for onnx_file in "$input_dir"/*.onnx; do
    if [[ -f "$onnx_file" ]]; then
      echo "*************************$onnx_file*************************"
      filename=$(basename "${onnx_file%.*}")
      out_file="$out_dir/${filename}_${label}.onnx"
      echo_cmd python $quantize_script "$onnx_file" --output-model "$out_file" $quant_args --perf-out "perf_info_${date_string}_lambda${lambda}.csv" --lambda $lambda
    fi
  done
done


compare_script="$root_dir/scripts/compare_models.py"
echo
echo "*********************************************************************************"
echo "Compare quantized models with float"
echo "*********************************************************************************"
for onnx_file in "$input_dir"/*.onnx; do
  if [[ -f "$onnx_file" ]]; then
    echo "*************************$onnx_file*************************"
    filename=$(basename "${onnx_file%.*}")
    for method_spec in "${quant_methods[@]}"; do
      IFS='|' read -r label _ <<< "$method_spec"
      quant_file="$out_dir/${filename}_${label}.onnx"
      echo_cmd python $compare_script "$onnx_file" "$quant_file" --type "$label" --input "$val_dir" -o "quant_results_${date_string}_lambda${lambda}.csv"
    done
    echo
  fi
done
