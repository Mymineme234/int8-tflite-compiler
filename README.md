# Integer Model Compiler with Apache TVM

An experimental compiler pipeline for an existing full-integer YOLOv8n object detector, built on Apache TVM v0.19.0. The objective is to understand and optimize the complete compilation workflow, from TFLite import to executable GPU machine code, while preserving the model architecture, weights and detection accuracy.

The project extends TVM through its Python APIs rather than modifying the TVM source tree. It implements selected graph rewrites, integer operator lowering, convolution schedules and hardware instruction mapping. TVM, the CUDA toolchain and TVM Graph Executor provide the underlying compilation and execution infrastructure. No cuDNN, cuBLAS or TensorRT compute backend is used.

## 1. Experimental setup

| Item | Configuration |
| --- | --- |
| Compiler | Apache TVM v0.19.0, Relay/QNN, TE and TensorIR (TIR) |
| Toolchain | LLVM 15, CUDA Toolkit 12.4 |
| Target | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), compute capability 8.6 (`sm_86`) |
| Model | Pruned YOLOv8n, full-integer TFLite, head/person detection |
| Input | INT8 `[1, 640, 640, 3]`, NHWC, batch size 1 |
| Outputs | INT8 `[1, 2, 8400]` class logits and `[1, 64, 8400]` box distribution logits (DFL) |
| Workload | 258 TFLite operators, including 63 convolutions; 3.332 GMAC of convolution per image |
| Evaluation | Fixed 200-image subset of the cleaned CrowdHuman validation set, seed 42 |

The model is supplied as `models/yolov8n_full_integer_quant.tflite` (2,001,896 bytes). Its expected SHA-256 is `c4626ef87ccc24d1776d9f97ad61adac9708b312d17664748a59fa53d1ab8418`.

The integer-only requirement applies to the compiled model on the device: INT8 tensors and INT32 arithmetic, with UINT32 for bit operations and ordinary control/address types permitted. Host-side image preprocessing, output dequantization, DFL decoding and non-maximum suppression (NMS) are outside this requirement.

## 2. Compiler workflow

```mermaid
flowchart TD
    A[Full INT8 TFLite] --> B[Frontend: Relay QNN]
    B --> C[Graph optimization: Relay]
    C --> D[Operator lowering: TE and TIR]
    D --> E[Scheduling and kernel fusion]
    E --> F[CUDA code generation and instruction mapping]
    F --> G[Compiled library, parameters and execution graph]
    G --> H[Graph Executor: numerical validation and benchmarking]
```

The numbered scripts under `pipeline/` follow this workflow. Each stage produces intermediate representations, experimental reports or executable artifacts. The experimental scripts are not all mandatory transformations: some compare alternatives that were subsequently rejected. Later integration scripts rebuild the selected policies from the verified Relay representation instead of blindly chaining every experimental rewrite.

### 01 — Environment and model inspection

Verify CUDA execution with a small INT8 multiply kernel, then inspect the TFLite FlatBuffer, tensor types, quantization parameters and operator inventory. The source model contains no floating-point operator tensors or custom operators. The initial audit is recorded in `01_environment.json` and `01_tflite_audit.json` when generated.

### 02 — Frontend and numerical validation

| Script in `pipeline/` | Purpose |
| --- | --- |
| `02a_import_relay.py` | Import TFLite using TVM's frontend; trace operator conversion and save typed Relay IR and parameters. |
| `02b_verify_relay.py` | Compare TFLite and TVM on synthetic inputs using the LLVM CPU target. |
| `02c_localize_parity_v2.py` | Locate numerical differences by comparing individual operators and cumulative intermediate outputs. Protect reference tensors from in-place buffer reuse. |
| `02d_verify_rounding.py` | Investigate rounding rules and intermediate computation types. |
| `02f_localize_custom.py`, `02f_verify_custom.py` | Test alternative fixed-point arithmetic for quantized multiplication and requantization. |
| `02g_localize_hybrid.py`, `02g_verify_hybrid.py`, `02g_probe_conv.py` | Investigate hybrid arithmetic and isolate convolution accumulation from requantization. |
| `02h_verify_real_images.py` | Compare detection accuracy on real images; provide shared preprocessing, decoding and COCO evaluation helpers. |

The optional `custom_compiler/quantization/tflite_fixed_point*.py` modules implement the experimental Relay arithmetic rewrites used by the frontend diagnostics. They are **not** part of the selected final compiler path. The stock TVM frontend is retained because its small rounding differences from TFLite do not degrade aggregate detection accuracy on the evaluation subset. Subsequent optimizations are required to preserve the selected TVM reference exactly.

### 03 — Graph optimization

| Script | Purpose and decision |
| --- | --- |
| `03a_graph_passes.py` | Instrument Relay passes and record the IR before/after transformations; generate the fixed evaluation image manifest. |
| `03b_simplification.py` | Compare pass order and removal of redundant expressions, constants and casts. Retain the default simplification pipeline. |
| `03c_layout_transform.py` | Compare NHWC/HWIO against NCHW/OIHW on CUDA. Retain NHWC/HWIO to avoid unnecessary layout conversions. |
| `03d_operator_fusion.py` | Vary the maximum number of graph nodes permitted in a fusion group (`relay.FuseOps.max_depth`: 8, 16, 32 and default). Retain TVM's default grouping. Export lowered IR and generated CUDA source. |
| `03e_silu_lut.py` | Replace each of the 57 quantized SiLU patterns with an exact 256-entry INT8 lookup table. Generate each table by evaluating the original TVM expression for all possible INT8 inputs. |
| `03f_graph_validation.py` | Validate and package the selected graph, checking numerical equivalence, artifact integrity and remaining device arithmetic. |

The lookup-table rewrite replaces dequantization, sigmoid, quantization and quantized multiplication with an integer table lookup. It preserves the TVM reference outputs while removing floating-point activation computation. A Relay fusion group is a compiler-level grouping of operators, not necessarily a single CUDA kernel.

### 04 — Integer operator lowering

| Script | Purpose |
| --- | --- |
| `04a_integer_resize_lowering.py` | Register a custom strategy for 2x nearest-neighbor resize using integer indexing; remove the remaining floating-point resize expressions. |
| `04b_integer_requant_lowering.py` | Override CUDA lowering of `q_multiply_shift` and its per-axis variant using two 32-bit words, high/low multiplication, carry propagation and shifts instead of INT64 arithmetic. |
| `04c_integer_conv_lowering.py` | Implement direct NHWC/HWIO INT8 convolution with INT32 accumulation in TE. Validate all 63 convolution occurrences and 44 distinct convolution configurations against stock TVM and independent numerical checks. |
| `04d_lowering_integration.py` | Register the convolution strategy and integrate it with the integer resize and requantization implementations. Use a simple one-output-per-thread schedule as the starting point for optimization. |
| `04e_lowering_validation.py` | Verify full-model equivalence, inspect device TIR data types, reload the executable and export convolution IR for schedule experiments. |

These extensions use TVM operator strategies and intrinsic-lowering registration. The existing QNN zero-point correction, bias and requantization semantics are preserved; no model weights are retrained or replaced.

### 05 — Scheduling and performance optimization

| Script | Purpose and decision |
| --- | --- |
| `05a_schedule_audit.py` | Profile execution groups and isolated convolutions; identify expensive configurations and inspect thread bindings, memory scopes and synchronization. |
| `05b_loop_transform.py` | Explore loop splitting, reordering, fusion, unrolling and CUDA thread binding with `tir.Schedule`. Loop changes alone give little improvement. |
| `05c_memory_optimization.py` | Explore local/shared-memory caching, cooperative loading and register tiling. Computing multiple outputs per thread is particularly effective. |
| `05d1_tensorization.py` | Compare explicit DP4A calls with TensorIR tensorization attempts. Packing operands inside the reduction provides limited benefit; the full-convolution tensorization attempts fail schedule matching. |
| `05d2_kernel_fusion.py` | Fuse convolution with compatible following operations using TE scheduling and thread-local accumulation, avoiding intermediate INT32 tensor materialization. |
| `05e_schedule_search_integration.py` | Port the useful scheduling ideas into the full-model TE strategy; profile candidates and select thread counts and outputs per thread separately for each convolution configuration. |
| `05f_schedule_validation.py` | Verify and package the selected per-configuration schedule, including exact output comparison, device type checks and synchronized benchmarking. |

A convolution configuration (called `geometry` in the code) is identified by its input, weight and output shapes, strides, padding, dilation and groups. Multiple convolution occurrences can share one configuration. The search covers 44 configurations in the full network, with isolated experiments focused on 12 high-priority configurations. Failed candidates are excluded from selection.

### 06 — Code generation and hardware instruction mapping

| Script | Purpose |
| --- | --- |
| `06a_codegen_audit.py` | Extract the actual CUDA payload from the compiled library, disassemble it with `cuobjdump`, and inspect SASS machine instructions and resource usage. Reconstructed PTX is kept separate from evidence extracted from the original binary. |
| `06b_instruction_mapping_validation.py` | Register and verify a four-element dot-product Tensor Intrinsic using `tir.Schedule.tensorize()`. Test separate operand-packing stages for selected convolutions, compare complete executables, and package the verified winner. |

The machine-code audit shows that the CUDA compiler already emits signed INT8 dot-product instructions (`IDP.4A.S8.S8`) for many convolutions. The final optimization therefore focuses on data organization: pack four INT8 values into a 32-bit word outside the accumulation loop and reuse the packed operands with `__dp4a`. Both input and weight packing are performed at runtime and their cost is included in the benchmark. The selected policy, `pack_xw`, applies this optimization to eight convolution occurrences (five configurations, 31.82% of convolution MACs).

The successful `tensorize()` test is a separate dot-product microbenchmark, not tensorization of the entire convolution network. The final model uses explicit DP4A calls. Tensor Core MMA and custom runtime development are outside the project scope.

## 3. Reading and verifying the implementation

Start with these functions rather than reading every script from top to bottom:

| Concern | Entry points |
| --- | --- |
| Model import and pass tracing | `02a_import_relay.py`: `main()`; `03a_graph_passes.py`: `Trace`, `build()` |
| Graph rewrite and artifact export | `03e_silu_lut.py`: `match_silu()`, `create_tables()`, `RewriteSiLU`, `build()`, `device_audit()` |
| Custom operator lowering | `04a_integer_resize_lowering.py`: `install_strategy()`; `04b_integer_requant_lowering.py`: `word_expr()`, `install_intrinsics()`; `04c_integer_conv_lowering.py`: `make_compute()` |
| Integration and scheduling | `04d_lowering_integration.py`: `install_conv_strategy()`; `05b_loop_transform.py`: `make_schedule()`; `05c_memory_optimization.py`: `memory_schedule()`; `05d2_kernel_fusion.py`: `install_fusion_strategy()`; `05e_schedule_search_integration.py`: `install_strategy()`, `mixed_plan()` |
| Machine code and instruction mapping | `06a_codegen_audit.py`: `extract()`, `inspect_binary()`; `06b_instruction_mapping_validation.py`: `packed_compute()`, `micro_test()`, `install_strategy()` |
| Numerical verification | `02h_verify_real_images.py`: `decode()`, `eval_coco()`; `03e_silu_lut.py`: `evaluate()`, `load_artifact()`; `04e_lowering_validation.py`: `compare()`, `benchmark_sync()` |

Validation is performed at several levels: operator-level tests against TVM and NumPy, raw-output equality on synthetic and real inputs, COCO detection metrics, TIR data-type inspection, and final machine-code inspection. Model, artifact and upstream report hashes are checked throughout the integration stages. Static instruction counts describe generated code, not dynamic execution counts or measured memory traffic.

## 4. Running the pipeline

Use a Linux/WSL2 environment with a working CUDA-enabled TVM v0.19.0 build (`USE_CUDA=ON`, LLVM enabled), CUDA 12.4 tools (`nvcc`, `cuobjdump`, `ptxas`) and Python dependencies `numpy`, `tflite`, `tflite-runtime`, `opencv-python` and `pycocotools`. Activate the environment so the TVM Python package and native libraries are discoverable. The original workspace uses `activate.sh` for this purpose.

Supply the exact TFLite model and the corresponding validation dataset. Images and YOLO-format label files must have matching relative paths under `images/val` and `labels/val`; class IDs are 0 = head and 1 = person. The scripts are specialized to this model's operator and tensor contracts, not a general-purpose compiler for arbitrary TFLite models.

Run scripts from the repository root. Each accepts `--help`. Keep the output directories and reports from earlier stages intact; later stages verify their contents and may reference their original paths. The revised loop, kernel-fusion and code-audit implementations must be installed under the canonical names `05b_loop_transform.py`, `05d2_kernel_fusion.py` and `06a_codegen_audit.py`, because later scripts import those names directly.

### Main compilation and validation path

The following Bash commands reproduce the selected workflow with the original model and dataset. The frontend diagnostics and graph ablations in the tables above can be run separately; they are not prerequisites for the final artifact. The initial synthetic TFLite-versus-TVM diagnostic may return a numerical review status, which is expected for this model and must be interpreted together with the real-image evaluation.

```bash
# From the repository root, after activating the TVM environment.
export TVM_NUM_THREADS=4
MODEL=models/yolov8n_full_integer_quant.tflite
DATA=/path/to/head_and_person_dataset
R=runs/yolov8n_int8
F="$R/02_frontend"
G="$R/03_graph"
L="$R/04_lowering"
S="$R/05_scheduling"
C="$R/06_codegen"
M="$G/03a_pass_audit/image_manifest.txt"

front=(--model "$MODEL" --frontend-dir "$F")
images=(--images "$DATA/images/val" --labels "$DATA/labels/val" --names head person --limit 200 --seed 42 --conf 0.001 --nms-iou 0.7 --max-det 300 --max-map-drop 0.5)
gpu=(--cuda-target 'cuda -arch=sm_86' --device-id 0)
eval_args=("${front[@]}" "${images[@]}" "${gpu[@]}" --manifest "$M")

python pipeline/02a_import_relay.py --model "$MODEL" --out-dir "$F"
python pipeline/03a_graph_passes.py "${front[@]}" "${images[@]}" --out-dir "$G/03a_pass_audit"
python pipeline/03e_silu_lut.py "${eval_args[@]}" --out-dir "$G/03e_silu_lut"
python pipeline/03f_graph_validation.py "${eval_args[@]}" --step03e-dir "$G/03e_silu_lut" --out-dir "$G/03f_final_graph" --benchmark-repeat 7

python pipeline/04a_integer_resize_lowering.py "${eval_args[@]}" --step03f-dir "$G/03f_final_graph" --out-dir "$L/04a_integer_resize"
python pipeline/04b_integer_requant_lowering.py "${eval_args[@]}" --step04a-dir "$L/04a_integer_resize" --out-dir "$L/04b_integer_requant"
python pipeline/04c_integer_conv_lowering.py "${front[@]}" "${gpu[@]}" --step04b-dir "$L/04b_integer_requant" --out-dir "$L/04c_integer_conv"
python pipeline/04d_lowering_integration.py "${eval_args[@]}" --step04b-dir "$L/04b_integer_requant" --step04c-dir "$L/04c_integer_conv" --out-dir "$L/04d_integration"
python pipeline/04e_lowering_validation.py "${eval_args[@]}" --step04d-dir "$L/04d_integration" --out-dir "$L/04e_final_lowering" --benchmark-number 10 --benchmark-repeat 7

lowering=(--step04e-dir "$L/04e_final_lowering")
python pipeline/05a_schedule_audit.py "${eval_args[@]}" "${lowering[@]}" --out-dir "$S/05a_schedule_audit" --benchmark-number 10 --benchmark-repeat 7
python pipeline/05b_loop_transform.py "${front[@]}" "${gpu[@]}" "${lowering[@]}" --step05a-dir "$S/05a_schedule_audit" --out-dir "$S/05b_loop_transform_v2"
python pipeline/05c_memory_optimization.py "${front[@]}" "${gpu[@]}" "${lowering[@]}" --step05a-dir "$S/05a_schedule_audit" --step05b-dir "$S/05b_loop_transform_v2" --out-dir "$S/05c_memory_optimization"
python pipeline/05d1_tensorization.py "${front[@]}" "${gpu[@]}" "${lowering[@]}" --step05c-dir "$S/05c_memory_optimization" --out-dir "$S/05d1_tensorization" --allow-05c-review
python pipeline/05d2_kernel_fusion.py "${eval_args[@]}" "${lowering[@]}" --step05c-dir "$S/05c_memory_optimization" --out-dir "$S/05d2_kernel_fusion_v2" --allow-05c-review --benchmark-number 10 --benchmark-repeat 7
python pipeline/05e_schedule_search_integration.py "${eval_args[@]}" "${lowering[@]}" --step05c-dir "$S/05c_memory_optimization" --step05d1-dir "$S/05d1_tensorization" --step05d2-dir "$S/05d2_kernel_fusion_v2" --out-dir "$S/05e_schedule_search" --allow-05c-review --allow-05d1-review --try-dp4a28 --benchmark-number 10
python pipeline/05f_schedule_validation.py "${eval_args[@]}" --step05e-dir "$S/05e_schedule_search" --out-dir "$S/05f_final_schedule" --benchmark-number 10 --benchmark-repeat 7

python pipeline/06a_codegen_audit.py --model "$MODEL" --step05f-dir "$S/05f_final_schedule" --out-dir "$C/06a_codegen_audit_v2" --cuda-home /usr/local/cuda-12.4 --reconstruct-ptx
python pipeline/06b_instruction_mapping_validation.py "${eval_args[@]}" --step05f-dir "$S/05f_final_schedule" --step06a-dir "$C/06a_codegen_audit_v2" --out-dir "$C/06b_final_codegen" --cuda-home /usr/local/cuda-12.4
```

Inspect each report before proceeding. The two `--allow-...-review` flags above are specific to the original experiment: one rejected shared-memory schedule in 05c and eleven failed TensorIR block-matching attempts in 05d1. The scripts check these exact exceptions; they do not allow unverified kernels to be selected. Use a fresh output directory for a new final build. A different GPU, model or dataset may require adapting the contracts and rerunning validation; the recorded timings are not portable performance guarantees.

## 5. Generated artifacts

The final output is located at `runs/yolov8n_int8/06_codegen/06b_final_codegen/`:

```text
06b_final_codegen/
├── 06b_report.json              # Complete experiment and validation results
├── selection.json              # Selected executable and summary
├── bundle_hashes.json           # SHA-256 manifest of selected files
└── selected/
    ├── artifact/
    │   ├── model.so             # Compiled host library and CUDA module
    │   ├── model.params         # Compiled parameters and constants
    │   ├── graph.json           # Graph Executor execution plan
    │   ├── input_relay.json     # Relay IR before target lowering
    │   ├── input_relay.txt
    │   ├── device_dtype_audit.json
    │   └── lowered/             # TIR snapshots, CUDA source, lowering report
    ├── machine_code/            # Extracted binary, SASS and resource reports
    ├── schedule_policy.json     # Selected scheduling and packing policies
    ├── evaluation/              # Image manifest, ground truth and detections
    └── evidence/                # Upstream validation reports
```

`model.so`, `model.params` and `graph.json` are the three files required by the existing TVM Graph Executor for inference on a compatible target. The other files support compiler inspection and reproducibility. The preceding stages retain their own reports and executable variants for comparison. Inspect `lowered/lowering_report.json` to locate the final device TIR and generated CUDA source, and the machine-code reports to locate the actual SASS disassembly.

## 6. Experimental results

| Model-level execution (same 200 images, same final experiment) | Median latency | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: |
| TFLite reference (CPU; accuracy inherited from previous validation) | — | 69.0272% | 42.2893% |
| Per-configuration schedule, automatic CUDA instruction selection | 13.371 ms | 69.3365% | 42.4379% |
| Separate weight packing | 11.408 ms | 69.3365% | 42.4379% |
| **Separate input and weight packing (selected)** | **10.544 ms** | **69.3365%** | **42.4379%** |

In a separate synchronized fixed-input benchmark (70 samples per executable), the final model reduces median latency from 14.697 ms to 11.973 ms (1.227x speedup). In the earlier scheduling experiment, custom convolution lowering and scheduling reduced latency from 142.910 ms to 13.531 ms (10.562x). These are separate paired experiments, not a single end-to-end speedup measurement. Timing excludes preprocessing, input/output transfers and detection decoding.

The selected executable matches all 110,880,000 raw INT8 output values of the TVM reference on the 200-image subset. All 130 device functions pass the TIR type audit (no FP32, INT16 or INT64 expression/buffer nodes detected), and their original SASS is inspected without floating-point opcode candidates detected by the implemented classifier. This is evidence for the tested model and target, not a proof of equivalence for every possible input or every supported TFLite operator.

The project ends at the verified compiler artifact. Deployment-specific runtime, memory management and further hardware-specific optimizations are left for future work.
# int8-tflite-compiler
# int8-tflite-compiler
