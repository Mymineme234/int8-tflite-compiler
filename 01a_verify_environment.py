import argparse
import json
from pathlib import Path

import numpy as np
import tvm
from tvm import te, relay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        default="runs/yolov8n_int8/01_audit"
    )
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("01A - TVM ENVIRONMENT VERIFICATION")
    print("=" * 70)

    dev = tvm.cuda(args.device)

    print("TVM version:", tvm.__version__)
    print("TVM location:", tvm.__file__)
    print("NumPy version:", np.__version__)
    print("LLVM enabled:", tvm.runtime.enabled("llvm"))
    print("CUDA enabled:", tvm.runtime.enabled("cuda"))
    print("CUDA available:", dev.exist)

    assert tvm.runtime.enabled("llvm"), "LLVM unavailable"
    assert tvm.runtime.enabled("cuda"), "CUDA unavailable"
    assert dev.exist, "GPU unavailable"

    print("GPU name:", dev.device_name)
    print("Compute capability:", dev.compute_version)

    arch = "sm_" + dev.compute_version.replace(".", "")
    target = tvm.target.Target(
        f"cuda -arch={arch}",
        host="llvm"
    )

    print("Target:", target)

    # --------------------------------------------------
    # 1. Computational definition
    # --------------------------------------------------

    n = 1024

    A = te.placeholder((n,), dtype="int8", name="A")
    B = te.placeholder((n,), dtype="int8", name="B")

    C = te.compute(
        (n,),
        lambda i: A[i].astype("int32")
                * B[i].astype("int32"),
        name="C"
    )

    # --------------------------------------------------
    # 2. Scheduling
    # --------------------------------------------------

    schedule = te.create_schedule(C.op)

    block, thread = schedule[C].split(
        C.op.axis[0],
        factor=128
    )

    schedule[C].bind(
        block,
        te.thread_axis("blockIdx.x")
    )

    schedule[C].bind(
        thread,
        te.thread_axis("threadIdx.x")
    )

    # --------------------------------------------------
    # 3. Lowering
    # --------------------------------------------------

    lowered = tvm.lower(
        schedule,
        [A, B, C],
        simple_mode=True
    )

    (out / "01_smoke_lowered.tir").write_text(
        str(lowered)
    )

    print("\nLOWERED TIR:")
    print(lowered)

    # --------------------------------------------------
    # 4. Code generation
    # --------------------------------------------------

    module = tvm.build(
        schedule,
        [A, B, C],
        target=target,
        name="int8_multiply"
    )

    assert module.imported_modules, "No GPU module"

    cuda_module = module.imported_modules[0]
    cuda_source = cuda_module.get_source("cu")

    (out / "01_smoke_kernel.cu").write_text(
        cuda_source
    )

    module.export_library(
        str(out / "01_smoke_kernel.so")
    )

    print("\nGENERATED CUDA:")
    print(cuda_source)

    # --------------------------------------------------
    # 5. Runtime
    # --------------------------------------------------

    rng = np.random.default_rng(42)

    a = rng.integers(
        -128, 128, size=n, dtype=np.int8
    )

    b = rng.integers(
        -128, 128, size=n, dtype=np.int8
    )

    expected = (
        a.astype(np.int32) * b.astype(np.int32)
    )

    a_gpu = tvm.nd.array(a, dev)
    b_gpu = tvm.nd.array(b, dev)

    c_gpu = tvm.nd.empty(
        (n,), dtype="int32", device=dev
    )

    module(a_gpu, b_gpu, c_gpu)
    dev.sync()

    actual = c_gpu.numpy()

    # --------------------------------------------------
    # 6. Verification
    # --------------------------------------------------

    np.testing.assert_array_equal(actual, expected)

    max_error = int(
        np.max(np.abs(actual - expected))
    )

    report = {
        "status": "PASS",
        "tvm_version": tvm.__version__,
        "gpu": dev.device_name,
        "compute_capability": dev.compute_version,
        "target": str(target),
        "elements": n,
        "max_abs_error": max_error,
        "exact_match": bool(
            np.array_equal(actual, expected)
        )
    }

    (out / "01_environment.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nMaximum absolute error:", max_error)
    print("Exact match:", report["exact_match"])

    print("=" * 70)
    print("ENVIRONMENT_PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
