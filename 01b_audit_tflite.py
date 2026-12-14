import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import tflite
from tflite.BuiltinOperator import BuiltinOperator
from tflite.TensorType import TensorType


def enum_map(cls):
    return {
        value: name
        for name, value in vars(cls).items()
        if isinstance(value, int)
        and not name.startswith("_")
    }


OP_NAMES = enum_map(BuiltinOperator)
TYPE_NAMES = enum_map(TensorType)


def tensor_info(model, graph, index):
    tensor = graph.Tensors(index)

    shape = [
        tensor.Shape(i)
        for i in range(tensor.ShapeLength())
    ]

    dtype = TYPE_NAMES.get(
        tensor.Type(),
        str(tensor.Type())
    )

    buffer = model.Buffers(tensor.Buffer())

    name = tensor.Name()

    info = {
        "index": index,
        "name": (
            name.decode(errors="replace")
            if name else ""
        ),
        "shape": shape,
        "dtype": dtype,
        "buffer_index": tensor.Buffer(),
        "buffer_bytes": (
            buffer.DataLength() if buffer else 0
        ),
        "quantization": None
    }

    q = tensor.Quantization()

    if q is not None and q.ScaleLength() > 0:
        scales = [
            float(q.Scale(i))
            for i in range(q.ScaleLength())
        ]

        zero_points = [
            int(q.ZeroPoint(i))
            for i in range(q.ZeroPointLength())
        ]

        info["quantization"] = {
            "mode": (
                "per_channel"
                if len(scales) > 1
                else "per_tensor"
            ),
            "axis": int(q.QuantizedDimension()),
            "scales": scales,
            "zero_points": zero_points,
            "scale_min": min(scales),
            "scale_max": max(scales)
        }

    return info


def print_tensor(t):
    print(
        f"  [{t['index']}] {t['name']}\n"
        f"      shape={t['shape']}, "
        f"dtype={t['dtype']}"
    )

    q = t["quantization"]

    if q:
        print(
            f"      quantization={q['mode']}, "
            f"axis={q['axis']}"
        )

        print(
            f"      scale={q['scales'][:8]}, "
            f"zero_point={q['zero_points'][:8]}"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)

    parser.add_argument(
        "--out-dir",
        default="runs/yolov8n_int8/01_audit"
    )

    args = parser.parse_args()

    path = Path(args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = path.read_bytes()

    assert raw[4:8] == b"TFL3", "Invalid TFLite file"

    model = tflite.Model.GetRootAsModel(raw, 0)

    print("=" * 70)
    print("01B - TFLITE MODEL AUDIT")
    print("=" * 70)

    print("Model:", path)
    print("Size:", len(raw), "bytes")
    print("Schema version:", model.Version())
    print("Subgraphs:", model.SubgraphsLength())

    report = {
        "model": str(path.resolve()),
        "file_size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "schema_version": model.Version(),
        "subgraphs": []
    }

    float_edges_total = 0
    io_int8 = True
    custom_ops_total = 0

    for sg_id in range(model.SubgraphsLength()):
        graph = model.Subgraphs(sg_id)

        tensors = [
            tensor_info(model, graph, i)
            for i in range(graph.TensorsLength())
        ]

        inputs = [
            tensors[graph.Inputs(i)]
            for i in range(graph.InputsLength())
        ]

        outputs = [
            tensors[graph.Outputs(i)]
            for i in range(graph.OutputsLength())
        ]

        operators = []
        op_counts = Counter()
        float_edges = set()

        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)

            opcode = model.OperatorCodes(
                op.OpcodeIndex()
            )

            code = max(
                opcode.BuiltinCode(),
                opcode.DeprecatedBuiltinCode()
            )

            name = OP_NAMES.get(code, str(code))

            if name == "CUSTOM":
                custom_ops_total += 1
                custom = opcode.CustomCode()
                if custom:
                    name += ":" + custom.decode(
                        errors="replace"
                    )

            op_counts[name] += 1

            ins = [
                op.Inputs(j)
                for j in range(op.InputsLength())
                if op.Inputs(j) >= 0
            ]

            outs = [
                op.Outputs(j)
                for j in range(op.OutputsLength())
                if op.Outputs(j) >= 0
            ]

            for tid in ins + outs:
                if tensors[tid]["dtype"].startswith(
                    "FLOAT"
                ):
                    float_edges.add(tid)

            operators.append({
                "index": i,
                "type": name,
                "version": opcode.Version(),
                "inputs": ins,
                "outputs": outs
            })

        dtype_counts = Counter(
            t["dtype"] for t in tensors
        )

        quant_counts = Counter(
            t["quantization"]["mode"]
            for t in tensors
            if t["quantization"] is not None
        )

        print(f"\nSUBGRAPH {sg_id}")

        print("\nINPUTS:")
        for t in inputs:
            print_tensor(t)

        print("\nOUTPUTS:")
        for t in outputs:
            print_tensor(t)

        print("\nOPERATORS:")
        for name, count in op_counts.most_common():
            print(f"  {name:30s}: {count}")

        print("\nTENSOR DTYPES:")
        for name, count in dtype_counts.items():
            print(f"  {name:30s}: {count}")

        print("\nQUANTIZATION:")
        for name, count in quant_counts.items():
            print(f"  {name:30s}: {count}")

        print("\nTotal operators:", len(operators))
        print("Total tensors:", len(tensors))
        print("Float operator tensors:", len(float_edges))

        if float_edges:
            print("\nFLOAT TENSORS:")
            for tid in sorted(float_edges):
                print_tensor(tensors[tid])

        float_edges_total += len(float_edges)

        io_int8 &= all(
            t["dtype"] == "INT8"
            and t["quantization"] is not None
            for t in inputs + outputs
        )

        report["subgraphs"].append({
            "index": sg_id,
            "inputs": inputs,
            "outputs": outputs,
            "operator_counts": dict(op_counts),
            "dtype_counts": dict(dtype_counts),
            "quantization_counts": dict(quant_counts),
            "float_operator_tensors": sorted(float_edges),
            "operators": operators,
            "tensors": tensors
        })

    report["checks"] = {
        "single_subgraph": model.SubgraphsLength() == 1,
        "int8_io": io_int8,
        "no_float_operator_tensors": float_edges_total == 0,
        "no_custom_ops": custom_ops_total == 0
    }

    passed = all(report["checks"].values())

    report["status"] = (
        "AUDIT_PASS" if passed else "AUDIT_REVIEW"
    )

    (out / "01_tflite_audit.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n" + "=" * 70)
    print("STRUCTURAL CHECKS")

    for name, value in report["checks"].items():
        print(f"  {name:35s}: {value}")

    print("=" * 70)
    print(report["status"])
    print("=" * 70)

    print(
        "Report:",
        out / "01_tflite_audit.json"
    )


if __name__ == "__main__":
    main()
