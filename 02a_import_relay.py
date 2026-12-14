#!/usr/bin/env python3
"""TVM 0.19: import, trace and inspect TFLite without graph optimization."""
import argparse
import csv
import hashlib
import json
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tflite
import tvm
from tvm import relay
from tvm.relay.frontend.tflite import OperatorConverter, get_tensor_name
from tflite.TensorType import TensorType

DTYPES = {v: k.lower() for k, v in vars(TensorType).items()
          if isinstance(v, int) and not k.startswith('_')}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def tensor_info(sg, idx):
    t = sg.Tensors(idx)
    q = t.Quantization()
    return dict(index=int(idx), name=get_tensor_name(sg, idx),
                shape=[int(t.Shape(i)) for i in range(t.ShapeLength())],
                dtype=DTYPES[t.Type()],
                scales=[float(q.Scale(i)) for i in range(q.ScaleLength())] if q else [],
                zero_points=[int(q.ZeroPoint(i)) for i in range(q.ZeroPointLength())] if q else [],
                quantized_dimension=int(q.QuantizedDimension()) if q else None)


def calls_in(expr):
    calls = []
    if isinstance(expr, relay.TupleWrapper):
        expr = expr.tuple_value
    if expr is not None:
        relay.analysis.post_order_visit(expr, lambda e: calls.append(e) if isinstance(e, relay.Call) else None)
    return calls


def op_name(call):
    return call.op.name if isinstance(call.op, tvm.ir.Op) else type(call.op).__name__


def type_info(ty):
    if isinstance(ty, relay.TensorType):
        return dict(shape=[int(d) if isinstance(d, tvm.tir.IntImm) else str(d) for d in ty.shape], dtype=str(ty.dtype))
    if isinstance(ty, relay.TupleType):
        return [type_info(t) for t in ty.fields]
    return str(ty)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--out-dir', default='runs/yolov8n_int8/02_frontend')
    p.add_argument('--audit-json', help='Optional step-01 JSON, checks model SHA256')
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    trace = []
    report = {'status': 'IMPORT_FAIL', 'tvm_version': tvm.__version__}
    try:
        raw = Path(a.model).read_bytes()
        assert raw[4:8] == b'TFL3', 'Invalid TFLite identifier'
        sha = hashlib.sha256(raw).hexdigest()
        report.update(model=str(Path(a.model).resolve()), sha256=sha)
        if a.audit_json:
            expected = json.loads(Path(a.audit_json).read_text())['sha256']
            assert sha == expected, 'Model SHA256 differs from step 01'
        model = tflite.Model.GetRootAsModel(raw, 0)
        assert model.SubgraphsLength() == 1
        sg = model.Subgraphs(0)
        ins = [tensor_info(sg, sg.Inputs(i)) for i in range(sg.InputsLength())]
        outs = [tensor_info(sg, sg.Outputs(i)) for i in range(sg.OutputsLength())]
        report.update(inputs=ins, outputs=outs, tflite_ops=sg.OperatorsLength())
        shapes = {t['name']: tuple(t['shape']) for t in ins}
        dtypes = {t['name']: t['dtype'] for t in ins}

        class TracingConverter(OperatorConverter):
            # Wrap the existing converters; do not change their results.
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                for name, fn in list(self.convert_map.items()):
                    self.convert_map[name] = self.wrap(name, fn)

            def wrap(self, name, fn):
                def run(op):
                    idx = len(trace)
                    inputs = [int(op.Inputs(i)) for i in range(op.InputsLength()) if op.Inputs(i) >= 0]
                    outputs = [int(op.Outputs(i)) for i in range(op.OutputsLength()) if op.Outputs(i) >= 0]
                    row = dict(index=idx, tflite_op=name, inputs=inputs, outputs=outputs,
                               output_names=[get_tensor_name(self.subgraph, i) for i in outputs], status='STARTED')
                    trace.append(row)
                    try:
                        # Exclude calls already reachable from input expressions.
                        upstream = set()
                        for i in inputs:
                            if self.has_expr(i):
                                upstream.update(calls_in(self.get_expr(i)))
                        ret = fn(op)
                        local = [op_name(c) for c in calls_in(ret) if c not in upstream]
                        row.update(status='OK', relay_calls=local, relay_counts=dict(Counter(local)))
                        return ret
                    except Exception as exc:
                        row.update(status='FAIL', error=str(exc))
                        print(f'FAILED TFLite operator #{idx} {name}', flush=True)
                        raise
                return run

        print('TVM:', tvm.__version__, '| TFLite ops:', sg.OperatorsLength(), flush=True)
        print('Input:', shapes, dtypes, flush=True)
        mod, params = relay.frontend.from_tflite(model, shape_dict=shapes, dtype_dict=dtypes,
                                                 op_converter=TracingConverter)
        # Save the untouched frontend result before the analysis pass.
        (out/'02_relay_raw.txt').write_text(mod.astext(show_meta_data=False), encoding='utf-8')
        (out/'02_relay_raw.json').write_text(tvm.ir.save_json(mod), encoding='utf-8')
        (out/'02_relay.params').write_bytes(bytes(relay.save_param_dict(params)))
        typed = relay.transform.InferType()(mod)
        (out/'02_relay_typed.txt').write_text(typed.astext(show_meta_data=False), encoding='utf-8')
        (out/'02_relay_typed.json').write_text(tvm.ir.save_json(typed), encoding='utf-8')
        main_fn = typed['main']
        call_list = calls_in(main_fn.body)
        counts = Counter(op_name(c) for c in call_list)
        floats = Counter()
        rows = []
        for i, c in enumerate(call_list):
            name = op_name(c)
            typ = type_info(c.checked_type)
            row = dict(index=i, op=name, result_type=typ, arg_types=[type_info(x.checked_type) for x in c.args],
                       attrs=str(c.attrs) if c.attrs is not None else None,
                       span=str(c.span) if c.span is not None else None)
            rows.append(row)
            if isinstance(typ, dict) and typ['dtype'].startswith(('float', 'bfloat')):
                floats[name] += 1
        dump(out/'02_relay_calls.json', rows)
        with (out/'02_relay_calls.csv').open('w', newline='', encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['index','op','result_type','arg_types','attrs','span'])
            for r in rows:
                w.writerow([r['index'],r['op'],json.dumps(r['result_type']),json.dumps(r['arg_types']),r['attrs'],r['span']])
        param_rows=[]
        for name, value in sorted(params.items()):
            arr=value.numpy()
            param_rows.append(dict(name=str(name),shape=list(arr.shape),dtype=str(arr.dtype),elements=int(arr.size),bytes=int(arr.nbytes)))
        dump(out/'02_param_inventory.json',param_rows)
        runtime_inputs=[dict(name=str(v.name_hint),**type_info(v.checked_type)) for v in main_fn.params if v.name_hint not in params]
        output_types=type_info(main_fn.ret_type)
        if isinstance(output_types, dict): output_types=[output_types]
        expected_in=[{k:t[k] for k in ('name','shape','dtype')} for t in ins]
        expected_out=[{k:t[k] for k in ('shape','dtype')} for t in outs]
        checks=dict(input_match=runtime_inputs==expected_in, output_match=output_types==expected_out,
                    trace_complete=len(trace)==sg.OperatorsLength() and all(r['status']=='OK' for r in trace),
                    serialization_roundtrip=bool(tvm.ir.structural_equal(typed,tvm.ir.load_json((out/'02_relay_typed.json').read_text()))))
        mapping=defaultdict(Counter)
        for r in trace: mapping[r['tflite_op']].update(r.get('relay_counts',{}))
        report.update(checks=checks, runtime_inputs=runtime_inputs, relay_outputs=output_types,
                      relay_call_count=len(call_list), relay_op_counts=dict(counts),
                      float_result_call_counts=dict(floats), qnn_call_count=sum(v for k,v in counts.items() if k.startswith('qnn.')),
                      params_count=len(param_rows), params_bytes=sum(r['bytes'] for r in param_rows),
                      tflite_to_relay_counts={k:dict(v) for k,v in mapping.items()})
        print('\nRELAY CALL INVENTORY')
        for name,n in counts.most_common(): print(f'  {name:30s} {n:5d}')
        print('\nTFLITE -> RELAY (local calls by converter, before later graph passes)')
        for k,v in mapping.items(): print(f'  {k:25s} {dict(v)}')
        print('\nFLOAT-RESULT CALLS:', dict(floats))
        print('Relay calls:',len(call_list),'| QNN calls:',report['qnn_call_count'])
        print('Parameter arrays:',len(param_rows),'| bytes:',report['params_bytes'])
        print('Runtime inputs:',runtime_inputs)
        print('Outputs:',output_types)
        print('Checks:',checks)
        report['status']='IMPORT_PASS' if all(checks.values()) else 'IMPORT_REVIEW'
    except Exception as exc:
        report['error']=str(exc)
        (out/'02_import_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()
    finally:
        dump(out/'02_conversion_trace.json',trace)
        dump(out/'02_import_report.json',report)
        print('\n'+report['status'],flush=True)
    return 0 if report['status']=='IMPORT_PASS' else 1

if __name__=='__main__':
    raise SystemExit(main())
