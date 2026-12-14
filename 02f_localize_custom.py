#!/usr/bin/env python3
"""TVM 0.19 / TFLite operator-level diagnostics v2, protected reference outputs.
Read-only for original model and stage 02 artifacts.
Run a selected range of original TFLite operators in two modes: cumulative
(prefix graph with intermediate outputs) and local (cut at original op inputs,
feed exact TFLite tensors). The model is re-imported with an observer only.
"""
import argparse
import csv
import hashlib
import json
import struct
import time
from pathlib import Path
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import tflite
import tvm
from tvm import relay
from tvm.contrib import graph_executor
from tvm.relay.frontend.tflite import OperatorConverter, get_tensor_name
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from custom_compiler.quantization.tflite_fixed_point import rewrite


def interpreter_class():
    try:
        from tflite_runtime.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'tflite-runtime'
    except ImportError:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'ai-edge-litert'


def indices(op, which):
    return [int(v) for v in getattr(op, which + 'AsNumpy')() if int(v) >= 0]


def protected_model(raw, sg, start, end):
    """Append a new FlatBuffers outputs vector to a COPY, leaving ops/weights intact."""
    original = indices(sg, 'Outputs')
    graph_inputs = set(indices(sg, 'Inputs'))
    produced = set(graph_inputs)
    protected = list(original)
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        ins, outs = indices(op, 'Inputs'), indices(op, 'Outputs')
        if start <= i < end:
            for tid in [t for t in ins if t in produced] + outs:
                if tid not in graph_inputs and tid not in protected:
                    protected.append(tid)
        produced.update(outs)
    # SubGraph schema fields: tensors, inputs, outputs, operators, name.
    # outputs = vtable slot 8. FlatBuffers stores a forward uoffset here.
    off = sg._tab.Offset(8)
    if not off:
        raise RuntimeError('Missing SubGraph.outputs vector')
    field = sg._tab.Pos + off
    buf = bytearray(raw)
    buf.extend(b'\x00' * ((-len(buf)) % 4))
    pos = len(buf)
    buf.extend(struct.pack('<I', len(protected)))
    buf.extend(struct.pack('<' + 'i' * len(protected), *protected))
    struct.pack_into('<I', buf, field, pos - field)
    debug = bytes(buf)
    check = tflite.Model.GetRootAsModel(debug, 0).Subgraphs(0)
    assert indices(check, 'Outputs') == protected
    assert indices(check, 'Inputs') == indices(sg, 'Inputs')
    assert check.OperatorsLength() == sg.OperatorsLength()
    assert check.TensorsLength() == sg.TensorsLength()
    return debug, original, protected


def address(interpreter, tid):
    # Do not retain numpy views across invoke().
    v = interpreter.tensor(tid)()
    addr = int(v.__array_interface__['data'][0])
    del v
    return addr


def calls(expr):
    result = set()
    relay.analysis.post_order_visit(expr, lambda e: result.add(e) if isinstance(e, relay.Call) else None)
    return result


def substitute(expr, mapping):
    # Identity-based replacement; do not match by tensor shape or text span.
    mutator = relay.ExprMutator()
    mutator.memo_map.update(mapping)
    return mutator.visit(expr)


def metrics(expected, got):
    if expected.shape != got.shape or expected.dtype != got.dtype:
        raise ValueError(f'Tensor mismatch: reference {expected.shape}/{expected.dtype}, TVM {got.shape}/{got.dtype}')
    delta = got.astype(np.int32) - expected.astype(np.int32)
    err = np.abs(delta)
    return dict(elements=int(err.size), exact_pct=float(100*np.mean(err == 0)),
                within1_pct=float(100*np.mean(err <= 1)), mae_lsb=float(err.mean()),
                max_lsb=int(err.max()), signed_mean_lsb=float(delta.mean()))


def build_graph(exprs, params, feed_names, args, out, label):
    body = relay.Tuple(exprs)
    variables = relay.analysis.free_vars(body)
    actual_names = {v.name_hint for v in variables}
    unexpected = actual_names - set(params) - set(feed_names)
    if unexpected:
        raise RuntimeError(f'{label}: unexpected free variables {unexpected}')
    selected_params = {k: v for k, v in params.items() if k in actual_names}
    mod = tvm.IRModule.from_expr(relay.Function(variables, body))
    mod = relay.transform.InferType()(mod)
    mod, changes = rewrite(mod,args.variant,args.arithmetic)
    counts=dict(Counter(r['op'] for r in changes))
    print(f'CUSTOM_REWRITE {label}: {counts}',flush=True)
    (out/f'{label}_rewrite.json').write_text(json.dumps(changes,indent=2))
    (out / f'{label}_relay.txt').write_text(mod.astext(show_meta_data=False))
    ctx = (nullcontext() if args.rounding == 'default' else
           relay.qnn.op.requantize_config(rounding=args.rounding, compute_dtype='int64'))
    start = time.perf_counter()
    print(f'Building {label}: {len(exprs)} outputs, opt_level={args.opt_level}, rounding={args.rounding}', flush=True)
    with ctx:
        with tvm.transform.PassContext(opt_level=args.opt_level):
            factory = relay.build(mod, target='llvm', params=selected_params)
    print(f'Built {label}: {time.perf_counter()-start:.2f}s', flush=True)
    rt = graph_executor.GraphModule(factory['default'](tvm.cpu(0)))
    graph = json.loads(factory.get_graph_json())
    active = {graph['nodes'][int(i)]['name'] for i in graph['arg_nodes']} - set(factory.get_params())
    if not active <= set(feed_names):
        raise RuntimeError(f'{label}: unexpected runtime inputs {active-set(feed_names)}')
    if rt.get_num_outputs() != len(exprs):
        raise RuntimeError(f'{label}: output count mismatch')
    return rt, active


def run_graph(runtime, feeds):
    rt, active = runtime
    for name in sorted(active):
        rt.set_input(name, feeds[name])
    rt.run()
    return [rt.get_output(i).numpy() for i in range(rt.get_num_outputs())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant',choices=['baseline','conv','mul','both'],default='both')
    p.add_argument('--arithmetic',choices=['single','double'],default='double')
    p.add_argument('--model', required=True)
    p.add_argument('--frontend-dir', default='runs/yolov8n_int8/02_frontend')
    p.add_argument('--out-dir', default='runs/yolov8n_int8/02_diagnostics/protected_first12')
    p.add_argument('--start', type=int, default=0, help='First original TFLite operator index (zero-based)')
    p.add_argument('--limit', type=int, default=12, help='Number of consecutive operators to inspect')
    p.add_argument('--opt-level', type=int, choices=[0,1,2,3], default=3)
    p.add_argument('--rounding', choices=['default','UPWARD','TONEAREST'], default='default')
    p.add_argument('--reference', choices=['builtin','ref'], default='builtin')
    p.add_argument('--case', action='append', choices=['zero_real','gray','random'], default=None)
    p.add_argument('--input-npy', action='append', default=[])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stage = json.loads((Path(a.frontend_dir)/'02_import_report.json').read_text())
    raw = Path(a.model).read_bytes()
    assert stage['status'] == 'IMPORT_PASS' and hashlib.sha256(raw).hexdigest() == stage['sha256'], 'Stage-02 provenance mismatch'
    assert a.threads > 0 and a.start >= 0 and a.limit > 0
    model = tflite.Model.GetRootAsModel(raw, 0)
    assert model.SubgraphsLength() == 1
    sg = model.Subgraphs(0)
    assert sg.InputsLength() == 1 and a.start < sg.OperatorsLength()
    in_id = int(sg.Inputs(0)); end = min(a.start+a.limit, sg.OperatorsLength())
    info = stage['inputs'][0]; shape = tuple(info['shape']); input_name = info['name']
    Interpreter, Resolver, engine = interpreter_class()
    resolver = Resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES if a.reference == 'builtin' else Resolver.BUILTIN_REF
    original_ref = Interpreter(model_path=a.model, num_threads=a.threads,
                               experimental_preserve_all_tensors=True,
                               experimental_op_resolver_type=resolver)
    original_ref.allocate_tensors()
    debug_bytes, original_outputs, protected_outputs = protected_model(raw, sg, a.start, end)
    (out/'02c_protected_reference.tflite').write_bytes(debug_bytes)
    ref = Interpreter(model_content=debug_bytes, num_threads=a.threads,
                      experimental_preserve_all_tensors=True,
                      experimental_op_resolver_type=resolver)
    ref.allocate_tensors()
    assert {int(d['index']) for d in ref.get_output_details()} == set(protected_outputs)
    print(f'Protected reference: {len(protected_outputs)} graph outputs; original model unchanged', flush=True)
    details = {int(d['index']): d for d in ref.get_tensor_details()}
    assert tuple(details[in_id]['shape']) == shape and details[in_id]['dtype'] == np.int8
    dynamic_ids = {in_id}
    local_vars, records, instances = {}, [], []
    seen = 0

    def local_var(tid):
        if tid not in local_vars:
            d = details[tid]
            local_vars[tid] = relay.var(f'diag_t_{tid}', shape=tuple(int(x) for x in d['shape']), dtype=np.dtype(d['dtype']).name)
        return local_vars[tid]

    class Observer(OperatorConverter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)
            for name, fn in list(self.convert_map.items()):
                self.convert_map[name] = self.wrap(name, fn)

        def wrap(self, name, fn):
            def run(op):
                nonlocal seen
                idx = seen; seen += 1
                ins, outs = indices(op,'Inputs'), indices(op,'Outputs')
                if a.start <= idx < end:
                    assert len(outs) == 1, 'This diagnostic expects single-output original operators'
                    cuts = {tid: self.get_expr(tid) for tid in ins if tid in dynamic_ids}
                    result = fn(op)
                    assert isinstance(result, relay.Expr), f'Unexpected conversion result at {idx}'
                    isolated = substitute(result, {e: local_var(tid) for tid,e in cuts.items()})
                    # Ensure no upstream Call was left behind by the cut.
                    upstream = set().union(*(calls(e) for e in cuts.values())) if cuts else set()
                    assert not (calls(isolated) & upstream), f'Uncut upstream expression at operator {idx}'
                    records.append(dict(index=idx, op=name, inputs=ins, outputs=outs,
                                        dynamic_inputs=list(cuts), local_expr=isolated))
                else:
                    result = fn(op)
                dynamic_ids.update(outs)
                return result
            return run

    mod, params = relay.frontend.from_tflite(model, shape_dict={input_name:shape}, dtype_dict={input_name:'int8'}, op_converter=Observer)
    assert len(instances) == 1 and seen == sg.OperatorsLength() and len(records) == end-a.start
    # Confirm observer did not change the original graph or parameters.
    saved = tvm.ir.load_json((Path(a.frontend_dir)/'02_relay_typed.json').read_text())
    typed = relay.transform.InferType()(mod)
    assert tvm.ir.structural_equal(typed, saved, map_free_vars=True), 'Re-imported IR differs from saved stage 02'
    saved_params = relay.load_param_dict((Path(a.frontend_dir)/'02_relay.params').read_bytes())
    assert set(saved_params) == set(params) and all(np.array_equal(saved_params[k].numpy(),params[k].numpy()) for k in params), 'Parameter mismatch'
    obs = instances[0]
    model_var = relay.var('diag_model_input', shape=shape, dtype='int8')
    # Use expressions from the same ExprTable after conversion, preserving shared prefixes.
    prefix_mutator = relay.ExprMutator()
    prefix_mutator.memo_map[obs.get_expr(in_id)] = model_var
    prefixes = [prefix_mutator.visit(obs.get_expr(r['outputs'][0])) for r in records]
    local = [r['local_expr'] for r in records]
    local_feeds = {v.name_hint: tid for tid,v in local_vars.items()}
    prefix_rt = build_graph(prefixes, params, {'diag_model_input'}, a, out, 'cumulative')
    local_rt = build_graph(local, params, local_feeds, a, out, 'local')

    rng = np.random.default_rng(a.seed)
    choices = {'zero_real': lambda: np.full(shape,info['zero_points'][0],dtype=np.int8),
               'gray': lambda: np.zeros(shape,dtype=np.int8),
               'random': lambda: rng.integers(-128,128,size=shape,dtype=np.int8)}
    cases = [(name,choices[name]()) for name in (a.case or ['zero_real','gray','random'])]
    for i,path in enumerate(a.input_npy):
        x=np.load(path,allow_pickle=False)
        assert x.shape == shape and x.dtype == np.int8, path
        cases.append((f'real_{i:03d}',np.ascontiguousarray(x)))
    rows=[]
    reference_checks=[]
    print(f'\n{engine} | {a.reference} | operators {a.start}..{end-1} | opt={a.opt_level} | rounding={a.rounding}',flush=True)
    for case,x in cases:
        original_ref.set_tensor(in_id,x); original_ref.invoke()
        ref.set_tensor(in_id,x); ref.invoke()
        # The original model and debug copy must still agree on original outputs.
        final_checks=[]
        for tid in original_outputs:
            m=metrics(original_ref.get_tensor(tid),ref.get_tensor(tid))
            final_checks.append(dict(tensor=tid,**m))
            print(f'REFERENCE_FINAL {case} tensor={tid} max={m["max_lsb"]}',flush=True)
        aliases=[]
        for r in records:
            if r['op'] != 'MUL':
                continue
            dest=r['outputs'][0]
            for src in r['dynamic_inputs']:
                old_shared=address(original_ref,src)==address(original_ref,dest)
                new_shared=address(ref,src)==address(ref,dest)
                alias=dict(index=r['index'],input_tensor=src,output_tensor=dest,
                           original_shared=old_shared,protected_shared=new_shared)
                aliases.append(alias)
                print(f'ALIAS {case} MUL#{r["index"]} {src}->{dest}: original={old_shared}, protected={new_shared}',flush=True)
        reference_checks.append(dict(case=case,final_outputs=final_checks,mul_aliases=aliases))
        (out/'02c_reference_checks.json').write_text(json.dumps(reference_checks,indent=2))
        if any(m['max_lsb'] != 0 for m in final_checks):
            raise RuntimeError('Debug reference changes original model outputs; numerical results are not trusted')
        if any(m['protected_shared'] for m in aliases):
            raise RuntimeError('Protected MUL tensors still share memory; numerical results are not trusted')
        feeds={name:ref.get_tensor(tid) for name,tid in local_feeds.items()}
        cum=run_graph(prefix_rt,{'diag_model_input':x})
        loc=run_graph(local_rt,feeds)
        print(f'\nCASE {case}',flush=True)
        print(' idx op                    tensor | cumulative exact%    <=1%     MAE    max | local exact%    <=1%     MAE    max',flush=True)
        for j,r in enumerate(records):
            tid=r['outputs'][0]; expected=ref.get_tensor(tid)
            c,l=metrics(expected,cum[j]),metrics(expected,loc[j])
            row=dict(case=case,index=r['index'],op=r['op'],tensor=tid,name=get_tensor_name(sg,tid),shape=list(expected.shape),dynamic_inputs=r['dynamic_inputs'])
            row.update({f'cum_{k}':v for k,v in c.items()}); row.update({f'local_{k}':v for k,v in l.items()}); rows.append(row)
            def fmt(m): return f"{m['exact_pct']:7.2f} {m['within1_pct']:7.2f} {m['mae_lsb']:7.3f} {m['max_lsb']:5d}"
            print(f"{r['index']:4d} {r['op']:21s} {tid:6d} | {fmt(c)} | {fmt(l)}",flush=True)
        rr=[r for r in rows if r['case']==case]
        for key in ('cum','local'):
            for threshold in (0,1,4):
                first=next((r for r in rr if r[f'{key}_max_lsb']>threshold),None)
                print(f"FIRST {key} max>{threshold}: "+(f"#{first['index']} {first['op']} max={first[f'{key}_max_lsb']}" if first else 'none in selected range'),flush=True)
        # Save results incrementally, in case a later run fails.
        with (out/'02c_operator_parity.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    groups=defaultdict(list)
    for r in rows: groups[r['op']].append(r)
    summary={op:dict(samples=len(rs),worst_local_max=max(r['local_max_lsb'] for r in rs),
                     worst_local_mae=max(r['local_mae_lsb'] for r in rs),
                     worst_cum_max=max(r['cum_max_lsb'] for r in rs)) for op,rs in groups.items()}
    report=dict(status='DIAGNOSTIC_COMPLETE',sha256=stage['sha256'],tvm=tvm.__version__,reference=engine,
                config=vars(a),range=[a.start,end],reference_protected_outputs=protected_outputs,
                reference_checks=reference_checks,summary=summary,rows=rows)
    (out/'02c_report.json').write_text(json.dumps(report,indent=2))
    print('\nLOCAL ERROR SUMMARY BY OPERATOR TYPE')
    for op,m in sorted(summary.items(),key=lambda p:p[1]['worst_local_max'],reverse=True):
        print(f'{op:24s} {m}',flush=True)
    print('DIAGNOSTIC_COMPLETE (not a parity PASS)',flush=True)

if __name__=='__main__':
    main()
