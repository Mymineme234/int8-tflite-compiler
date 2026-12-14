#!/usr/bin/env python3
"""04a — preserve Relay, specialize CUDA lowering of static INT8 2x nearest resize.
Uses the validated 03f artifact as reference. Does not edit the TVM checkout.
Run in a fresh Python process: registration is process-local.
INT64 requantization is deliberately audited, not changed in this experiment.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import traceback

import numpy as np
import tvm
from tvm import relay, te, tir, topi
from tvm.contrib import graph_executor
from tvm.relay.op import op as reg
from tvm.relay.backend import te_compiler
import importlib

e = importlib.import_module('03e_silu_lut')


def shape(t):
    return tuple(int(x) for x in t.shape)


def supported(attrs, inputs, out_type):
    # Fail closed for untested layouts, dtypes, modes or dynamic shapes.
    try:
        x = inputs[0]
        n, h, w, c = shape(x)
        oh, ow = map(int, attrs.size)
        return (len(inputs) == 1 and str(x.dtype) == 'int8'
                and str(out_type.dtype) == 'int8'
                and str(attrs.layout) == 'NHWC'
                and str(attrs.method) == 'nearest_neighbor'
                and str(attrs.coordinate_transformation_mode) == 'asymmetric'
                and str(attrs.rounding_method) in ('', 'floor')
                and min(n,h,w,c)>0 and (oh,ow)==(2*h,2*w)
                and shape(out_type)==(n,oh,ow,c)
                and n*oh*ow*c < 2**31)
    except (ValueError, TypeError, AttributeError, IndexError, tvm.error.TVMError):
        return False


def integer_compute(attrs, inputs, out_type):
    assert supported(attrs, inputs, out_type), 'Unsupported integer resize'
    x = inputs[0]
    # All spatial indices are nonnegative; floor division is exact.
    return [te.compute(shape(out_type),
                       lambda n,y,z,c: x[n, tir.floordiv(y,2), tir.floordiv(z,2), c],
                       name='lab_integer_resize2x', tag='injective')]


def install_strategy():
    original = tvm.ir.Op.get('image.resize2d').get_attr('FTVMStrategy')
    assert original is not None
    selected = []
    def schedule(attrs, outs, target):
        with target:
            return topi.cuda.schedule_injective(outs)
    def dispatch(attrs, inputs, out_type, target):
        if target.kind.name == 'cuda' and supported(attrs, inputs, out_type):
            selected.append((shape(inputs[0]), shape(out_type)))
            strategy = reg.OpStrategy()
            strategy.add_implementation(integer_compute, schedule,
                                        name='lab.resize2x.int8.cuda', plevel=20)
            return strategy
        with target:
            return original(attrs, inputs, out_type, target)
    generic = tvm.target.get_native_generic_func('lab_integer_resize2x_strategy_04a')
    generic.set_default(dispatch, allow_override=True)
    reg.register_strategy('image.resize2d', generic, level=100)
    # Keep Python callbacks/native generic alive for the entire compilation.
    return selected, (original, generic, dispatch, schedule)


def find_resize(mod):
    calls=[]
    def visit(x):
        if e.op(x)=='image.resize2d': calls.append(x)
    relay.analysis.post_order_visit(mod['main'].body, visit)
    assert len(calls)==2, len(calls)
    for c in calls:
        assert supported(c.attrs, [c.args[0].checked_type], c.checked_type), str(c)
    return calls


def dump_ir(path, mod):
    path.with_suffix('.json').write_text(tvm.ir.save_json(mod))
    try: txt=mod.script()
    except Exception: txt=mod.astext(show_meta_data=False)
    path.with_suffix('.tir').write_text(txt)


def inspect_snapshot(folder, output):
    """Inspect the real device IR from 03f or this build, not source regexes."""
    output.mkdir(parents=True,exist_ok=True)
    lower=json.loads((folder/'lowered/lowering_report.json').read_text())
    candidates=[v for v in lower['tir_snapshots'] if v['pass_name'].split('.')[-1]=='LowerIntrin']
    assert candidates, 'Device LowerIntrin snapshot missing'
    path=(folder/'lowered'/candidates[-1]['file']).with_suffix('.json')
    mod=tvm.ir.load_json(path.read_text())
    graph=json.loads((folder/'graph.json').read_text())
    names={n['attrs']['func_name'] for n in graph['nodes'] if n['op']=='tvm_op' and n['attrs']['func_name']!='__nop'}
    rows=[]; fl=[]; wide=[]
    for g,f in mod.functions.items():
        if not isinstance(f,tir.PrimFunc): continue
        attrs=f.attrs
        sym=str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
        if not any(sym==n or sym.startswith(n+'_kernel') for n in names): continue
        target=attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        if target is not None and target.kind.name!='cuda': continue
        if target is None and '_kernel' not in sym: continue
        ct=collections.Counter(); wide_types=collections.Counter(); floats=[]; examples=[]
        def visit(x):
            if not isinstance(x,tvm.ir.PrimExpr): return
            dt=str(x.dtype); ct[dt]+=1
            if e.is_float(dt): floats.append(dict(kind=type(x).__name__,expr=str(x)))
            if e.wide(dt):
                wide_types[dt+':'+type(x).__name__]+=1
                if len(examples)<5 and isinstance(x,(tir.Mul,tir.Cast,tir.Call)):
                    examples.append(str(x))
        tir.stmt_functor.post_order_visit(f.body, visit)
        row=dict(symbol=sym,dtypes=dict(ct),float_nodes=floats,wide_types=dict(wide_types),wide_examples=examples)
        rows.append(row)
        if floats:
            fl.append(row)
            dump_ir(output/f'float_{len(fl):02d}',tvm.IRModule({g:f}))
        if wide_types:
            wide.append(row)
            if len(wide)<=3:
                dump_ir(output/f'wide_{len(wide):02d}',tvm.IRModule({g:f}))
    covered={n for n in names if any(r['symbol']==n or r['symbol'].startswith(n+'_kernel') for r in rows)}
    result=dict(snapshot=str(path),functions=len(rows),expected_graph_functions=len(names),covered_graph_functions=len(covered),
                float_nodes=sum(len(r['float_nodes']) for r in rows),wide_nodes=sum(sum(r['wide_types'].values()) for r in rows),
                float_functions=fl,wide_functions=len(wide),wide_examples=wide[:3],inventory=rows)
    assert names==covered and rows, 'Incomplete device TIR coverage'
    e.dump(output/'inspection.json',result)
    print('TIR_INSPECTION',output,'functions=',len(rows),'float=',result['float_nodes'],'wide=',result['wide_nodes'],flush=True)
    for row in fl: print('FLOAT_NODE',row['symbol'],json.dumps(row['float_nodes']),flush=True)
    return result


def unit_build(c,target,dev):
    x=relay.var('resize_input',shape=shape(c.args[0].checked_type),dtype='int8')
    r=relay.Call(c.op,[x],c.attrs)
    mod=relay.transform.InferType()(tvm.IRModule.from_expr(relay.Function([x],r)))
    with tvm.transform.PassContext(opt_level=3):
        fac=relay.build(mod,target=target)
    return graph_executor.GraphModule(fac['default'](dev))


def unit_cases(s,seed):
    count=math.prod(s)
    return [('all_codes', ((np.arange(count,dtype=np.int32)%256)-128).astype(np.int8).reshape(s)),
            ('position_codes', np.random.default_rng(seed).integers(-128,128,size=s,dtype=np.int8)),
            ('min',np.full(s,-128,dtype=np.int8)),('max',np.full(s,127,dtype=np.int8))]


def unit_run(rt,x,dev):
    rt.set_input('resize_input',x); rt.run(); dev.sync()
    return rt.get_output(0).numpy()


def unit_test(calls,target,dev,out,seed):
    out.mkdir(parents=True,exist_ok=True)
    references=[]
    for i,c in enumerate(calls):
        s=shape(c.args[0].checked_type)
        x=te.placeholder(s,name='X',dtype='int8')
        y=integer_compute(c.attrs,[x],c.checked_type)[0]
        # Unscheduled, block-form TensorIR is a genuine compute definition.
        prim=te.create_prim_func([x,y])
        dump_ir(out/f'resize_{i}_unscheduled',tvm.IRModule({'main':prim}))
        with target:
            sch=topi.cuda.schedule_injective([y])
        dump_ir(out/f'resize_{i}_scheduled',tvm.lower(sch,[x,y],name=f'resize_{i}'))
        stock=unit_build(c,target,dev)
        cases=[]
        for name,v in unit_cases(s,seed+i):
            oracle=np.repeat(np.repeat(v,2,axis=1),2,axis=2)
            actual=unit_run(stock,v,dev)
            assert actual.dtype==np.int8 and np.array_equal(actual,oracle), f'Stock resize differs from integer oracle: {i}/{name}'
            cases.append((name,v,oracle))
        references.append(cases)
    selected, keepalive=install_strategy()
    te_compiler.get().clear()
    rows=[]
    for i,c in enumerate(calls):
        before=len(selected)
        candidate=unit_build(c,target,dev)
        assert len(selected)>before,'Custom lowering strategy not selected'
        for name,v,oracle in references[i]:
            actual=unit_run(candidate,v,dev)
            ok=actual.dtype==np.int8 and np.array_equal(actual,oracle)
            rows.append(dict(index=i,case=name,input_shape=list(v.shape),output_shape=list(actual.shape),exact=bool(ok)))
            print('RESIZE_UNIT',i,name,'EXACT' if ok else 'FAIL',flush=True)
            assert ok,'Custom resize differs from integer oracle'
    e.dump(out/'unit_report.json',rows)
    return rows,selected,keepalive


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.add_argument('--step03f-dir',required=True); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args(); a.expected_images=200
    assert a.limit==200 and a.manifest
    out=Path(a.out_dir); src=Path(a.step03f_dir)
    assert out.resolve()!=src.resolve() and not out.resolve().is_relative_to(src.resolve())
    out.mkdir(parents=True,exist_ok=True)
    report=dict(status='RUNNING',config=vars(a))
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=json.loads((src/'03f_report.json').read_text())
        marker=json.loads((src/'selection.json').read_text())
        assert marker==r['selection'] and r['selected']=='silu_lut'
        assert r['status'].startswith('GRAPH_PILOT_VALIDATED') and r['sha256']==sha
        assert r['target']==str(target) and r['tvm']==tvm.__version__ and r['gpu']==dev.device_name
        assert all(r['config'][k]==getattr(a,k) for k in ('names','conf','nms_iou','max_det','max_map_drop','images','labels','seed','limit'))
        assert Path(a.manifest).read_text().splitlines()==(src/'image_manifest.txt').read_text().splitlines()
        base_dir=Path(marker['artifact_dir'])
        assert base_dir.resolve()==(src/'selected/silu_lut').resolve()
        base=e.load_artifact(base_dir,dev,r['builds']['silu_lut']['artifact_hashes'])
        assert not relay.load_param_dict((base_dir/'input_relay.params').read_bytes()),'Expected bound weights from 03e'
        mod=relay.transform.InferType()(tvm.ir.load_json((base_dir/'input_relay.json').read_text()))
        calls=find_resize(mod)
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_03f_sha256=e.sha_file(src/'03f_report.json'),
                      resize=[dict(input_shape=shape(c.args[0].checked_type),output_shape=shape(c.checked_type),attrs=str(c.attrs)) for c in calls])
        print('RESIZE_INVENTORY',json.dumps(report['resize']),flush=True)
        old=inspect_snapshot(base_dir,out/'baseline_inspection')
        report['baseline_tir']={k:old[k] for k in ('functions','float_nodes','wide_nodes','wide_functions','covered_graph_functions')}
        e.dump(out/'04a_report.json',report)
        if a.audit_only:
            report['status']='AUDIT_COMPLETE'; e.dump(out/'04a_report.json',report); return
        units,selected,keepalive=unit_test(calls,target,dev,out/'unit',a.seed)
        report['unit_tests']=units
        # Rebuild the SAME Relay graph, changing only the resize lowering strategy.
        # TE compiler caches must not preserve an earlier implementation.
        te_compiler.get().clear(); selected.clear()
        candidate_dir=out/'integer_resize'
        b=e.build(mod,candidate_dir,target,dev)
        seen=set(selected); expected={(shape(c.args[0].checked_type),shape(c.checked_type)) for c in calls}
        assert expected <= seen, f'Custom lowering coverage missing: {expected-seen}'
        report['custom_strategy_shapes']=sorted(seen)
        candidate=e.load_artifact(candidate_dir,dev,b['artifact_hashes'])
        saved=relay.transform.InferType()(tvm.ir.load_json((candidate_dir/'input_relay.json').read_text()))
        assert tvm.ir.structural_equal(mod,saved), 'Relay graph changed unexpectedly'
        report['same_relay_ir']=True; report['build']=b
        new=inspect_snapshot(candidate_dir,out/'candidate_inspection')
        report['candidate_tir']={k:new[k] for k in ('functions','float_nodes','wide_nodes','wide_functions','covered_graph_functions')}
        e.dump(out/'04a_report.json',report)
        x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
        smoke=[]
        for z in (x,np.zeros_like(x),np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8)):
            old_raw,_=e.run(base,z,dev,meta); new_raw,_=e.run(candidate,z,dev,meta)
            smoke.append([int(np.abs(v.astype(np.int32)-w.astype(np.int32)).max()) for v,w in zip(old_raw,new_raw)])
        report['smoke_max_lsb']=smoke; print('SMOKE_MAX_LSB',smoke,flush=True)
        # Same 200 images, same metric code and TFLite reference. Timings diagnostic only.
        results,n=e.evaluate({'baseline':base,'integer_resize':candidate},inp,meta,dev,a,out,tflite=True)
        report.update(results=results,images=n)
        audit=b['device_audit']; exact=all(t['exact_pct']==100.0 and t['max_lsb']==0 for t in results['integer_resize']['tensor_vs_baseline']) and all(max(s)==0 for s in smoke)
        ok=(exact and results['integer_resize']['task_status']=='WITHIN_TOLERANCE'
            and audit['graph_interface_status']=='INT8_INT32_GRAPH'
            and audit['status']=='INTEGER_DEVICE_TIR' and new['float_nodes']==0
            and b['conv_dtype_layout_counts']=={'nn.conv2d NHWC / HWIO : int8 x int8 -> int32':63}
            and not any(k.startswith(('int16','uint16')) for row in new['inventory'] for k in row['dtypes']))
        report['status']='INTEGER_RESIZE_PASS_WIDE_REVIEW' if ok and new['wide_nodes'] else 'INTEGER_RESIZE_PASS' if ok else 'INTEGER_RESIZE_REVIEW'
        report['next']='04b: fixed-point requantization lowering; audit INT64 before attempting replacement'
        e.dump(out/'04a_report.json',report)
        print('FINAL',report['status'],'exact=',exact,'FP32=',new['float_nodes'],'wide=',new['wide_nodes'],flush=True)
        if not ok: raise SystemExit(2)
    except Exception:
        report['status']='FAILED'; report['error']=traceback.format_exc(); e.dump(out/'04a_report.json',report)
        raise


if __name__=='__main__': main()
