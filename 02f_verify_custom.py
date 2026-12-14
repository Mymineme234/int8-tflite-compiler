#!/usr/bin/env python3
"""Stage 02f: full-model custom fixed-point arithmetic validation."""
import argparse
import hashlib
import json
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from custom_compiler.quantization.tflite_fixed_point import rewrite, smoke_test


def interpreter_class():
    try:
        from tflite_runtime.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'tflite-runtime'
    except ImportError:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        return Interpreter, OpResolverType, 'ai-edge-litert'


def compare(ref, got, scale):
    assert ref.shape == got.shape and ref.dtype == got.dtype == np.int8, (ref.shape, got.shape, ref.dtype, got.dtype)
    delta=got.astype(np.int32)-ref.astype(np.int32)
    err=np.abs(delta)
    return dict(elements=int(err.size), exact_fraction=float(np.mean(err==0)),
                within_one_fraction=float(np.mean(err<=1)), within_two_fraction=float(np.mean(err<=2)),
                mean_abs_lsb=float(np.mean(err)), p99_abs_lsb=float(np.percentile(err,99)), max_abs_lsb=int(err.max()),
                mean_signed_lsb=float(delta.mean()), mean_abs_dequantized=float(np.mean(err)*scale),
                max_abs_dequantized=float(err.max()*scale))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',choices=['baseline','conv','mul','both'],default='both')
    p.add_argument('--arithmetic',choices=['single','double'],default='double')
    p.add_argument('--skip-smoke',action='store_true')
    p.add_argument('--model',required=True)
    p.add_argument('--frontend-dir',default='runs/yolov8n_int8/02_frontend')
    p.add_argument('--out-dir',required=True)
    p.add_argument('--rounding',choices=['default','UPWARD','TONEAREST'],default='default')
    p.add_argument('--compute-dtype',choices=['default','int64','float32','float64'],default='default')
    p.add_argument('--opt-level',type=int,choices=[0,1,2,3],default=3)
    p.add_argument('--reference',choices=['builtin','ref'],default='builtin')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--input-npy',action='append',default=[],help='Repeatable: preprocessed INT8 input array with exact model shape')
    p.add_argument('--min-within-one',type=float,default=0.99)
    p.add_argument('--max-lsb',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); out=Path(a.out_dir); front=Path(a.frontend_dir)
    if out.resolve()==front.resolve():
        p.error('--out-dir must be separate from the saved frontend directory')
    out.mkdir(parents=True,exist_ok=True)
    report={'status':'PARITY_FAIL','config':vars(a),'cases':[],'thresholds':{'min_within_one':a.min_within_one,'max_lsb':a.max_lsb}}
    try:
        assert a.threads>0 and 0<=a.min_within_one<=1 and a.max_lsb>=0
        imported=json.loads((front/'02_import_report.json').read_text())
        assert imported['status']=='IMPORT_PASS','Run 02a successfully first'
        assert hashlib.sha256(Path(a.model).read_bytes()).hexdigest()==imported['sha256'],'Model SHA256 mismatch'
        assert len(imported['inputs'])==1,'Expected one input'
        inp=imported['inputs'][0]; shape=tuple(inp['shape'])
        assert inp['dtype']=='int8' and len(inp['zero_points'])==1
        Interpreter, Resolver, engine=interpreter_class()
        ref=Interpreter(model_path=a.model,num_threads=a.threads,
                        experimental_op_resolver_type=(Resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES if a.reference=='builtin' else Resolver.BUILTIN_REF))
        ref.allocate_tensors()
        ref_in=ref.get_input_details()[0]
        ref_out={int(d['index']):d for d in ref.get_output_details()}
        assert tuple(ref_in['shape'])==shape and ref_in['dtype']==np.int8
        assert set(ref_out)=={t['index'] for t in imported['outputs']}
        mod=tvm.ir.load_json((front/'02_relay_typed.json').read_text())
        params=relay.load_param_dict((front/'02_relay.params').read_bytes())
        if not a.skip_smoke: smoke_test()
        mod, changes = rewrite(mod,a.variant,a.arithmetic)
        counts=dict(Counter(r['op'] for r in changes))
        expected={'baseline':{},'conv':{'conv_requantize':63},'mul':{'mul':57},'both':{'conv_requantize':63,'mul':57}}[a.variant]
        print('REWRITE_COUNTS',counts,flush=True)
        assert counts==expected,(counts,expected)
        report['rewrite_counts']=counts
        (out/'02f_rewrite_records.json').write_text(json.dumps(changes,indent=2))
        (out/'02f_relay.json').write_text(tvm.ir.save_json(mod))
        (out/'02f_relay.txt').write_text(mod.astext(show_meta_data=False))
        (out/'02f_relay.params').write_bytes(relay.save_param_dict(params))
        print('Reference:',engine,a.reference,'| CPU, default delegates disabled',flush=True)
        print('Configuration:',a.rounding,a.compute_dtype,'opt_level=',a.opt_level,flush=True)
        print('Compiling a temporary LLVM CPU executable for numerical validation...',flush=True)
        # No changes to saved Relay; default build pipeline necessarily runs passes.
        start=time.perf_counter()
        kwargs={}
        if a.rounding!='default':
            kwargs['rounding']=a.rounding
        if a.compute_dtype!='default':
            kwargs['compute_dtype']=a.compute_dtype
        ctx=relay.qnn.op.requantize_config(**kwargs) if kwargs else nullcontext()
        with ctx:
            with tvm.transform.PassContext(opt_level=a.opt_level):
                factory=relay.build(mod,target='llvm',params=params)
        report['cpu_build_seconds']=time.perf_counter()-start
        report.update(reference=engine, target='llvm', opt_level=a.opt_level, rounding=a.rounding, compute_dtype=a.compute_dtype, reference_mode=a.reference, sha256=imported['sha256'])
        rt=graph_executor.GraphModule(factory['default'](tvm.cpu(0)))
        g=json.loads(factory.get_graph_json())
        names=[g['nodes'][i]['name'] for i in g['arg_nodes']]
        candidates=[n for n in names if n not in factory.get_params()]
        assert len(candidates)==1, f'Cannot identify unique graph input: {candidates}'
        name=candidates[0]
        assert rt.get_num_outputs()==len(imported['outputs'])
        rng=np.random.default_rng(a.seed)
        cases=[('zero_real',np.full(shape,inp['zero_points'][0],dtype=np.int8)),
               ('gray',np.zeros(shape,dtype=np.int8)),
               ('random',rng.integers(-128,128,size=shape,dtype=np.int8))]
        for i,path in enumerate(a.input_npy):
            x=np.load(path,allow_pickle=False)
            assert x.dtype==np.int8 and x.shape==shape, f'{path}: expected {shape} int8'
            cases.append((f'real_{i:03d}',np.ascontiguousarray(x)))
        report['user_input_paths']=a.input_npy
        report['runtime_input_name']=name
        all_pass=True
        for case,x in cases:
            ref.set_tensor(ref_in['index'],x); ref.invoke()
            rt.set_input(name,x); rt.run()
            arrays={'input':x}; metrics=[]
            for i,t in enumerate(imported['outputs']):
                expected=ref.get_tensor(t['index'])
                actual=rt.get_output(i).numpy()
                assert list(expected.shape)==t['shape'] and len(t['scales'])==1
                m=compare(expected,actual,t['scales'][0])
                ok=m['within_one_fraction']>=a.min_within_one and m['max_abs_lsb']<=a.max_lsb
                m.update(output_index=i,tflite_tensor=t['index'],name=t['name'],shape=t['shape'],within_threshold=bool(ok))
                all_pass &= bool(ok)
                metrics.append(m)
                arrays[f'tflite_{i}']=expected; arrays[f'tvm_{i}']=actual
                print(f"{case:12s} out {i} {t['shape']}: exact={m['exact_fraction']*100:7.3f}% | <=1={m['within_one_fraction']*100:7.3f}% | MAE={m['mean_abs_lsb']:.4f} LSB | max={m['max_abs_lsb']} | {'PASS' if ok else 'REVIEW'}",flush=True)
            np.savez_compressed(out/f'02f_vectors_{case}.npz',**arrays)
            report['cases'].append({'name':case,'outputs':metrics})
        report['status']='PARITY_PASS' if all_pass else 'PARITY_REVIEW'
    except Exception as exc:
        report['error']=str(exc)
        (out/'02f_parity_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        traceback.print_exc()
    finally:
        (out/'02f_parity_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('\n'+report['status'],flush=True)
    return {'PARITY_PASS':0,'PARITY_REVIEW':2,'PARITY_FAIL':1}[report['status']]

if __name__=='__main__':
    raise SystemExit(main())
