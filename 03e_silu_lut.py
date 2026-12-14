#!/usr/bin/env python3
"""03e: replace complete quantized SiLU chains with target-generated INT8 LUTs.
Requires the already-tested 03d_operator_fusion.py, 03a_graph_passes.py,
02h_verify_real_images.py. No changes to the original TVM checkout.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import time
import traceback
from pathlib import Path
import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load('fusion03d', '03d_operator_fusion.py')
h = load('evaluation02h', '02h_verify_real_images.py')
T = relay.transform
dump = d.dump


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def op(e):
    return e.op.name if isinstance(e, relay.Call) and isinstance(e.op, tvm.ir.Op) else ''


def scalar(e):
    if not isinstance(e, relay.Constant) or e.data.numpy().size != 1:
        raise ValueError('Expected scalar quantization parameter')
    return e.data.numpy().item()


def equal_const(a, b):
    return isinstance(a, relay.Constant) and isinstance(b, relay.Constant) and np.array_equal(a.data.numpy(), b.data.numpy())


def match_silu(c):
    # Require x * Q(sigmoid(DQ(x))) with the same x on both paths,
    # scalar quantization parameters, identical tensor shapes, and INT8 I/O.
    if op(c) != 'qnn.mul' or len(c.args) != 8:
        return None
    for ix, iq in ((0, 1), (1, 0)):
        x, q = c.args[ix], c.args[iq]
        if op(q) != 'qnn.quantize' or len(q.args) != 3:
            continue
        s = q.args[0]
        if op(s) != 'sigmoid' or len(s.args) != 1:
            continue
        dq = s.args[0]
        if op(dq) != 'qnn.dequantize' or len(dq.args) != 3 or not dq.args[0].same_as(x):
            continue
        xt, qt, ct = x.checked_type, q.checked_type, c.checked_type
        if not all(isinstance(t, relay.TensorType) and str(t.dtype) == 'int8' for t in (xt, qt, ct)):
            continue
        shape = tuple(int(z) for z in xt.shape)
        if len(shape) != 4 or tuple(int(z) for z in qt.shape) != shape or tuple(int(z) for z in ct.shape) != shape:
            continue
        if not all(isinstance(z, relay.Constant) and z.data.numpy().size == 1 for z in list(c.args[2:])+list(q.args[1:])+list(dq.args[1:])):
            continue
        if not all(equal_const(c.args[2+2*ix+j], dq.args[1+j]) and equal_const(c.args[2+2*iq+j], q.args[1+j]) for j in (0,1)):
            continue
        return dict(call=c, x=x, q=q, sigmoid=s, dq=dq, ix=ix, iq=iq, shape=shape,
                    qparams=[scalar(v) for v in c.args[2:]])
    return None


def collect(mod):
    found=[]
    def visit(e):
        m=match_silu(e)
        if m is not None: found.append(m)
    relay.analysis.post_order_visit(mod['main'].body, visit)
    return found


def clone(c,args):
    return relay.Call(c.op, list(args), c.attrs)


def isolated(m, x):
    dq=clone(m['dq'], [x, *m['dq'].args[1:]])
    s=clone(m['sigmoid'], [dq])
    q=clone(m['q'], [s, *m['q'].args[1:]])
    args=list(m['call'].args)
    args[m['ix']]=x; args[m['iq']]=q
    return clone(m['call'],args)


def create_tables(matches,target,dev,folder):
    # Compile the exact original scalar-quantized chain, NOT idealized SiLU.
    # All 256 codes in one rank-4 tensor; the chain is elementwise.
    x=relay.var('lut_codes',shape=(1,1,1,256),dtype='int8')
    mm=T.InferType()(tvm.IRModule.from_expr(relay.Function([x],relay.Tuple([isolated(m,x) for m in matches]))))
    assert all(tuple(int(z) for z in t.shape)==(1,1,1,256) and str(t.dtype)=='int8' for t in mm['main'].ret_type.fields)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'table_generator_relay.txt').write_text(mm.astext(show_meta_data=False))
    (folder/'table_generator_relay.json').write_text(tvm.ir.save_json(mm))
    t0=time.perf_counter()
    with tvm.transform.PassContext(opt_level=3):
        fac=relay.build(mm,target=target)
    rt=graph_executor.GraphModule(fac['default'](dev))
    assert rt.get_num_outputs()==len(matches)
    codes=np.arange(-128,128,dtype=np.int16).astype(np.int8).reshape(1,1,1,256)
    rt.set_input('lut_codes',codes); rt.run(); dev.sync()
    tables=[]
    for i in range(len(matches)):
        a=rt.get_output(i).numpy()
        assert a.shape==codes.shape and a.dtype==np.int8
        tables.append(a.reshape(256).copy())
    tables=np.stack(tables)
    np.save(folder/'tables_int8.npy',tables)
    rows=[]
    for i,(m,t) in enumerate(zip(matches,tables)):
        rows.append(dict(index=i,shape=m['shape'],qparams=m['qparams'],input_argument=m['ix'],
                         table_sha256=hashlib.sha256(t.tobytes()).hexdigest(),min=int(t.min()),max=int(t.max()),
                         samples={str(k):int(t[k+128]) for k in (-128,-64,0,64,127)}))
    print('LUT_GENERATED',len(matches),'tables, unique',len({t.tobytes() for t in tables}),
          'bytes',tables.nbytes,'seconds',round(time.perf_counter()-t0,3),flush=True)
    dump(folder/'table_inventory.json',rows)
    return tables


class RewriteSiLU(relay.ExprMutator):
    def __init__(self,matches,tables):
        super().__init__()
        self.replacements={m['call']:(m['x'],t) for m,t in zip(matches,tables)}
        self.constants={}; self.count=0
    def visit_call(self,call):
        if call not in self.replacements:
            return super().visit_call(call)
        x, table=self.replacements[call]
        x=self.visit(x)
        key=table.tobytes()
        if key not in self.constants:
            self.constants[key]=relay.const(table,dtype='int8')
        index=relay.add(relay.cast(x,'int32'),relay.const(128,'int32'))
        self.count+=1
        # Bounds proven: INT8 + 128 is always in [0,255].
        return relay.take(self.constants[key],index,axis=0,mode='fast')


def rewrite(mod,matches,tables):
    mut=RewriteSiLU(matches,tables)
    def transform(fn,mod,ctx):
        return mut.visit(fn)
    p=relay.transform.function_pass(transform,opt_level=1,name='ReplaceQuantizedSiLUWithLUT')
    with tvm.transform.PassContext(opt_level=3):
        result=T.InferType()(p(mod))
    assert mut.count==len(matches),(mut.count,len(matches))
    assert tvm.ir.structural_equal(mod['main'].checked_type,result['main'].checked_type)
    return result,mut.count,len(mut.constants)


def is_float(dtype):
    return str(dtype).startswith(('float','bfloat'))


def workload(mod):
    rows=[]
    def visit(c):
        if op(c) != 'qnn.conv2d': return
        assert str(c.attrs.data_layout)=='NHWC' and str(c.attrs.kernel_layout)=='HWIO'
        ds=[int(v) for v in c.args[0].checked_type.shape]
        ws=[int(v) for v in c.args[1].checked_type.shape]
        ys=[int(v) for v in c.checked_type.shape]
        g=int(c.attrs.groups)
        assert len(ds)==len(ws)==len(ys)==4 and ws[2]*g==ds[3] and ws[3]==ys[3]
        mac=int(np.prod(ys,dtype=np.int64))*ws[0]*ws[1]*ws[2]
        rows.append(dict(index=len(rows),data_shape=ds,weight_shape=ws,output_shape=ys,groups=g,macs=mac,ops_2_per_mac=2*mac))
    relay.analysis.post_order_visit(mod['main'].body,visit)
    assert len(rows)==63
    mac=sum(x['macs'] for x in rows); gops=2*mac/1e9
    return dict(conv_layers=len(rows),conv_macs=mac,conv_ops=2*mac,conv_gops=gops,
                convention='dense logical convolution MACs; one MAC = two operations; excludes non-conv ops, padding overhead, transfers and postprocessing',
                estimates=[dict(tops=t,efficiency=eta,compute_only_ms=gops/(t*eta)) for t in (0.5,1,2,4,8,16,32) for eta in (1.0,0.5,0.25)],layers=rows)


def wide(dtype):
    return str(dtype).startswith(('int16','uint16','int64','uint64'))


def device_audit(tracer,graph,lower):
    # Audit the device-only LowerIntrin snapshot, not host packed API wrappers.
    result=dict(status='DEVICE_TIR_UNKNOWN',functions=[],float_expr_count=None,float_buffer_count=None)
    names={n['attrs']['func_name'] for n in graph['nodes'] if n['op']=='tvm_op' and n['attrs']['func_name']!='__nop'}
    result['graph_float_tensor_entries']=[i for i,t in enumerate(graph['attrs']['dltype'][1]) if is_float(t)]
    result['graph_tensor_dtypes']=dict(collections.Counter(graph['attrs']['dltype'][1]))
    result['graph_wide_tensor_entries']=[i for i,t in enumerate(graph['attrs']['dltype'][1]) if wide(t)]
    result['graph_other_tensor_entries']=[i for i,t in enumerate(graph['attrs']['dltype'][1]) if t not in ('int8','int32')]
    result['graph_device_types']=sorted(set(graph['attrs'].get('device_index',[None,[]])[1]))
    result['graph_interface_status']='INT8_INT32_GRAPH' if not result['graph_other_tensor_entries'] and result['graph_device_types']==[2] else 'GRAPH_DTYPE_REVIEW'
    result['strict_width_status']='UNKNOWN'
    candidates=[m for k,(_,m) in tracer.snapshots.items() if k.split('.')[-1]=='LowerIntrin']
    if not candidates: return result
    m=candidates[-1]
    for g,f in m.functions.items():
        if not isinstance(f,tvm.tir.PrimFunc): continue
        attrs=f.attrs
        sym=str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
        if not any(sym==n or sym.startswith(n+'_kernel') for n in names): continue
        tg=attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        if tg is not None and tg.kind.name!='cuda': continue
        if tg is None and '_kernel' not in sym: continue
        types=collections.Counter(); flops=collections.Counter(); buffers=set(); wide_buffers=set(); wide_nodes=collections.Counter(); intrin=collections.Counter()
        def add_buffer(b):
            if is_float(b.dtype): buffers.add((str(b.name),str(b.dtype)))
            if wide(b.dtype): wide_buffers.add((str(b.name),str(b.dtype)))
        for b in f.buffer_map.values(): add_buffer(b)
        def visit(node):
            if isinstance(node,tvm.ir.PrimExpr):
                dt=str(node.dtype); types[dt]+=1
                if is_float(dt): flops[type(node).__name__]+=1
                if wide(dt): wide_nodes[dt+':'+type(node).__name__]+=1
                if isinstance(node,tvm.tir.Call): intrin[str(node.op)]+=1
            if isinstance(node,(tvm.tir.BufferLoad,tvm.tir.BufferStore)): add_buffer(node.buffer)
            if isinstance(node,tvm.tir.Allocate):
                if is_float(node.dtype): buffers.add((str(node.buffer_var.name),str(node.dtype)))
                if wide(node.dtype): wide_buffers.add((str(node.buffer_var.name),str(node.dtype)))
        tvm.tir.stmt_functor.post_order_visit(f.body,visit)
        result['functions'].append(dict(symbol=sym,dtypes=dict(types),float_expr_types=dict(flops),float_buffers=sorted(buffers),wide_buffers=sorted(wide_buffers),wide_expr_types=dict(wide_nodes),intrinsics=dict(intrin)))
    funcs=result['functions']; n_cuda=sum(s.get('global_kernel_definitions',0) for s in lower['cuda_sources'])
    result.update(device_primfuncs=len(funcs),cuda_kernel_definitions=n_cuda,
                  float_expr_count=sum(sum(f['float_expr_types'].values()) for f in funcs),
                  float_buffer_count=sum(len(f['float_buffers']) for f in funcs),
                  float_functions=sum(bool(f['float_expr_types'] or f['float_buffers']) for f in funcs),
                  wide_expr_count=sum(sum(f['wide_expr_types'].values()) for f in funcs),
                  wide_buffer_count=sum(len(f['wide_buffers']) for f in funcs),
                  wide_functions=sum(bool(f['wide_expr_types'] or f['wide_buffers']) for f in funcs))
    # Require coverage of each graph function plus agreement with CUDA source count.
    covered={n for n in names if any(f['symbol']==n or f['symbol'].startswith(n+'_kernel') for f in funcs)}
    result['covered_graph_functions']=len(covered); result['expected_graph_functions']=len(names)
    if not funcs or covered!=names or not n_cuda or len(funcs)!=n_cuda:
        return result
    result['status']='INTEGER_DEVICE_TIR' if not (result['float_expr_count'] or result['float_buffer_count'] or result['graph_float_tensor_entries']) and result['graph_device_types']==[2] else 'FLOAT_REMAINS'
    result['strict_width_status']='WIDE_TYPES_REMAIN' if result['wide_expr_count'] or result['wide_buffer_count'] or result['graph_wide_tensor_entries'] else 'NO_INT16_INT64_NODES_DETECTED'
    result['graph_interface_status']='INT8_INT32_GRAPH' if not result['graph_other_tensor_entries'] and result['graph_device_types']==[2] else 'GRAPH_DTYPE_REVIEW'
    result['note']='TIR node counts are static, include indexing/casts and do not prove machine instruction widths. Host ABI excluded. FP32/INT64 inside kernels are reported, not silently removed.'
    return result


def build(mod,folder,target,dev):
    folder.mkdir(parents=True,exist_ok=True)
    d.record(mod,folder,'input_relay',True)
    (folder/'input_relay.params').write_bytes(relay.save_param_dict({}))
    tracer=d.FusionTrace(folder/'build_passes')
    t0=time.perf_counter()
    try:
        with tvm.transform.PassContext(opt_level=3,instruments=[tracer]):
            fac=relay.build(mod,target=target)
    finally:
        dump(folder/'build_pass_trace.json',tracer.rows)
    seconds=time.perf_counter()-t0
    graph=json.loads(fac.get_graph_json()); dump(folder/'graph.json',graph)
    lower=d.export_lowered(fac,tracer,folder,graph)
    assert tracer.fused is not None
    fused=tracer.fused
    audit=device_audit(tracer,graph,lower)
    dump(folder/'device_dtype_audit.json',audit)
    print('DEVICE_DTYPE',json.dumps({k:v for k,v in audit.items() if k!='functions'}),flush=True)
    weights=fac.get_params()
    names=[graph['nodes'][i]['name'] for i in graph['arg_nodes'] if graph['nodes'][i]['name'] not in weights]
    assert len(names)==1
    # Export the actual library, runtime graph and params, then re-load them
    # so both 03e and 03f test the same saved artifact.
    fac.get_lib().export_library(str(folder/'model.so'))
    (folder/'model.params').write_bytes(relay.save_param_dict(weights))
    files=['model.so','model.params','graph.json','input_relay.json','input_relay.params','device_dtype_audit.json','lowered/lowering_report.json']
    manifest={p:sha_file(folder/p) for p in files}
    dump(folder/'artifact_hashes.json',manifest)
    calls=[n for n in graph['nodes'] if n['op']=='tvm_op']
    groups=fused['groups']
    summary=dict(build_seconds=seconds,runtime_input=names[0],graph_nodes=len(graph['nodes']),tvm_op_nodes=len(calls),
                 unique_functions=len({n['attrs']['func_name'] for n in calls}),relay_calls=fused['op_calls'],
                 relay_fp32_ops={k:v for k,v in fused['operator_output_dtype_counts'].items() if k.endswith(':float32')},
                 conv_dtype_layout_counts=fused['conv_dtype_layout_counts'],groups=len(groups),
                 conv_take_groups=sum('nn.conv2d' in g['operators'] and 'take' in g['operators'] for g in groups),
                 conv_sigmoid_groups=sum('nn.conv2d' in g['operators'] and 'sigmoid' in g['operators'] for g in groups),
                 compiled_parameter_bytes=sum(int(np.prod(tuple(v.shape)))*np.dtype(str(v.dtype)).itemsize for v in weights.values()),
                 lowering_status=lower['status'],device_audit={k:v for k,v in audit.items() if k!='functions'},artifact_hashes=manifest)
    dump(folder/'build_summary.json',summary)
    return summary


def load_artifact(folder,dev,expected_hashes):
    actual=json.loads((folder/'artifact_hashes.json').read_text())
    assert actual==expected_hashes, 'Artifact manifest changed'
    for name,sha in actual.items(): assert sha_file(folder/name)==sha, f'Artifact changed: {name}'
    g=(folder/'graph.json').read_text(); params=(folder/'model.params').read_bytes()
    rt=graph_executor.create(g,tvm.runtime.load_module(str(folder/'model.so')),dev)
    rt.load_params(params)
    summary=json.loads((folder/'build_summary.json').read_text())
    return rt,summary['runtime_input']


def context(a):
    front=Path(a.frontend_dir); info=json.loads((front/'02_import_report.json').read_text())
    sha=sha_file(a.model); assert sha==info['sha256'] and info['status']=='IMPORT_PASS'
    assert tvm.__version__.startswith('0.19'),tvm.__version__
    inp=info['inputs'][0]; meta=info['outputs']
    assert inp['shape']==[1,640,640,3] and inp['dtype']=='int8'
    assert [m['shape'] for m in meta]==[[1,2,8400],[1,64,8400]] and all(m['dtype']=='int8' for m in meta)
    tg=tvm.target.Target(a.cuda_target); assert tg.kind.name=='cuda' and not tg.libs
    dev=tvm.cuda(a.device_id); assert dev.exist
    return front,sha,inp,meta,tg,dev


def prepare_x(im,inp):
    rgb,geom=h.letterbox(im)
    x=np.clip(np.rint((rgb.astype(np.float32)/255)/inp['scales'][0])+inp['zero_points'][0],-128,127).astype(np.int8)[None]
    return x,geom


def run(model,x,dev,meta):
    rt,name=model; rt.set_input(name,x); dev.sync()
    t=time.perf_counter(); rt.run(); dev.sync(); ms=(time.perf_counter()-t)*1000
    raw=[rt.get_output(i).numpy() for i in range(rt.get_num_outputs())]
    assert len(raw)==len(meta) and all(z.dtype==np.int8 and list(z.shape)==m['shape'] for z,m in zip(raw,meta))
    return raw,ms


def benchmark(models,x,dev,a):
    samples={v:[] for v in models}; names=list(models)
    for rt,name in models.values():
        rt.set_input(name,x)
        for _ in range(a.warmup): rt.run()
        dev.sync()
    for i in range(a.benchmark_repeat):
        for v in names if i%2==0 else names[::-1]:
            rt,_=models[v]; dev.sync(); t=time.perf_counter()
            for _ in range(a.benchmark_number): rt.run()
            dev.sync(); samples[v].append(1000*(time.perf_counter()-t)/a.benchmark_number)
    return {v:dict(median_ms=float(np.median(s)),mean_ms=float(np.mean(s)),samples_ms=s) for v,s in samples.items()}


def deltas(m,b,names):
    return dict(mAP50=m['mAP50']-b['mAP50'],mAP50_95=m['mAP50_95']-b['mAP50_95'],
                **{n+'_'+k:m['per_class'][n][k]-b['per_class'][n][k] for n in names for k in ('AP50','AP50_95')})


def evaluate(models,inp,meta,dev,a,out,tflite=False):
    import cv2
    cv2.setNumThreads(1)
    root=Path(a.images); lr=Path(a.labels)
    all_paths=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    if a.manifest:
        paths=[root/x for x in Path(a.manifest).read_text().splitlines() if x.strip()]
        assert len(paths)==len(set(paths)) and all(p.is_file() and p.resolve().is_relative_to(root.resolve()) for p in paths)
        if a.limit: assert len(paths)==a.limit
    elif a.limit and a.limit<len(all_paths):
        paths=[all_paths[i] for i in sorted(np.random.default_rng(a.seed).choice(len(all_paths),a.limit,replace=False))]
    else: paths=all_paths
    assert paths
    if getattr(a,'expected_images',0): assert len(paths)==a.expected_images,(len(paths),a.expected_images)
    assert all((lr/p.relative_to(root).with_suffix('.txt')).is_file() for p in paths),'Missing labels'
    (out/'image_manifest.txt').write_text('\n'.join(str(p.relative_to(root)) for p in paths)+'\n')
    ref=None
    if tflite:
        from tflite_runtime.interpreter import Interpreter,OpResolverType
        ref=Interpreter(model_path=a.model,num_threads=a.threads,experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        ref.allocate_tensors(); ri=ref.get_input_details()[0]
        assert list(ri['shape'])==inp['shape'] and ri['dtype']==np.int8
        assert {int(t['index']) for t in ref.get_output_details()}=={m['index'] for m in meta}
    names=list(models); variants=names+(['tflite'] if tflite else [])
    gt=dict(info={},licenses=[],images=[],annotations=[],categories=[dict(id=i+1,name=n) for i,n in enumerate(a.names)])
    detections={v:[] for v in variants}; timings={v:[] for v in variants}
    sums={v:[dict(n=0,abs=0,exact=0,max=0) for _ in meta] for v in variants}
    for i,p in enumerate(paths,1):
        im=cv2.imread(str(p)); assert im is not None,p
        hh,ww=im.shape[:2]; gt['images'].append(dict(id=i,file_name=str(p.relative_to(root)),height=hh,width=ww))
        for ann in h.read_labels(lr/p.relative_to(root).with_suffix('.txt'),ww,hh):
            gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=i,**ann))
        x,geom=prepare_x(im,inp)
        outputs={v:run(models[v],x,dev,meta) for v in (names if i%2 else names[::-1])}
        if ref is not None:
            ref.set_tensor(ri['index'],x); t=time.perf_counter(); ref.invoke(); ms=(time.perf_counter()-t)*1000
            outputs['tflite']=([ref.get_tensor(m['index']) for m in meta],ms)
        base=outputs['baseline'][0]
        for v,(raw,ms) in outputs.items():
            timings[v].append(ms)
            for j,(z,r) in enumerate(zip(raw,base)):
                assert z.dtype==r.dtype and z.shape==r.shape
                e=np.abs(z.astype(np.int32)-r.astype(np.int32)); st=sums[v][j]
                st['n']+=e.size; st['abs']+=int(e.sum()); st['exact']+=int((e==0).sum()); st['max']=max(st['max'],int(e.max()))
            detections[v].extend(dict(image_id=i,**item) for item in h.decode(raw,meta,geom,a.conf,a.nms_iou,a.max_det))
        if i==1 or i%25==0 or i==len(paths): print(f'REAL {i}/{len(paths)}',flush=True)
    assert {ann['category_id'] for ann in gt['annotations']}=={1,2}
    dump(out/'ground_truth.json',gt)
    results={}
    for v in variants:
        dump(out/f'{v}_detections.json',detections[v])
        results[v]=dict(accuracy=h.eval_coco(gt,detections[v],a.max_det,a.names),run_median_ms=float(np.median(timings[v])),
                        run_p90_ms=float(np.percentile(timings[v],90)),tensor_vs_baseline=[dict(mae_lsb=s['abs']/s['n'],exact_pct=100*s['exact']/s['n'],max_lsb=s['max']) for s in sums[v]])
    for v in variants:
        r=results[v]; r['delta_vs_baseline_pp']=deltas(r['accuracy'],results['baseline']['accuracy'],a.names)
        if tflite: r['delta_vs_tflite_pp']=deltas(r['accuracy'],results['tflite']['accuracy'],a.names)
        r['task_status']='REFERENCE' if v=='baseline' and not tflite or v=='tflite' else 'WITHIN_TOLERANCE' if min(r['delta_vs_baseline_pp'].values())>=-a.max_map_drop and (not tflite or min(r['delta_vs_tflite_pp'].values())>=-a.max_map_drop) else 'TASK_REVIEW'
        print('RESULT',v,json.dumps(r),flush=True)
    return results,len(paths)


def common_args(p):
    p.add_argument('--model',required=True); p.add_argument('--frontend-dir',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--images',required=True); p.add_argument('--labels',required=True); p.add_argument('--names',nargs=2,default=['head','person'])
    p.add_argument('--manifest'); p.add_argument('--limit',type=int,default=200); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--conf',type=float,default=.001); p.add_argument('--nms-iou',type=float,default=.7); p.add_argument('--max-det',type=int,default=300)
    p.add_argument('--max-map-drop',type=float,default=.5); p.add_argument('--cuda-target',default='cuda -arch=sm_86'); p.add_argument('--device-id',type=int,default=0)
    p.add_argument('--warmup',type=int,default=10); p.add_argument('--benchmark-number',type=int,default=20); p.add_argument('--benchmark-repeat',type=int,default=5)


def main():
    p=argparse.ArgumentParser(description=__doc__); common_args(p); p.add_argument('--expected-silu',type=int,default=57); p.add_argument('--threads',type=int,default=4); a=p.parse_args()
    assert a.limit==200 and a.manifest, 'Use the same 200-image manifest as 03a–03d'
    a.expected_images=200
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    front,sha,inp,meta,target,dev=context(a)
    params=relay.load_param_dict((front/'02_relay.params').read_bytes())
    mod=T.InferType()(tvm.ir.load_json((front/'02_relay_typed.json').read_text()))
    expected=d.signature(mod,params)
    mod=T.InferType()(tvm.IRModule.from_expr(relay.build_module.bind_params_by_name(mod['main'],params)))
    assert d.signature(mod,{})==expected and len(mod['main'].params)==1
    cost=workload(mod); dump(out/'workload.json',cost)
    print('WORKLOAD',json.dumps({k:v for k,v in cost.items() if k not in ('layers','estimates')}),flush=True)
    matches=collect(mod); print('SILU_MATCHES',len(matches),flush=True)
    assert len(matches)==a.expected_silu, 'Unexpected SiLU coverage; no silent partial rewrite'
    tables=create_tables(matches,target,dev,out/'lut')
    candidate,n,unique=rewrite(mod,matches,tables)
    assert d.signature(candidate,{})==expected
    before=d.stats(mod); after=d.stats(candidate)
    assert after['ops'].get('sigmoid',0)==0 and after['ops'].get('qnn.mul',0)==0 and after['ops'].get('take',0)==n
    assert after['ops'].get('qnn.conv2d',0)==before['ops'].get('qnn.conv2d',0)==63
    report=dict(status='RUNNING',config=vars(a),sha256=sha,tvm=tvm.__version__,target=str(target),gpu=dev.device_name,
                workload=cost,lut=dict(replaced=n,unique_tables=unique,stored_table_bytes=unique*256,source='original isolated QNN chain evaluated on target CUDA',before=before['ops'],after=after['ops']),builds={})
    dump(out/'03e_report.json',report)
    models={}
    for v,m in [('baseline',mod),('silu_lut',candidate)]:
        try:
            b=build(m,out/v,target,dev); report['builds'][v]=b
            models[v]=load_artifact(out/v,dev,b['artifact_hashes'])
        except Exception:
            folder=out/v; folder.mkdir(exist_ok=True); (folder/'error.txt').write_text(traceback.format_exc()); report['status']='BUILD_FAILED'; dump(out/'03e_report.json',report); raise
        dump(out/'03e_report.json',report)
    x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
    cases=[x,np.zeros_like(x),np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8)]
    smoke=[]
    for z in cases:
        r,_=run(models['baseline'],z,dev,meta); s,_=run(models['silu_lut'],z,dev,meta)
        smoke.append([int(np.abs(v.astype(np.int32)-w.astype(np.int32)).max()) for v,w in zip(r,s)])
    report['smoke_max_lsb']=smoke; print('SMOKE_MAX_LSB',smoke,flush=True)
    report['benchmark']=benchmark(models,x,dev,a)
    print('INTERLEAVED_BENCH',json.dumps(report['benchmark']),flush=True)
    report['results'],report['images']=evaluate(models,inp,meta,dev,a,out,tflite=True)
    report['evaluation_hashes']={k:sha_file(out/k) for k in ('image_manifest.txt','ground_truth.json','baseline_detections.json','silu_lut_detections.json','tflite_detections.json')}
    for v in models:
        report['results'][v]['effective_conv_tops_real']=cost['conv_gops']/report['results'][v]['run_median_ms']
        report['results'][v]['effective_conv_tops_fixed']=cost['conv_gops']/report['benchmark'][v]['median_ms']
    b=report['builds']['silu_lut']; r=report['results']['silu_lut']
    ok=r['task_status']=='WITHIN_TOLERANCE' and not b['relay_fp32_ops'] and b['device_audit'].get('graph_interface_status')=='INT8_INT32_GRAPH' and b['conv_dtype_layout_counts']=={'nn.conv2d NHWC / HWIO : int8 x int8 -> int32':63}
    report['status']='LUT_PILOT_PASS' if ok else 'LUT_PILOT_REVIEW'
    report['integer_status']=b['device_audit']['status']
    dump(out/'03e_report.json',report)
    print(report['status'],report['integer_status'],flush=True)
    if not ok: raise SystemExit(2)


if __name__=='__main__': main()
