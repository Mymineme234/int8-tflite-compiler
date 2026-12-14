#!/usr/bin/env python3
"""03d: CUDA NHWC fusion-depth experiment, TVM 0.19.0.
Compare native fusion and constrained fusion; capture actual Relay/TIR/CUDA artifacts.
Requires 03a_graph_passes.py and 02h_verify_real_images.py beside this file.
"""
import argparse, collections, hashlib, importlib.util, json, time, traceback
from pathlib import Path
import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor

def load_helper():
    path=Path(__file__).with_name("03a_graph_passes.py")
    spec=importlib.util.spec_from_file_location("audit03a",path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

a3=load_helper()
dump,stats,signature,helpers=a3.dump,a3.stats,a3.signature,a3.helpers
T=relay.transform

def tensor_type(expr):
    try:
        t=expr.checked_type
        if isinstance(t,relay.TensorType):
            return dict(shape=[int(x) for x in t.shape],dtype=str(t.dtype))
    except (ValueError, TypeError, tvm.error.TVMError):
        pass
    return None

def layout_inventory(mod):
    base=stats(mod)
    convs=[]; transforms=[]; const=collections.Counter()
    def visit(e):
        if isinstance(e,relay.Constant):
            const[str(e.data.dtype)]+=int(np.prod(tuple(e.data.shape),dtype=np.int64))*np.dtype(str(e.data.dtype)).itemsize
        if not isinstance(e,relay.Call) or not isinstance(e.op,tvm.ir.Op):
            return
        name=e.op.name
        if "conv2d" in name and len(e.args)>=2:
            convs.append(dict(op=name,data_layout=str(getattr(e.attrs,"data_layout","")),
                kernel_layout=str(getattr(e.attrs,"kernel_layout","")),
                out_layout=str(getattr(e.attrs,"out_layout","")),
                data=tensor_type(e.args[0]),weight=tensor_type(e.args[1]),output=tensor_type(e)))
        if name in ("transpose","layout_transform"):
            t=tensor_type(e)
            nbytes=None if t is None else int(np.prod(t["shape"],dtype=np.int64))*np.dtype(t["dtype"]).itemsize
            axes=getattr(e.attrs,"axes",None)
            transforms.append(dict(op=name,axes=None if axes is None else [int(x) for x in axes],
                src_layout=str(getattr(e.attrs,"src_layout","")),
                dst_layout=str(getattr(e.attrs,"dst_layout","")),
                input=tensor_type(e.args[0]),output=t,
                depends_on_vars=bool(relay.analysis.free_vars(e.args[0])),
                output_bytes=nbytes))
    relay.analysis.post_order_visit(mod["main"].body,visit)
    combo=collections.Counter()
    for c in convs:
        combo["{} {} / {} : {} x {} -> {}".format(c["op"],c["data_layout"],c["kernel_layout"],
            (c["data"] or {}).get("dtype","?"),(c["weight"] or {}).get("dtype","?"),(c["output"] or {}).get("dtype","?"))]+=1
    base.update(conv_inventory=convs,conv_dtype_layout_counts=dict(combo),
                transform_inventory=transforms,constant_bytes_by_dtype=dict(const),
                constant_bytes=sum(const.values()),
                variable_dependent_transform_output_bytes=sum(t["output_bytes"] or 0 for t in transforms if t["depends_on_vars"]))
    return base

def record(mod,folder,name,full=False):
    folder.mkdir(parents=True,exist_ok=True)
    s=layout_inventory(mod)
    dump(folder/(name+".stats.json"),s)
    (folder/(name+".txt")).write_text(mod.astext(show_meta_data=False))
    if full: (folder/(name+".json")).write_text(tvm.ir.save_json(mod))
    print(f"LAYOUT {folder.name}/{name}: calls={s['op_calls']} qnn={s['qnn_calls']} "
          f"transpose={s['ops'].get('transpose',0)} layout_transform={s['ops'].get('layout_transform',0)} "
          f"groups={s['primitive_group_calls']} constants={s['constant_bytes']} "
          f"variable_transform_output_bytes={s['variable_dependent_transform_output_bytes']}",flush=True)
    print("  CONV_DTYPES_LAYOUT",json.dumps(s["conv_dtype_layout_counts"]),flush=True)
    return s

@tvm.instrument.pass_instrument
class LayoutTrace:
    def __init__(self,folder):
        self.folder=folder; self.rows=[]
    def run_after_pass(self,mod,info):
        name=str(info.name).split(".")[-1]
        if name not in {"QnnLegalize","QnnCanonicalize","QnnCanonicalizeOps","AlterOpLayout","FuseOps"}: return
        if not any(g.name_hint=="main" for g in mod.get_global_vars()) or not isinstance(mod["main"],relay.Function): return
        s=record(mod,self.folder,f"{len(self.rows):02d}_{name}")
        self.rows.append(dict(pass_name=str(info.name),stats=s))

def prepare(mod,params,variant,target,folder,expected):
    # Bind identically for both GPU layout candidates.
    if variant=="cpu_reference":
        record(mod,folder,"input_relay",True)
        return mod,params
    m=T.InferType()(tvm.IRModule.from_expr(relay.build_module.bind_params_by_name(mod["main"],params)))
    assert signature(m,{})==expected
    s=record(m,folder,"00_bound")
    n=s["ops"].get("qnn.conv2d",0)
    assert n>0
    if variant=="cuda_nchw":
        with target,tvm.transform.PassContext(opt_level=3):
            m=T.ConvertLayout({"qnn.conv2d":["NCHW","OIHW"],"nn.conv2d":["NCHW","OIHW"]})(m)
            m=T.InferType()(m)
            s=record(m,folder,"01_converted")
            assert s["layouts"].get("qnn.conv2d:NCHW/OIHW",0)==n, "Not all QNN convolutions converted to NCHW/OIHW"
            m=T.FoldConstant(fold_qnn=False)(m)
            m=T.SimplifyExpr()(m)
            m=T.InferType()(m)
    # No manual QNN Legalize for either GPU candidate.
    assert signature(m,{})==expected
    assert len(m["main"].params)==1
    s=record(m,folder,"input_relay",True)
    assert s["ops"].get("qnn.conv2d",0)==n, "QNN convolutions lost before target legalization"
    return m,{}

@tvm.instrument.pass_instrument
class FusionTrace:
    def __init__(self, folder):
        self.folder=folder; self.rows=[]; self.snapshots={}; self.fused=None
    def run_after_pass(self,mod,info):
        name=str(info.name); leaf=name.split('.')[-1]
        if leaf in {"QnnLegalize","QnnCanonicalize","AlterOpLayout","FuseOps"}:
            if any(g.name_hint=="main" for g in mod.get_global_vars()) and isinstance(mod["main"],relay.Function):
                s=record(mod,self.folder,f"{len(self.rows):02d}_{leaf}")
                by_dtype=collections.Counter()
                def visit(e):
                    if isinstance(e,relay.Call) and isinstance(e.op,tvm.ir.Op):
                        typ=tensor_type(e)
                        if typ: by_dtype[e.op.name+':'+typ['dtype']]+=1
                relay.analysis.post_order_visit(mod['main'].body,visit)
                s['operator_output_dtype_counts']=dict(by_dtype)
                self.rows.append(dict(pass_name=name,stats=s))
                if leaf=="FuseOps":
                    self.fused=s
                    print('FP32_RELAY_OPS',json.dumps({k:v for k,v in by_dtype.items() if k.endswith(':float32')}),flush=True)
        # Capture the actual TIR seen by the compiler, not a separate TE example.
        # Retain the largest module per stage; avoid incidental single-function
        # constant-folding compilations when the real graph has many functions.
        if leaf not in {"LowerTE","StorageRewrite","SplitHostDevice","MakePackedAPI","LowerDeviceKernelLaunch","LowerTVMBuiltin","LowerIntrin","LowerWarpMemory","LowerThreadAllreduce","BindTarget"}: return
        funcs={g:f for g,f in mod.functions.items() if isinstance(f,tvm.tir.PrimFunc)}
        if not funcs: return
        # Preserve original module (including attributes); may be mixed Relay/TIR.
        old=self.snapshots.get(name)
        if old is None or len(funcs)>=old[0]: self.snapshots[name]=(len(funcs),mod)

def export_lowered(fac,tracer,folder,graph):
    folder=folder/'lowered'; folder.mkdir(exist_ok=True)
    out=dict(tir_snapshots=[],cuda_sources=[],errors=[])
    graph_names={n.get('attrs',{}).get('func_name') for n in graph['nodes'] if n['op']=='tvm_op'}-{None,'__nop'}
    # GraphExecutorFactoryModule in TVM 0.19 does not expose lowered_ir_mods.
    # The instrumentation above captures actual modules, with a metadata fallback.
    snapshots=dict(tracer.snapshots)
    try:
        fs={}
        for _,info in fac.function_metadata.items():
            for _,f in info.tir_primfuncs.items():
                if isinstance(f,tvm.tir.PrimFunc):
                    sym=str(f.attrs['global_symbol']) if f.attrs is not None and 'global_symbol' in f.attrs.keys() else None
                    if sym: fs[sym]=f
        if fs: snapshots['function_metadata']=(len(fs),tvm.IRModule(fs))
    except Exception as e: out['errors'].append('metadata fallback: '+str(e))
    for i,(name,(n,m)) in enumerate(snapshots.items()):
        try:
            funcs={g:f for g,f in m.functions.items() if isinstance(f,tvm.tir.PrimFunc)}
            syms=[]; matched=[]; types=collections.Counter(); fp=[]
            for g,f in funcs.items():
                sym=str(f.attrs['global_symbol']) if f.attrs is not None and 'global_symbol' in f.attrs.keys() else str(g.name_hint)
                syms.append(sym)
                if any(sym==x or sym.startswith(x+'_kernel') for x in graph_names): matched.append(sym)
                def visit(node):
                    if isinstance(node,tvm.ir.PrimExpr):
                        dt=str(node.dtype); types[dt]+=1
                tvm.tir.stmt_functor.post_order_visit(f.body,visit)
            if not matched: continue
            stem=f'{i:02d}_'+''.join(c if c.isalnum() else '_' for c in name)
            # Keep the original module attributes/functions for reproducibility.
            (folder/(stem+'.json')).write_text(tvm.ir.save_json(m))
            try: text=m.script()
            except Exception: text=m.astext(show_meta_data=False)
            (folder/(stem+'.tir')).write_text(text)
            out['tir_snapshots'].append(dict(pass_name=name,file=stem+'.tir',primfuncs=n,matched_graph_symbols=len(matched),symbols=syms,expression_dtype_counts=dict(types)))
        except Exception as e: out['errors'].append(name+': '+str(e))
    # CUDA module source retained by TVM, if available. PTX only if actual PTX.
    pending=[fac.get_lib()]; idx=0
    import re
    while pending:
        lib=pending.pop(); pending.extend(lib.imported_modules)
        if lib.type_key!='cuda': continue
        item=dict(index=idx); idx+=1
        for fmt in ('cu','ptx'):
            try:
                text=lib.get_source(fmt)
                if not isinstance(text,str) or not text.strip(): continue
                if fmt=='ptx' and not ('.version' in text and '.target' in text): continue
                if fmt=='cu' and '.version' in text and '.target' in text: continue
                fn=f'device_{item["index"]}.{fmt}'; (folder/fn).write_text(text)
                item[fmt]=fn
                if fmt=='cu': item['global_kernel_definitions']=len(re.findall(r'__global__[^;{]*\{',text))
            except Exception as e: out['errors'].append(fmt+': '+str(e))
        out['cuda_sources'].append(item)
    out['status']='TIR_EXPORTED' if out['tir_snapshots'] else 'TIR_NOT_CAPTURED'
    dump(folder/'lowering_report.json',out)
    print('LOWERING',out['status'],'snapshots=',len(out['tir_snapshots']),'cuda_modules=',len(out['cuda_sources']),flush=True)
    return out

def build(mod,params,folder,target,dev,benchmark_number,benchmark_repeat,depth):
    tracer=FusionTrace(folder/"build_passes")
    config={} if depth is None else {"relay.FuseOps.max_depth":depth}
    start=time.perf_counter()
    try:
        with tvm.transform.PassContext(opt_level=3,config=config,instruments=[tracer]):
            fac=relay.build(mod,target=target,params=params)
    finally:
        if tracer is not None: dump(folder/"build_pass_trace.json",tracer.rows)
    sec=time.perf_counter()-start
    graph=json.loads(fac.get_graph_json()); dump(folder/"graph.json",graph)
    lowering=export_lowered(fac,tracer,folder,graph)
    assert tracer.fused is not None, 'FuseOps was not observed'
    groups=tracer.fused['groups']; sizes=collections.Counter(g['size'] for g in groups)
    fusion=dict(max_depth_config=depth,groups=len(groups),multi_op=sum(g['size']>1 for g in groups),max_group_size=max(sizes,default=0),group_size_histogram=dict(sizes),conv_groups=sum('nn.conv2d' in g['operators'] for g in groups),conv_sigmoid_groups=sum('nn.conv2d' in g['operators'] and 'sigmoid' in g['operators'] for g in groups),single_op_histogram=dict(collections.Counter(next(iter(g['operators'])) for g in groups if g['size']==1)))
    dump(folder/'fusion_stats.json',fusion)
    print('FUSION',json.dumps(fusion),flush=True)
    nodes=graph["nodes"]; weights=fac.get_params()
    args=[nodes[i]["name"] for i in graph["arg_nodes"] if nodes[i]["name"] not in weights]
    assert len(args)==1,args
    rt=graph_executor.GraphModule(fac["default"](dev))
    assert rt.get_num_outputs()==2
    calls=[n for n in nodes if n["op"]=="tvm_op"]
    real=[n for n in calls if n.get("attrs",{}).get("func_name")!="__nop"]
    report=dict(target=str(target),device=str(dev),build_wall_seconds=sec,fusion=fusion,lowering_status=lowering["status"],tir_snapshot_count=len(lowering["tir_snapshots"]),graph_nodes=len(nodes),
        tvm_op_nodes=len(calls),non_nop_tvm_op_nodes=len(real),
        unique_non_nop_functions=len({n["attrs"]["func_name"] for n in real}),runtime_input=args[0],
        graph_device_indices=graph.get("attrs",{}).get("device_index",None),
        compiled_parameter_bytes=sum(int(np.prod(tuple(v.shape),dtype=np.int64))*np.dtype(str(v.dtype)).itemsize for v in weights.values()))
    # Synchronized runtime only: transfers/decoding excluded.
    def infer(x):
        rt.set_input(args[0],x)
        dev.sync()
        start=time.perf_counter(); rt.run(); dev.sync()
        ms=(time.perf_counter()-start)*1000
        return [rt.get_output(i).numpy() for i in range(2)],ms
    def benchmark(x):
        rt.set_input(args[0],x); dev.sync()
        samples=[]
        for _ in range(benchmark_repeat):
            dev.sync(); t0=time.perf_counter()
            for _ in range(benchmark_number): rt.run()
            dev.sync(); samples.append(1000*(time.perf_counter()-t0)/benchmark_number)
        return dict(number=benchmark_number,repeat=benchmark_repeat,mean_ms=float(np.mean(samples)),
            median_ms=float(np.median(samples)),min_ms=float(np.min(samples)),batch_mean_samples_ms=samples)
    return infer,benchmark,report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True); parser.add_argument("--frontend-dir",required=True); parser.add_argument("--out-dir",required=True)
    parser.add_argument("--images"); parser.add_argument("--labels"); parser.add_argument("--names",nargs=2,default=["head","person"])
    parser.add_argument("--limit",type=int,default=200); parser.add_argument("--manifest")
    parser.add_argument("--seed",type=int,default=42); parser.add_argument("--conf",type=float,default=.001)
    parser.add_argument("--nms-iou",type=float,default=.7); parser.add_argument("--max-det",type=int,default=300)
    parser.add_argument("--max-map-drop",type=float,default=.5)
    parser.add_argument("--variants",nargs="+",choices=["depth8","depth16","depth32","depth64","depth1"],default=["depth8","depth16","depth32"])
    parser.add_argument("--cuda-target",default="cuda -arch=sm_86"); parser.add_argument("--device-id",type=int,default=0)
    parser.add_argument("--warmup",type=int,default=5); parser.add_argument("--benchmark-number",type=int,default=10)
    parser.add_argument("--benchmark-repeat",type=int,default=5)
    a=parser.parse_args()
    assert a.limit>=0 and a.warmup>=0 and a.benchmark_number>0 and a.benchmark_repeat>0 and bool(a.images)==bool(a.labels)
    assert not a.manifest or a.images
    out=Path(a.out_dir); front=Path(a.frontend_dir)
    assert out.resolve()!=front.resolve()
    out.mkdir(parents=True,exist_ok=True)
    info=json.loads((front/"02_import_report.json").read_text())
    sha=hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
    assert sha==info["sha256"] and info["status"]=="IMPORT_PASS"
    inp=info["inputs"][0]; meta=info["outputs"]
    assert inp["shape"]==[1,640,640,3] and inp["dtype"]=="int8"
    params=relay.load_param_dict((front/"02_relay.params").read_bytes())
    source=(front/"02_relay_typed.json").read_text()
    mod=T.InferType()(tvm.ir.load_json(source))
    expected=signature(mod,params)
    assert expected==([(tuple(inp["shape"]),"int8")],[(tuple(m["shape"]),m["dtype"]) for m in meta])
    target=tvm.target.Target(a.cuda_target)
    assert target.kind.name=="cuda" and not target.libs, "Use native TVM CUDA without external libraries"
    device=tvm.cuda(a.device_id)
    assert device.exist,"CUDA device unavailable"
    record(mod,out,"00_imported",True)
    report=dict(status="RUNNING",config=vars(a),tvm=tvm.__version__,sha256=sha,
        cuda_target=str(target),gpu=device.device_name if device.exist else None,variants={})
    dump(out/"03d_report.json",report)
    models={}
    variants=["baseline"]+list(dict.fromkeys(a.variants))
    smoke_x=np.full(tuple(inp["shape"]),inp["zero_points"][0],dtype=np.int8)
    for v in variants:
        folder=out/v; folder.mkdir(exist_ok=True)
        try:
            tg=target
            dev=device
            depth=None if v=="baseline" else int(v.removeprefix("depth"))
            t0=time.perf_counter()
            m,weights=prepare(T.InferType()(tvm.ir.load_json(source)),params,"cuda_native",tg,folder,expected)
            prep_s=time.perf_counter()-t0
            (folder/"input_relay.params").write_bytes(relay.save_param_dict(weights))
            infer,bench,r=build(m,weights,folder,tg,dev,a.benchmark_number,a.benchmark_repeat,depth)
            raw,_=infer(smoke_x)
            assert len(raw)==len(meta) and all(z.dtype==np.int8 and list(z.shape)==m0["shape"] for z,m0 in zip(raw,meta)), "Output signature mismatch"
            for _ in range(a.warmup): infer(smoke_x)
            r.update(prepare_seconds=prep_s,static_input_benchmark=bench(smoke_x))
            models[v]=infer
            report["variants"][v]=dict(status="BUILD_SMOKE_OK",**r)
            print("BUILD",v,json.dumps({k:x for k,x in r.items() if k!="graph_device_indices"}),flush=True)
        except Exception as exc:
            traceback.print_exc()
            (folder/"error.txt").write_text(traceback.format_exc())
            report["variants"][v]=dict(status="FAILED",error=str(exc))
            dump(out/"03d_report.json",report)
            if v=="baseline": raise
        dump(out/"03d_report.json",report)
    if len(models)==1:
        report["status"]="NO_FUSION_CANDIDATE"; dump(out/"03d_report.json",report); print(report["status"],flush=True); return
    rng=np.random.default_rng(a.seed); shape=tuple(inp['shape']); cases=[('zero_real',np.full(shape,inp['zero_points'][0],dtype=np.int8)),('gray',np.zeros(shape,dtype=np.int8)),('random',rng.integers(-128,128,size=shape,dtype=np.int8))]
    sums={v:[dict(n=0,abs=0,exact=0,max=0) for m in meta] for v in models}; timings={v:[] for v in models}; detections={v:[] for v in models}
    def run_case(x,real=False,geom=None,i=None):
        order=list(models)
        if real and i % 2 == 0: order.reverse()
        outputs={v:models[v](x) for v in order}
        base,base_ms=outputs['baseline']
        assert len(base)==len(meta)
        for z,m in zip(base,meta): assert z.dtype==np.int8 and list(z.shape)==m['shape']
        for v,infer in models.items():
            raw,ms=outputs[v]
            if real: timings[v].append(ms)
            for j,(r,z) in enumerate(zip(base,raw)):
                assert z.dtype==r.dtype and z.shape==r.shape,(v,j,z.shape,z.dtype)
                e=np.abs(z.astype(np.int32)-r.astype(np.int32)); s=sums[v][j]; s['n']+=e.size; s['abs']+=int(e.sum()); s['exact']+=int((e==0).sum()); s['max']=max(s['max'],int(e.max()))
            if real: detections[v].extend(dict(image_id=i,**d) for d in h.decode(raw,meta,geom,a.conf,a.nms_iou,a.max_det))
    for name,x in cases:
        run_case(x); print('SMOKE',name,{v:[s['max'] for s in sums[v]] for v in models},flush=True)
    report['synthetic_max_lsb']={v:[s['max'] for s in sums[v]] for v in models}
    if a.images:
        import cv2
        cv2.setNumThreads(1); h=helpers(Path(__file__).with_name('02h_verify_real_images.py'))
        root=Path(a.images); lr=Path(a.labels); paths=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
        assert paths,'No images found'; rng=np.random.default_rng(a.seed)
        if a.manifest:
            paths=[root / line for line in Path(a.manifest).read_text().splitlines() if line.strip()]
            assert paths and len(set(paths))==len(paths) and all(x.is_file() and x.resolve().is_relative_to(root.resolve()) for x in paths), 'Invalid manifest'
            if a.limit: assert len(paths)==a.limit, 'Manifest count does not match --limit'
        elif a.limit and a.limit<len(paths): paths=[paths[i] for i in sorted(rng.choice(len(paths),a.limit,replace=False))]
        (out/'image_manifest.txt').write_text('\n'.join(str(x.relative_to(root)) for x in paths)+'\n')
        gt=dict(info={},licenses=[],images=[],annotations=[],categories=[dict(id=i+1,name=n) for i,n in enumerate(a.names)])
        for i,path in enumerate(paths,1):
            im=cv2.imread(str(path)); assert im is not None,path
            height,width=im.shape[:2]; gt['images'].append(dict(id=i,file_name=str(path.relative_to(root)),height=height,width=width))
            for ann in h.read_labels(lr/path.relative_to(root).with_suffix('.txt'),width,height): gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=i,**ann))
            rgb,geom=h.letterbox(im); x=np.clip(np.rint((rgb.astype(np.float32)/255)/inp['scales'][0])+inp['zero_points'][0],-128,127).astype(np.int8)[None]
            run_case(x,True,geom,i)
            if i==1 or i%10==0 or i==len(paths): print(f'REAL {i}/{len(paths)}',flush=True)
        assert {ann['category_id'] for ann in gt['annotations']}=={1,2}
        dump(out/'ground_truth.json',gt); report['images']=len(paths)
        for v in models:
            dump(out/v/'detections.json',detections[v]); report['variants'][v]['accuracy']=h.eval_coco(gt,detections[v],a.max_det,a.names)
            report['variants'][v]['run_median_ms']=float(np.median(timings[v])); report['variants'][v]['run_p90_ms']=float(np.percentile(timings[v],90))
        ref=report['variants']['baseline']['accuracy']
        for v in models:
            r=report['variants'][v]; m=r['accuracy']; r['delta_map50_pp']=m['mAP50']-ref['mAP50']; r['delta_map50_95_pp']=m['mAP50_95']-ref['mAP50_95']; r['delta_class_ap_pp']={n:m['per_class'][n]['AP50_95']-ref['per_class'][n]['AP50_95'] for n in a.names}
            r['status']='REFERENCE' if v=='baseline' else 'WITHIN_TOLERANCE' if min(r['delta_map50_pp'],r['delta_map50_95_pp'],*r['delta_class_ap_pp'].values())>=-a.max_map_drop else 'TASK_REVIEW'
    for v in models:
        r=report['variants'][v]; r['tensor_metrics_vs_baseline']=[dict(mae_lsb=s['abs']/s['n'],exact_pct=100*s['exact']/s['n'],max_lsb=s['max']) for s in sums[v]]
        if not a.images: r['status']='SMOKE_EXACT' if all(s['max']==0 for s in sums[v]) else 'SMOKE_DIFFERENT'
        print(f'RESULT {v}: '+json.dumps({k:x for k,x in r.items() if k!='graph_device_indices'},ensure_ascii=False),flush=True)
    if a.images and "baseline" in models:
        ref=report["variants"]["baseline"]
        for v in models:
            if v=="baseline": continue
            r=report["variants"][v]
            r["delta_map50_95_vs_native_pp"]=r["accuracy"]["mAP50_95"]-ref["accuracy"]["mAP50_95"]
            r["speedup_vs_native"]=ref["run_median_ms"]/r["run_median_ms"]
    eligible=[v for v in models if report['variants'][v]['status'] in ('REFERENCE','WITHIN_TOLERANCE')]
    report['selected']=min(eligible,key=lambda v:report['variants'][v]['static_input_benchmark']['median_ms']) if eligible else None
    report['selection_rule']='lowest synchronized fixed-input median among task-accepted variants; exploratory, verify with repeated benchmarks'
    report["status"]="FUSION_EXPERIMENT_COMPLETE" if len(models)==len(variants) else "FUSION_EXPERIMENT_PARTIAL"
    dump(out/"03d_report.json",report); print(report["status"],flush=True)

if __name__=="__main__": main()
