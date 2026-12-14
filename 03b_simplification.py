#!/usr/bin/env python3
"""03b: controlled Relay pass-order experiments (TVM 0.19, LLVM only).
Reuse 03a build/statistics and 02h detection evaluation; no TVM source changes.
Offline pass omission is not an end-to-end speed ablation.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import tvm
from tvm import relay

def load_helper():
    path=Path(__file__).with_name("03a_graph_passes.py")
    spec=importlib.util.spec_from_file_location("audit03a",path)
    assert spec and spec.loader
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

a3=load_helper()
dump,stats,signature,build,helpers=a3.dump,a3.stats,a3.signature,a3.build,a3.helpers

def detailed(mod):
    s=stats(mod)
    const=collections.Counter()
    sizes=collections.Counter()
    def visit(e):
        if isinstance(e,relay.Constant):
            dtype=str(e.data.dtype)
            const[dtype]+=1
            sizes[dtype]+=int(np.prod(tuple(e.data.shape),dtype=np.int64))*np.dtype(dtype).itemsize
    relay.analysis.post_order_visit(mod["main"].body,visit)
    s.update(constant_count=sum(const.values()),constant_bytes=sum(sizes.values()),
             constant_count_by_dtype=dict(const),constant_bytes_by_dtype=dict(sizes))
    return s

def save(mod,folder,name,full=False):
    folder.mkdir(parents=True,exist_ok=True)
    s=detailed(mod)
    (folder/f"{name}.txt").write_text(mod.astext(show_meta_data=False))
    dump(folder/f"{name}.stats.json",s)
    if full: (folder/f"{name}.json").write_text(tvm.ir.save_json(mod))
    return s

def check(mod,expected):
    assert signature(mod,{})==expected, "External shape/dtype changed"
    assert len(mod["main"].params)==1,"Unexpected unbound model parameter"

def apply(mod,seq,folder,expected,rows):
    before=detailed(mod)
    for name,make in seq:
        start=time.perf_counter()
        new=relay.transform.InferType()(make()(mod))
        seconds=time.perf_counter()-start
        check(new,expected)
        changed=not tvm.ir.structural_equal(mod,new)
        after=save(new,folder,f"{len(rows)+1:02d}_{name}")
        delta={k:after["ops"].get(k,0)-before["ops"].get(k,0)
               for k in sorted(set(before["ops"])|set(after["ops"]))}
        delta={k:v for k,v in delta.items() if v}
        r=dict(pass_name=name,seconds=seconds,structurally_changed=changed,
               before=before,after=after,op_delta=delta)
        rows.append(r); dump(folder/"pass_trace.json",rows)
        print(f"PASS {folder.name}/{name}: {before['op_calls']} -> {after['op_calls']} "
              f"changed={changed} constants={before['constant_bytes']} -> {after['constant_bytes']} bytes "
              f"time={seconds:.3f}s",flush=True)
        print("  OP_DELTA",json.dumps(delta,sort_keys=True),flush=True)
        mod,before=new,after
    return mod

T=relay.transform
Q=relay.qnn.transform
CSE=("EliminateCommonSubexpr",T.EliminateCommonSubexpr)
FOLD=("FoldConstant",lambda:T.FoldConstant(fold_qnn=False))
SIM=("SimplifyExpr",T.SimplifyExpr)
SCALE=("FoldScaleAxis",T.FoldScaleAxis)
CAST=("CanonicalizeCast",T.CanonicalizeCast)
CANON=("CanonicalizeOps",T.CanonicalizeOps)
STOCK=[CSE,FOLD,SCALE,SIM,CAST,CANON]

def audit(mod,params,expected,out,a):
    bound=relay.transform.InferType()(tvm.IRModule.from_expr(
        relay.build_module.bind_params_by_name(mod["main"],params)))
    check(bound,expected)
    results={}; candidates={}
    with tvm.target.Target("llvm"),tvm.transform.PassContext(opt_level=3):
        base_dir=out/"common"
        save(bound,base_dir,"00_bound")
        lowered=apply(bound,[("QnnLegalize",Q.Legalize),
                             ("QnnCanonicalize",Q.CanonicalizeOps),
                             ("Legalize",T.Legalize),
                             ("SimplifyInference",T.SimplifyInference)],
                      base_dir,expected,[])
        common=save(lowered,base_dir,"final",True)
        assert common["qnn_calls"]==0,"QNN lowering incomplete"
        plans={"stock":STOCK,"fold_first":[FOLD,CSE,SCALE,SIM,CAST,CANON]}
        if not a.skip_ablation:
            for name in ("EliminateCommonSubexpr","FoldConstant","SimplifyExpr"):
                plans["omit_"+name]=[x for x in STOCK if x[0]!=name]
        for name,seq in plans.items():
            folder=out/name; rows=[]
            save(lowered,folder,"00_start")
            m=apply(lowered,seq,folder,expected,rows)
            s=save(m,folder,"final",True)
            results[name]={"stats":s,"pass_count":len(rows),"kind":"ablation" if name.startswith("omit_") else "candidate"}
            if not name.startswith("omit_"): candidates[name]=m
        folder=out/"iterative"; rows=[]; m=candidates["stock"]
        save(m,folder,"00_start")
        converged=False
        for i in range(1,a.max_rounds+1):
            prev=m
            seq=[(f"r{i}_{name}",make) for name,make in (CSE,FOLD,SIM)]
            m=apply(m,seq,folder,expected,rows)
            if tvm.ir.structural_equal(prev,m):
                converged=True; break
        s=save(m,folder,"final",True)
        results["iterative"]={"stats":s,"pass_count":len(rows),"kind":"candidate","converged":converged,"rounds":i}
        candidates["iterative"]=m
    for name in results:
        s=results[name]["stats"]
        if name in candidates:
            results[name]["same_as_stock"]=bool(tvm.ir.structural_equal(candidates[name],candidates["stock"]))
        print(f"AUDIT {name}: ops={s['op_calls']} constants={s['constant_bytes']} bytes "
              f"transpose={s['ops'].get('transpose',0)}",flush=True)
    # Structural proxy only. Prefer stock on ties; do not select ablations.
    selected=min(candidates,key=lambda n:results[n]["stats"]["op_calls"]) if a.candidate=="auto" else a.candidate
    summary={"target":"llvm","common":common,"plans":results,"selected":selected,
             "selection_rule":"min op calls, stock on ties; not a latency claim" if a.candidate=="auto" else "explicit CLI selection"}
    dump(out/"03b_audit.json",summary)
    print("SELECTED",selected,summary["selection_rule"],flush=True)
    return candidates[selected],summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True); parser.add_argument("--frontend-dir",required=True); parser.add_argument("--out-dir",required=True)
    parser.add_argument("--images"); parser.add_argument("--labels"); parser.add_argument("--names",nargs=2,default=["head","person"])
    parser.add_argument("--limit",type=int,default=200); parser.add_argument("--manifest")
    parser.add_argument("--seed",type=int,default=42); parser.add_argument("--conf",type=float,default=.001)
    parser.add_argument("--nms-iou",type=float,default=.7); parser.add_argument("--max-det",type=int,default=300)
    parser.add_argument("--max-map-drop",type=float,default=.5); parser.add_argument("--max-rounds",type=int,default=3)
    parser.add_argument("--candidate",choices=["auto","stock","fold_first","iterative"],default="auto")
    parser.add_argument("--skip-ablation",action="store_true"); parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--warmup",type=int,default=5); parser.add_argument("--build-trace",action="store_true")
    a=parser.parse_args()
    assert a.limit>=0 and a.max_rounds>=1 and a.warmup>=0 and bool(a.images)==bool(a.labels)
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
    chosen,audit_result=audit(mod,params,expected,out/"audit",a)
    report=dict(status="AUDIT_COMPLETE",config=vars(a),tvm=tvm.__version__,sha256=sha,target="llvm",
                selected=audit_result["selected"],audit="audit/03b_audit.json",variants={})
    dump(out/"03b_report.json",report)
    if a.audit_only:
        print("AUDIT_COMPLETE (no runtime validation)",flush=True); return
    models={}
    for v,m,weights in (("baseline",T.InferType()(tvm.ir.load_json(source)),params),("selected",chosen,{})):
        folder=out/v; folder.mkdir(exist_ok=True)
        assert signature(m,weights)==expected
        save(m,folder,"input_relay",True)
        (folder/"input_relay.params").write_bytes(relay.save_param_dict(weights))
        try:
            models[v],r=build(m,weights,folder,trace=a.build_trace,opt=3)
            report["variants"][v]=dict(status="BUILD_OK",**r)
        except Exception as exc:
            report["status"]="BUILD_FAIL"; report["variants"][v]=dict(status="BUILD_FAIL",error=str(exc))
            dump(out/"03b_report.json",report); raise
        dump(out/"03b_report.json",report)
    rng=np.random.default_rng(a.seed); shape=tuple(inp['shape']); cases=[('zero_real',np.full(shape,inp['zero_points'][0],dtype=np.int8)),('gray',np.zeros(shape,dtype=np.int8)),('random',rng.integers(-128,128,size=shape,dtype=np.int8))]
    for infer in models.values():
        for _ in range(a.warmup): infer(cases[0][1])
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
            report['variants'][v]['cpu_run_median_ms']=float(np.median(timings[v]))
        ref=report['variants']['baseline']['accuracy']
        for v in models:
            r=report['variants'][v]; m=r['accuracy']; r['delta_map50_pp']=m['mAP50']-ref['mAP50']; r['delta_map50_95_pp']=m['mAP50_95']-ref['mAP50_95']; r['delta_class_ap_pp']={n:m['per_class'][n]['AP50_95']-ref['per_class'][n]['AP50_95'] for n in a.names}
            r['status']='REFERENCE' if v=='baseline' else 'WITHIN_TOLERANCE' if min(r['delta_map50_pp'],r['delta_map50_95_pp'],*r['delta_class_ap_pp'].values())>=-a.max_map_drop else 'TASK_REVIEW'
    for v in models:
        r=report['variants'][v]; r['tensor_metrics_vs_baseline']=[dict(mae_lsb=s['abs']/s['n'],exact_pct=100*s['exact']/s['n'],max_lsb=s['max']) for s in sums[v]]
        if not a.images: r['status']='SMOKE_EXACT' if all(s['max']==0 for s in sums[v]) else 'SMOKE_DIFFERENT'
        print(f'RESULT {v}: '+json.dumps(r,ensure_ascii=False),flush=True)
    report['status']='SIMPLIFICATION_COMPLETE' if len(models)==2 else 'SIMPLIFICATION_PARTIAL'
    report['selected_task_status']=report['variants'].get('selected',{}).get('status','NOT_EVALUATED')
    dump(out/'03b_report.json',report); print(report['status'],flush=True)


if __name__=='__main__': main()
