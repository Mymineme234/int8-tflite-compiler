#!/usr/bin/env python3
"""Relay v0.19 graph pass audit and paired CPU validation. Uses 02h evaluation helpers."""
import argparse
import collections
import hashlib
import importlib.util
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np
import tvm
from tvm import relay
from tvm.contrib import graph_executor


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def stats(mod):
    ops, dtypes, layouts = collections.Counter(), collections.Counter(), collections.Counter()
    groups = []
    def visit(e):
        if not isinstance(e, relay.Call):
            return
        if isinstance(e.op, tvm.ir.Op):
            name = e.op.name
            ops[name] += 1
            try:
                typ = e.checked_type
                if isinstance(typ, relay.TensorType):
                    dtypes[str(typ.dtype)] += 1
            except (ValueError, tvm.error.TVMError):
                pass
            if name in ('qnn.conv2d', 'nn.conv2d'):
                layouts[f'{name}:{e.attrs.data_layout}/{e.attrs.kernel_layout}'] += 1
            elif name == 'layout_transform':
                layouts[f'layout_transform:{e.attrs.src_layout}->{e.attrs.dst_layout}'] += 1
        elif isinstance(e.op, relay.Function):
            attrs = e.op.attrs
            if attrs is not None and 'Primitive' in attrs.keys() and int(attrs['Primitive']) == 1:
                counts = collections.Counter()
                def inner(x):
                    if isinstance(x, relay.Call) and isinstance(x.op, tvm.ir.Op):
                        counts[x.op.name] += 1
                relay.analysis.post_order_visit(e.op.body, inner)
                groups.append(dict(operators=dict(counts), size=sum(counts.values())))
    relay.analysis.post_order_visit(mod['main'].body, visit)
    return dict(op_calls=sum(ops.values()), ops=dict(sorted(ops.items())),
                qnn_calls=sum(n for k,n in ops.items() if k.startswith('qnn.')),
                dtypes=dict(dtypes), layouts=dict(layouts),
                primitive_group_calls=len(groups), fused_group_calls=sum(g['size']>1 for g in groups),
                max_group_size=max((g['size'] for g in groups),default=0), groups=groups)


def summary(s):
    return (f"ops={s['op_calls']} qnn={s['qnn_calls']} "
            f"transpose={s['ops'].get('transpose',0)} layout_transform={s['ops'].get('layout_transform',0)} "
            f"primitive_groups={s['primitive_group_calls']} multi_op={s['fused_group_calls']}")


def snapshot(mod, folder, name, json_ir=False):
    folder.mkdir(parents=True,exist_ok=True)
    s=stats(mod)
    (folder/f'{name}.txt').write_text(mod.astext(show_meta_data=False))
    dump(folder/f'{name}.stats.json',s)
    if json_ir:
        (folder/f'{name}.json').write_text(tvm.ir.save_json(mod))
    return s


# Capture actual passes inside relay.build (not a reconstructed pipeline).
WATCH = {'SimplifyInference','FoldConstant','EliminateCommonSubexpr','SimplifyExpr',
         'CanonicalizeOps','Legalize','QnnLegalize','QnnCanonicalize','QnnCanonicalizeOps','FuseOps',
         'FoldScaleAxis','ForwardFoldScaleAxis','BackwardFoldScaleAxis','AlterOpLayout',
         'ConvertLayout','FoldExplicitPadding','DeadCodeElimination','CanonicalizeCast'}

@tvm.instrument.pass_instrument
class Trace:
    def __init__(self,folder):
        self.folder=folder; self.rows=[]; self.stack=[]; self.counter=0
    def run_before_pass(self,mod,info):
        name=str(info.name); ident=self.counter; self.counter+=1
        leaf=name.split('.')[-1]
        watched=leaf in WATCH and 'main' in [str(g.name_hint) for g in mod.get_global_vars()] and isinstance(mod['main'],relay.Function)
        before=None
        if watched:
            before=snapshot(mod,self.folder,f'{ident:04d}_{re.sub(r"[^a-zA-Z0-9_-]","_",name)}_before')
        self.stack.append((ident,name,before,time.perf_counter()))
    def run_after_pass(self,mod,info):
        ident,name,before,t0=self.stack.pop()
        elapsed=time.perf_counter()-t0
        row=dict(index=ident,name=name,seconds_inclusive=elapsed)
        if before is not None and isinstance(mod['main'],relay.Function):
            after=snapshot(mod,self.folder,f'{ident:04d}_{re.sub(r"[^a-zA-Z0-9_-]","_",name)}_after')
            row.update(before={k:v for k,v in before.items() if k!='groups'},after={k:v for k,v in after.items() if k!='groups'})
            print(f'  BUILD PASS {name}: {summary(before)} -> {summary(after)}',flush=True)
        self.rows.append(row)


def signature(mod,params):
    f=mod['main']; rt=[p for p in f.params if p.name_hint not in params]
    def one(t): return (tuple(int(x) for x in t.shape),str(t.dtype))
    ret=f.ret_type
    return ([one(p.checked_type) for p in rt], [one(t) for t in ret.fields] if isinstance(ret,relay.TupleType) else [one(ret)])


def manual(mod,params,folder,layout,expected):
    # Bind model weights so FoldConstant can see them; preserve runtime input.
    mod=tvm.IRModule.from_expr(relay.build_module.bind_params_by_name(mod['main'],params))
    mod=relay.transform.InferType()(mod)
    before=snapshot(mod,folder,'00_bound'); rows=[]
    seq=[('SimplifyInference',relay.transform.SimplifyInference()),
         ('FoldConstant',relay.transform.FoldConstant(fold_qnn=False)),
         ('EliminateCommonSubexpr',relay.transform.EliminateCommonSubexpr()),
         ('SimplifyExpr',relay.transform.SimplifyExpr()),
         ('FoldConstant_again',relay.transform.FoldConstant(fold_qnn=False))]
    if layout:
        seq += [('ConvertLayout_NCHW',relay.transform.ConvertLayout({'qnn.conv2d':['NCHW','OIHW'],'nn.conv2d':['NCHW','OIHW']})),
                ('SimplifyExpr_after_layout',relay.transform.SimplifyExpr()),
                ('FoldConstant_after_layout',relay.transform.FoldConstant(fold_qnn=False))]
    with tvm.target.Target('llvm'), tvm.transform.PassContext(opt_level=3):
        for i,(name,p) in enumerate(seq,1):
            start=time.perf_counter(); new=p(mod); new=relay.transform.InferType()(new); elapsed=time.perf_counter()-start
            assert signature(new,{})==expected, f'External signature changed by {name}'
            after=snapshot(new,folder,f'{i:02d}_{name}')
            row=dict(pass_name=name,seconds=elapsed,structurally_changed=not tvm.ir.structural_equal(mod,new),before=before,after=after)
            rows.append(row); dump(folder/'manual_passes.json',rows)
            print(f'MANUAL {name}: {summary(before)} -> {summary(after)} | changed={row["structurally_changed"]}',flush=True)
            mod=new; before=after
    if layout:
        assert before['layouts'].get('qnn.conv2d:NCHW/OIHW',0)>0, 'ConvertLayout did not convert QNN convolutions; this optional branch needs a QNN-specific layout rule'
    return mod


def build(mod,params,folder,trace=True,opt=3):
    folder.mkdir(parents=True,exist_ok=True)
    tr=Trace(folder/'build_passes') if trace else None
    start=time.perf_counter()
    try:
        with tvm.transform.PassContext(opt_level=opt,instruments=[tr] if tr else []):
            fac=relay.build(mod,target='llvm',params=params)
    finally:
        if tr is not None: dump(folder/'build_pass_trace.json',sorted(tr.rows,key=lambda x:x['index']))
    sec=time.perf_counter()-start
    graph=json.loads(fac.get_graph_json()); dump(folder/'graph.json',graph)
    nodes=graph['nodes']; args=[nodes[i]['name'] for i in graph['arg_nodes'] if nodes[i]['name'] not in fac.get_params()]
    assert len(args)==1,args
    rt=graph_executor.GraphModule(fac['default'](tvm.cpu(0))); assert rt.get_num_outputs()==2
    calls=[n for n in nodes if n['op']=='tvm_op']; real=[n for n in calls if n.get('attrs',{}).get('func_name')!='__nop']
    report=dict(build_wall_seconds=sec,graph_nodes=len(nodes),tvm_op_nodes=len(calls),non_nop_tvm_op_nodes=len(real),unique_non_nop_functions=len({n['attrs']['func_name'] for n in real}),runtime_input=args[0])
    print(f'BUILD {folder.name}: {report}',flush=True)
    def infer(x):
        rt.set_input(args[0],x)
        start=time.perf_counter(); rt.run(); ms=(time.perf_counter()-start)*1000
        return [rt.get_output(i).numpy() for i in range(2)],ms
    return infer,report


def helpers(path):
    spec=importlib.util.spec_from_file_location('real_eval',path); assert spec and spec.loader
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--frontend-dir',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--variants',nargs='+',choices=['baseline','simplify','nchw','opt0'],default=['baseline','simplify'])
    p.add_argument('--images'); p.add_argument('--labels'); p.add_argument('--names',nargs=2,default=['head','person']); p.add_argument('--limit',type=int,default=200)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--conf',type=float,default=.001); p.add_argument('--nms-iou',type=float,default=.7); p.add_argument('--max-det',type=int,default=300)
    p.add_argument('--max-map-drop',type=float,default=.5); p.add_argument('--no-build-trace',action='store_true')
    a=p.parse_args(); assert a.limit>=0 and bool(a.images)==bool(a.labels)
    out=Path(a.out_dir); front=Path(a.frontend_dir); assert out.resolve()!=front.resolve(); out.mkdir(parents=True,exist_ok=True)
    info=json.loads((front/'02_import_report.json').read_text()); sha=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(); assert sha==info['sha256'] and info['status']=='IMPORT_PASS'
    inp=info['inputs'][0]; meta=info['outputs']; assert inp['dtype']=='int8' and inp['shape']==[1,640,640,3]
    params=relay.load_param_dict((front/'02_relay.params').read_bytes()); source=(front/'02_relay_typed.json').read_text()
    load=lambda: relay.transform.InferType()(tvm.ir.load_json(source))
    mod=load(); expected=signature(mod,params); assert expected==([(tuple(inp['shape']),'int8')],[(tuple(m['shape']),m['dtype']) for m in meta]),expected
    snapshot(mod,out,'00_imported',True); print('IMPORTED',summary(stats(mod)),flush=True)
    report=dict(status='RUNNING',config=vars(a),tvm=tvm.__version__,sha256=sha,target='llvm',variants={}); models={}
    variants=list(dict.fromkeys(['baseline']+a.variants))
    for v in variants:
        folder=out/v; folder.mkdir(exist_ok=True)
        try:
            m=load(); weights=params
            if v in ('simplify','nchw'):
                m=manual(m,params,folder/'manual_passes',v=='nchw',expected); weights={}
            assert signature(m,weights)==expected
            snapshot(m,folder,'input_relay',True); (folder/'input_relay.params').write_bytes(relay.save_param_dict(weights))
            models[v],r=build(m,weights,folder,not a.no_build_trace,0 if v=='opt0' else 3); report['variants'][v]=dict(status='BUILD_OK',**r)
        except Exception as exc:
            traceback.print_exc(); report['variants'][v]=dict(status='BUILD_FAIL',error=str(exc)); dump(out/'03a_report.json',report)
            if v=='baseline': raise
        dump(out/'03a_report.json',report)
    rng=np.random.default_rng(a.seed); shape=tuple(inp['shape']); cases=[('zero_real',np.full(shape,inp['zero_points'][0],dtype=np.int8)),('gray',np.zeros(shape,dtype=np.int8)),('random',rng.integers(-128,128,size=shape,dtype=np.int8))]
    sums={v:[dict(n=0,abs=0,exact=0,max=0) for m in meta] for v in models}; timings={v:[] for v in models}; detections={v:[] for v in models}
    def run_case(x,real=False,geom=None,i=None):
        base,base_ms=models['baseline'](x)
        assert len(base)==len(meta)
        for z,m in zip(base,meta): assert z.dtype==np.int8 and list(z.shape)==m['shape']
        for v,infer in models.items():
            raw,ms=(base,base_ms) if v=='baseline' else infer(x)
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
        if a.limit and a.limit<len(paths): paths=[paths[i] for i in sorted(rng.choice(len(paths),a.limit,replace=False))]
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
    report['status']='GRAPH_EXPERIMENT_COMPLETE' if len(models)==len(variants) else 'GRAPH_EXPERIMENT_PARTIAL'; dump(out/'03a_report.json',report); print(report['status'])

if __name__=='__main__': main()
