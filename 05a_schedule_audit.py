#!/usr/bin/env python3
"""05a: characterize the accepted 04e schedule, without changing the model.
Graph profiling measures graph PackedFuncs (not individual CUDA kernels).
Standalone convolution tests measure one geometry at a time with real weights.
All times are empirical, and static TIR allocation counts are not HW counters.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import traceback

import cv2
import numpy as np
import tvm
from tvm import relay, tir

v4 = importlib.import_module('04e_lowering_validation')
d4, c4, e = v4.d4, v4.c4, v4.e
read, require, verify_hashes = v4.read, v4.require, v4.verify_hashes


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.size > 0 and np.isfinite(a).all() and (a >= 0).all(), 'Invalid timing samples')
    return dict(samples_ms=a.tolist(), count=int(a.size), mean_ms=float(a.mean()),
                median_ms=float(np.median(a)), p90_ms=float(np.percentile(a, 90)),
                p95_ms=float(np.percentile(a, 95)), min_ms=float(a.min()), max_ms=float(a.max()))


def csv_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def constant_int(x):
    return int(x) if isinstance(x,(tir.IntImm,int)) else None


def symbol(g, f):
    return str(f.attrs['global_symbol']) if f.attrs is not None and 'global_symbol' in f.attrs.keys() else g.name_hint


def schedule_inventory(folder):
    lower = read(folder/'lowered/lowering_report.json')
    records = [r for r in lower['tir_snapshots'] if r['pass_name'].split('.')[-1]=='LowerIntrin']
    require(bool(records), 'Missing device LowerIntrin snapshot')
    path=(folder/'lowered'/records[-1]['file']).with_suffix('.json')
    mod=tvm.ir.load_json(path.read_text())
    device_funcs={}; rows=[]
    for g,f in mod.functions.items():
        if not isinstance(f,tir.PrimFunc): continue
        sym=symbol(g,f); attrs=f.attrs
        tg=attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        if not ((tg is not None and tg.kind.name=='cuda') or (tg is None and '_kernel' in sym)): continue
        device_funcs[g]=f
        loops=[]; bindings=[]; allocs=[]; calls=Counter(); scope_bytes=Counter(); dynamic=[]
        def visit(n):
            if isinstance(n,tir.For):
                loops.append(dict(var=str(n.loop_var), kind=int(n.kind), extent=str(n.extent),
                                  constant_extent=constant_int(n.extent)))
                if n.thread_binding is not None:
                    bindings.append(dict(tag=str(n.thread_binding.thread_tag),extent=str(n.extent),value=constant_int(n.extent)))
            if isinstance(n,tir.AttrStmt) and str(n.attr_key) in ('thread_extent','virtual_thread'):
                bindings.append(dict(tag=str(getattr(n.node,'thread_tag',n.node)),extent=str(n.value),value=constant_int(n.value)))
            if isinstance(n,tir.Allocate):
                scope=str(getattr(n.buffer_var.type_annotation,'storage_scope','unknown'))
                ext=[constant_int(z) for z in n.extents]; dt=tvm.DataType(str(n.dtype))
                size=(math.prod(ext)*dt.bits*dt.lanes+7)//8 if all(z is not None for z in ext) else None
                allocs.append(dict(var=str(n.buffer_var),scope=scope,dtype=str(n.dtype),extents=[str(z) for z in n.extents],bytes=size))
                if size is None: dynamic.append(str(n.buffer_var))
                else: scope_bytes[scope]+=size
            if isinstance(n,tir.Call): calls[str(n.op)]+=1
        tir.stmt_functor.post_order_visit(f.body,visit)
        bt={v['tag']:v['value'] for v in bindings if v['tag'].startswith('threadIdx.') and v['value'] is not None}
        gx={v['tag']:v['value'] for v in bindings if v['tag'].startswith('blockIdx.') and v['value'] is not None}
        rows.append(dict(symbol=sym,threads_per_block=math.prod(bt.values()) if bt else None,
                         grid_blocks=math.prod(gx.values()) if gx else None,
                         thread_bindings=bindings,loops=loops,loop_kind_counts=dict(Counter(z['kind'] for z in loops)),
                         allocations=allocs,static_allocate_bytes_by_scope=dict(scope_bytes),dynamic_allocations=dynamic,
                         storage_sync_calls=sum(v for k,v in calls.items() if 'tvm_storage_sync' in k),intrinsics=dict(calls)))
    expected=read(folder/'device_dtype_audit.json')
    require(sorted(r['symbol'] for r in rows)==sorted(r['symbol'] for r in expected['functions']), 'Device symbol inventory mismatch')
    audit=c4.inspect_device(tvm.IRModule(device_funcs))
    require(not audit['unexpected_dtypes'], 'Invalid device arithmetic')
    return dict(snapshot=str(path),snapshot_sha256=e.sha_file(path),device_audit=audit,kernels=sorted(rows,key=lambda r:r['symbol']))


def category(fn):
    if fn=='__nop': return 'view_nop'
    if 'nn_conv2d' in fn: return 'conv_group'
    if 'image_resize2d' in fn: return 'resize_group'
    if 'max_pool' in fn: return 'pool_group'
    if 'nn_pad' in fn: return 'pad_group'
    if 'fixed_point_multiply' in fn: return 'other_requant_group'
    if 'concatenate' in fn: return 'concat_group'
    if 'take' in fn: return 'lut_take_group'
    return 'other_group'


def graph_inventory(folder, kernels, inventory, site_to_gid):
    g=read(folder/'graph.json'); nodes=g['nodes']; ptr=g['node_row_ptr']; shapes=g['attrs']['shape'][1]; dtypes=g['attrs']['dltype'][1]
    weights=relay.load_param_dict((folder/'model.params').read_bytes())
    w_hash={str(k):hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in weights.items() if str(v.dtype)=='int8' and len(v.shape)==4}
    by_hash=defaultdict(list)
    for s in inventory: by_hash[s['weight_sha256']].append(s)
    rows=[]
    for i,n in enumerate(nodes):
        if n['op']!='tvm_op': continue
        fn=n['attrs']['func_name']; in_refs=n['inputs']; ins=[shapes[ptr[j]+k] for j,k,_ in in_refs]; outs=shapes[ptr[i]:ptr[i+1]]
        ks=[r['symbol'] for r in kernels if r['symbol']==fn or r['symbol'].startswith(fn+'_kernel')]
        row=dict(node_id=i,name=n['name'],func_name=fn,category=category(fn),input_shapes=ins,output_shapes=outs,
                 output_dtypes=dtypes[ptr[i]:ptr[i+1]],device_symbols=ks,device_function_count=len(ks),site=None,geometry=None,macs=None)
        if row['category']=='conv_group':
            cand={s['index']:s for j,k,_ in in_refs for s in by_hash.get(w_hash.get(nodes[j]['name']),[]) if s['data_shape'] in ins}
            # The raw conv output may have been reshaped in an epilogue; only use output shape to resolve ambiguity.
            if len(cand)>1:
                narrower={i:s for i,s in cand.items() if s['output_shape'] in outs}
                if narrower: cand=narrower
            if len(cand)==1:
                s=next(iter(cand.values())); row.update(site=s['index'],geometry=site_to_gid[s['index']],macs=s['macs'],kernel_shape=s['weight_shape'][:2])
            else: row['mapping_candidates']=sorted(cand)
        rows.append(row)
    return g,rows


def profile_graph(folder, g, rows, model, x, dev, meta, a, out):
    # Debug support is optional in a TVM build. Never silently substitute isolated timings.
    if tvm.get_global_func('tvm.graph_executor_debug.create',allow_missing=True) is None:
        return dict(status='UNAVAILABLE',reason='TVM runtime was built without graph debug executor; use Nsight or isolated tests')
    from tvm.contrib.debugger import debug_executor
    out.mkdir(parents=True,exist_ok=True)
    expected,_=e.run(model,x,dev,meta)
    with tempfile.TemporaryDirectory(prefix='debug_',dir=out) as tmp:
        dbg=debug_executor.create((folder/'graph.json').read_text(),tvm.runtime.load_module(str(folder/'model.so')),dev,dump_root=tmp)
        dbg.load_params((folder/'model.params').read_bytes()); dbg.set_input(model[1],x)
        # Call normal graph run, not GraphModuleDebug.run(), which dumps all tensors.
        dbg.module['run'](); dev.sync()
        require(all(np.array_equal(z,dbg.get_output(i).numpy()) for i,z in enumerate(expected)), 'Debug executor output mismatch')
        # Profile actual sequential execution as supplementary evidence, if supported.
        try:
            report=dbg.profile(); (out/'sequential_profile.json').write_text(report.json())
            (out/'sequential_profile.txt').write_text(str(report))
        except Exception as exc:
            (out/'sequential_profile_error.txt').write_text(repr(exc))
        times=np.asarray(dbg.run_individual(number=a.node_number,repeat=a.node_repeat,min_repeat_ms=a.min_repeat_ms),dtype=np.float64)*1000
        require(times.shape==(len(g['nodes']),a.node_repeat),f'Unexpected node profile shape: {times.shape}')
        require(np.isfinite(times).all() and (times>=0).all(),'Invalid node timings')
        dbg.set_input(model[1],x); dbg.module['run'](); dev.sync()
        require(all(np.array_equal(z,dbg.get_output(i).numpy()) for i,z in enumerate(expected)), 'Debug output changed after profiling')
        del dbg
    for r in rows: r.update(stats(times[r['node_id']]))
    active=[r for r in rows if r['category']!='view_nop']
    total=sum(r['median_ms'] for r in active); require(total>0,'No nonzero node timing')
    buckets=defaultdict(lambda:dict(nodes=0,median_sum_ms=0.0))
    for r in active:
        r['share_pct']=100*r['median_ms']/total
        b=buckets[r['category']]; b['nodes']+=1; b['median_sum_ms']+=r['median_ms']
    for b in buckets.values(): b['share_pct']=100*b['median_sum_ms']/total
    rank=sorted(active,key=lambda r:r['median_ms'],reverse=True)
    e.dump(out/'node_profile.json',rows); csv_rows(out/'node_profile.csv',rows)
    print('NODE_PROFILE',out.name,'nodes=',len(active),'sum_ms=',round(total,4),'categories=',dict(buckets),flush=True)
    for r in rank[:15]: print('HOT_NODE',out.name,r['node_id'],r['func_name'],round(r['median_ms'],5),'ms','geometry=',r['geometry'],flush=True)
    return dict(status='PASS',method='TVM debug run_individual: repeat mean time of graph PackedFunc; not individual CUDA kernel, cache/storage reuse differs from whole graph',
                node_count=len(active),median_sum_ms=total,categories=dict(buckets),top_nodes=rank[:15],
                conv_nodes=sum(r['category']=='conv_group' for r in rows),mapped_conv_nodes=sum(r['category']=='conv_group' and r['site'] is not None for r in rows))


def isolate(spec, weights, target, dev, a, out):
    # Recompile only the isolated 04c baseline, not the accepted whole-model binary.
    # Identical tensors, preallocated device output, no transfer inside timed runs.
    spec=dict(spec)
    for k in ('data_shape','weight_shape','output_shape','strides','dilation','padding'):
        spec[k]=tuple(spec[k])
    custom,audit=c4.compile_custom(spec,target,out,128)
    stock=c4.compile_stock(spec,target,dev)
    rng=np.random.default_rng(a.seed+spec['index']); x=rng.integers(-128,128,size=spec['data_shape'],dtype=np.int8)
    w=weights[spec['index']]; xd=tvm.nd.array(x,dev); wd=tvm.nd.array(w,dev); yd=tvm.nd.empty(spec['output_shape'],'int32',dev)
    stock.set_input('data',xd); stock.set_input('weight',wd)
    custom(xd,wd,yd); stock.run(); dev.sync()
    ref=stock.get_output(0).numpy(); z=yd.numpy(); require(np.array_equal(z,ref),'Isolated Conv mismatch')
    oracle=c4.sample_oracle(x,w,spec,z,rng,32)
    funcs={'stock':lambda:stock.run(),'custom':lambda:custom(xd,wd,yd)}
    for _ in range(a.isolated_warmup):
        for f in funcs.values(): f(); dev.sync()
    # TVM time_evaluator reports per-repeat average device timing, not single-inference quantiles.
    timers={'stock':stock.module.time_evaluator('run',dev,number=a.isolated_number,repeat=1,min_repeat_ms=a.min_repeat_ms),
            'custom':custom.time_evaluator(custom.entry_name,dev,number=a.isolated_number,repeat=1,min_repeat_ms=a.min_repeat_ms)}
    samples={k:[] for k in timers}
    for i in range(a.isolated_repeat):
        for k in list(timers) if i%2==0 else list(timers)[::-1]:
            res=timers[k]() if k=='stock' else timers[k](xd,wd,yd)
            samples[k].append(float(res.results[0])*1000)
    custom(xd,wd,yd); stock.run(); dev.sync()
    require(np.array_equal(yd.numpy(),ref) and np.array_equal(stock.get_output(0).numpy(),ref),'Isolated timing changed output')
    return dict(exact=True,oracle_values=oracle,audit=audit,**{k:stats(v) for k,v in samples.items()})


def smi():
    fields='name,driver_version,pstate,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,memory.used'
    try:
        return subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv'],capture_output=True,text=True,timeout=8,check=True).stdout.strip()
    except Exception as exc: return 'Unavailable: '+repr(exc)


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.add_argument('--step04e-dir',required=True); p.add_argument('--node-number',type=int,default=10); p.add_argument('--node-repeat',type=int,default=5)
    p.add_argument('--min-repeat-ms',type=int,default=5); p.add_argument('--isolated-warmup',type=int,default=3)
    p.add_argument('--isolated-number',type=int,default=20); p.add_argument('--isolated-repeat',type=int,default=5)
    p.add_argument('--isolated-top-k',type=int,default=44,help='rank geometries by total MACs; 44 = all')
    p.add_argument('--trace-only',choices=['baseline','integrated'],help='only run hashed full-network binary for external profiler')
    p.add_argument('--trace-runs',type=int,default=30); p.add_argument('--threads',type=int,default=4)
    p.set_defaults(warmup=10,benchmark_number=10,benchmark_repeat=7)
    a=p.parse_args(); require(min(a.node_number,a.node_repeat,a.isolated_number,a.isolated_repeat,a.benchmark_number,a.benchmark_repeat,a.trace_runs)>0,'Positive timing settings required')
    require(1<=a.isolated_top_k<=44 and min(a.min_repeat_ms,a.warmup,a.isolated_warmup)>=0,'Invalid profiling settings')
    src=Path(a.step04e_dir); out=Path(a.out_dir)
    require(not out.resolve().is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out.resolve()),'Separate output required')
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',config=vars(a))
    report_path=out/('trace_'+a.trace_only+'.json' if a.trace_only else '05a_report.json')
    e.dump(report_path,report)
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=read(src/'04e_report.json'); sel=read(src/'selection.json')
        require(r['status']=='LOWERING_FINAL_PASS' and r['exact'] and r['strict_device_tir'] and sel==r['selection'],'04e not accepted')
        require((r['sha256'],r['target'],r['gpu'],r['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Target/model identity mismatch')
        require(a.limit==r['images']==200 and a.seed==r['config']['seed'],'Use same evaluation protocol')
        selected=src/'selected'; hashes=read(src/'bundle_hashes.json')
        require(len(hashes)==r['bundle_file_count'] and set(hashes)=={str(p.relative_to(selected)) for p in selected.rglob('*') if p.is_file()},'Bundle file inventory mismatch')
        verify_hashes(selected,hashes)
        ev=selected/'evidence'; integrated=selected/'integrated'; inputs=selected/'scheduling_inputs'
        for k,h in r['source_reports'].items(): require(e.sha_file(ev/f'{k}_report.json')==h,'Source report changed: '+k)
        b=read(ev/'04b_report.json'); c=read(ev/'04c_report.json'); d=read(ev/'04d_report.json')
        baseline=Path(b['config']['out_dir'])/'integer_requant'
        require(not out.resolve().is_relative_to(baseline.parent.resolve()),'Do not overwrite baseline artifacts')
        verify_hashes(baseline,b['build']['artifact_hashes']); verify_hashes(integrated,r['build']['artifact_hashes'])
        inv=read(inputs/'conv_inventory.json'); require(inv==c['inventory'] and len(inv)==63 and sum(s['macs'] for s in inv)==r['conv_macs'],'Inventory mismatch')
        site_to_gid={i:k['geometry'] for k in c['kernels'] for i in k['sites']}
        require(set(site_to_gid)==set(range(63)) and len(set(site_to_gid.values()))==44,'Geometry coverage mismatch')
        manifest=(ev/'image_manifest.txt').read_text().splitlines()
        require(a.manifest and manifest==Path(a.manifest).read_text().splitlines() and len(manifest)==200,'Manifest mismatch')
        image=r['benchmark']['image']; require(image in manifest,'Benchmark input absent from manifest')
        cv2.setNumThreads(1); im=cv2.imread(str(Path(a.images)/image)); require(im is not None,'Cannot read benchmark image')
        x,_=e.prepare_x(im,inp)
        folders={'baseline':baseline,'integrated':integrated}; expected_hashes={'baseline':b['build']['artifact_hashes'],'integrated':r['build']['artifact_hashes']}
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(src/'04e_report.json'),bundle_manifest_sha256=e.sha_file(src/'bundle_hashes.json'),image=image,conv_sites=63,unique_geometries=44,accuracy=r['results']['integrated']['accuracy'],accuracy_source='Reused 04d/04e; no full model change or new mAP',gpu_before=smi())
        print('PROVENANCE_PASS', 'sites=63 geometries=44 image=',image,flush=True)
        if a.trace_only:
            rt,name=e.load_artifact(folders[a.trace_only],dev,expected_hashes[a.trace_only]); rt.set_input(name,x)
            for _ in range(a.warmup): rt.run(); dev.sync()
            print('TRACE_BEGIN',a.trace_only,flush=True)
            for _ in range(a.trace_runs): rt.run(); dev.sync()
            print('TRACE_END',a.trace_only,flush=True)
            report.update(status='TRACE_PASS',runs=a.trace_runs); e.dump(report_path,report); return
        models={k:e.load_artifact(f,dev,expected_hashes[k]) for k,f in folders.items()}
        v4.compare(models,[(image,x)],dev,meta)
        bench=v4.benchmark_sync(models,x,dev,a.warmup,a.benchmark_number,a.benchmark_repeat)
        report['benchmark']=dict(results=bench,speedup=bench['baseline']['median_ms']/bench['integrated']['median_ms'],method='synchronized wall time per full graph invocation, no transfer or decode')
        print('FULL_GRAPH', {k:round(s['median_ms'],4) for k,s in bench.items()},'speedup=',report['benchmark']['speedup'],flush=True)
        graphs={}; all_audits={}; profile={}; node_rows={}
        for k,f in folders.items():
            dest=out/k; dest.mkdir(exist_ok=True)
            audit=schedule_inventory(f); all_audits[k]=audit
            require(audit['device_audit']['primfuncs']==(120 if k=='baseline' else 177),'Unexpected device function count')
            e.dump(dest/'kernel_schedule_inventory.json',audit); csv_rows(dest/'kernel_schedule_inventory.csv',audit['kernels'])
            g,rows=graph_inventory(f,audit['kernels'],inv,site_to_gid); graphs[k]=g; node_rows[k]=rows
            e.dump(dest/'graph_node_inventory.json',rows); csv_rows(dest/'graph_node_inventory.csv',rows)
            print('STATIC_SCHEDULE',k,'device_funcs=',len(audit['kernels']),'graph_conv_nodes=',sum(v['category']=='conv_group' for v in rows),'mapped=',sum(v['site'] is not None for v in rows),flush=True)
            try: profile[k]=profile_graph(f,g,rows,models[k],x,dev,meta,a,dest)
            except Exception as exc:
                profile[k]=dict(status='UNAVAILABLE_OR_FAILED',reason=repr(exc),traceback=traceback.format_exc())
                print('GRAPH_PROFILE_WARNING',k,repr(exc),flush=True)
        report['graph_profile']=profile
        report['static_summary']={k:dict(device_funcs=len(v['kernels']),audit=v['device_audit'],thread_counts=dict(Counter(str(z['threads_per_block']) for z in v['kernels'])),functions_with_shared_allocate=sum(any('shared' in a['scope'] for a in z['allocations']) for z in v['kernels']),functions_with_sync=sum(z['storage_sync_calls']>0 for z in v['kernels']),conv_nodes=sum(z['category']=='conv_group' for z in node_rows[k]),mapped_conv_nodes=sum(z['site'] is not None for z in node_rows[k])) for k,v in all_audits.items()}
        # This traffic is a logical write+read proxy, not a measured DRAM quantity.
        report['conv_intermediate_proxy_bytes_per_image']=sum(8*math.prod(s['output_shape']) for s in inv)
        report['conv_intermediate_proxy_note']='Assumes every raw INT32 conv output materialized once and read once. Logical bytes only; excludes cache, other tensors and actual transactions.'
        e.dump(report_path,report)
        # Keep unscheduled block IR for 05b and reconstruct actual weights from accepted pre-target Relay.
        mod=relay.transform.InferType()(tvm.ir.load_json((integrated/'input_relay.json').read_text()))
        require(d4.json_value(d4.inventory_from(mod,target))==inv,'Canonical inventory changed')
        canonical=c4.canonicalize(mod,target); calls=c4.collect(canonical,'nn.conv2d')
        weights={i:z.args[1].data.numpy() for i,z in enumerate(calls)}
        require(all(hashlib.sha256(weights[s['index']].tobytes()).hexdigest()==s['weight_sha256'] for s in inv),'Weight hash mismatch')
        geom=[]
        for k in c['kernels']:
            gid=k['geometry']; sites=k['sites']; spec=inv[sites[0]]; path=inputs/f'geometry_{gid:02d}'
            require(c4.key(read(path/'spec.json'))==c4.key(spec),'Saved geometry differs')
            m=tvm.ir.load_json((path/'unscheduled.json').read_text()); require(len(m.functions)==1,'Invalid unscheduled module')
            geom.append(dict(geometry=gid,sites=sites,site_count=len(sites),spec=spec,unscheduled_sha256=e.sha_file(path/'unscheduled.json'),total_macs=sum(inv[i]['macs'] for i in sites)))
        require(len(geom)==44,'Missing geometry')
        geom.sort(key=lambda k:(-k['total_macs'],k['geometry']))
        results=[]
        for k in geom[:a.isolated_top_k]:
            gid=k['geometry']; spec=k['spec']; dest=out/'isolated'/f'geometry_{gid:02d}'
            print('ISOLATED_BEGIN',gid,'sites=',k['sites'],'MACs=',k['total_macs'],flush=True)
            res=isolate(spec,weights,target,dev,a,dest)
            row=dict(**k,**res,stock_median_ms=res['stock']['median_ms'],custom_median_ms=res['custom']['median_ms'],speedup=res['stock']['median_ms']/max(res['custom']['median_ms'],1e-12),weighted_custom_ms=res['custom']['median_ms']*k['site_count'])
            results.append(row); e.dump(out/'isolated_profile.json',results); csv_rows(out/'isolated_profile.csv',results)
            print('ISOLATED_RESULT',gid,'stock_ms=',round(row['stock_median_ms'],5),'custom_ms=',round(row['custom_median_ms'],5),'exact=',row['exact'],flush=True)
        by_gid=defaultdict(float)
        if profile['integrated']['status']=='PASS':
            for row in node_rows['integrated']:
                if row['geometry'] is not None: by_gid[row['geometry']]+=row['median_ms']
        mapped_sites=[row['site'] for row in node_rows['integrated'] if row['site'] is not None]
        complete_mapping=(profile['integrated']['status']=='PASS' and sorted(mapped_sites)==list(range(63)) and len(by_gid)==44)
        ranked=sorted(results,key=lambda k:(-by_gid.get(k['geometry'],0.0),-k['weighted_custom_ms'])) if complete_mapping else sorted(results,key=lambda k:-k['weighted_custom_ms'])
        # Keep per-geometry rank evidence separately; no inferred whole-network speedup from isolated timings.
        for k in geom: k['integrated_mapped_node_sum_ms']=by_gid.get(k['geometry'])
        e.dump(out/'geometry_inventory.json',geom)
        priorities=[dict(geometry=k['geometry'],sites=k['sites'],kernel=k['spec']['weight_shape'][:2],total_macs=k['total_macs'],weighted_isolated_ms=k['weighted_custom_ms'],mapped_graph_group_ms=by_gid.get(k['geometry'])) for k in ranked]
        e.dump(out/'05b_priorities.json',priorities)
        report.update(status='SCHEDULE_AUDIT_PASS' if all(v['status']=='PASS' for v in profile.values()) and len(results)==44 else 'SCHEDULE_AUDIT_PARTIAL',isolated_geometries=len(results),isolated_all_exact=all(k['exact'] for k in results),graph_site_mapping_complete=complete_mapping,priority_basis='mapped graph groups then weighted isolated timings' if complete_mapping else 'weighted isolated timing only (graph mapping absent or incomplete)',priorities=priorities,gpu_after=smi(),next='05b: use selected/scheduling_inputs/geometry_*/unscheduled.json and test loop transformations; no model replacement yet')
        e.dump(report_path,report)
        print('FINAL',report['status'],'geometries=',len(results),'exact=',report['isolated_all_exact'],'graph_profile=',{k:v['status'] for k,v in profile.items()},flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(report_path,report); raise

if __name__=='__main__': main()
