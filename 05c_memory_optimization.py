#!/usr/bin/env python3
"""05c: isolated INT8 Conv memory schedules; requires complete 05b v2.
No graph rebuild, tensorization, external libraries or changed model arithmetic.
Run from lab root with the same TVM 0.19 CUDA environment as 05b.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import math
from pathlib import Path
import traceback

import numpy as np
import tvm
from tvm import relay, tir

b5 = importlib.import_module('05b_loop_transform')
p5, c4, d4, e = b5.p5, b5.c4, b5.d4, b5.e
read, require, verify_hashes, dump_ir = b5.read, b5.require, b5.verify_hashes, b5.dump_ir


def axes(sch, block, spec):
    expected = list(spec['output_shape']) + list(spec['weight_shape'][:3])
    loops = list(sch.get_loops(block))
    actual = [int(sch.get(l).extent) for l in loops]
    result, j = [], 0
    for size in expected:
        if j < len(actual) and actual[j] == size:
            result.append(loops[j]); j += 1
        elif size == 1:
            result.append(None)
        else:
            raise RuntimeError(f'Unexpected loops {actual}, expected {expected}')
    require(j == len(loops), 'Unexpected extra loops')
    return result


def fuse(sch, loops):
    loops = [l for l in loops if l is not None]
    require(bool(loops), 'Empty loop set')
    return sch.fuse(*loops) if len(loops) > 1 else loops[0]


def variants(spec, max_threads):
    rows = []
    for t in (64,128):
        if t<=max_threads: rows.append(dict(name=f'local_flat{t}',kind='local_flat',threads=t))
    # Rectangular spatial/channel tiles; no padding or tail threads in shared tests.
    _,_,ow,co = spec['output_shape']; kh,kw,ci,_ = spec['weight_shape']
    choices = [(tw,ct) for tw in (2,4,8,16,32) for ct in (2,8,16,32,64)
               if ow%tw==0 and co%ct==0 and tw*ct in (32,64,128,256) and tw*ct<=max_threads]
    require(bool(choices),'No legal rectangular tile for this geometry; adjust candidate space explicitly')
    tw,ct=min(choices,key=lambda t:(abs(t[0]*t[1]-128),abs(t[1]-32),abs(t[0]-4)))
    rk=max(k for k in (1,3,4,8,16,32) if ci%k==0)
    # All shared variants use exactly the same rectangular tile and reduction order.
    base=dict(kind='tile',tw=tw,ct=ct,rk=rk,lanes=1,threads=tw*ct,shared=[],vec=1)
    rows.append(dict(base,name='local_tile'))
    for name,src in [('shared_x',['X']),('shared_w',['W']),('shared_xw',['X','W'])]:
        rows.append(dict(base,name=name,shared=src))
    if rk%4==0 and ct%4==0:
        rows.append(dict(base,name='shared_xw_vec4',shared=['X','W'],vec=4))
    if co%(2*ct)==0:
        rows.append(dict(base,name='local_reg2',lanes=2))
        rows.append(dict(base,name='shared_xw_reg2',lanes=2,shared=['X','W']))
    # A second K tile isolates the tradeoff between more data and more barriers.
    if rk>4 and ci% (rk//2)==0:
        rows.append(dict(base,name='shared_xw_smallk',shared=['X','W'],rk=rk//2))
    return rows


def coverage_summary(rows, ids, max_threads):
    counts=Counter(); family=Counter(); failed=[]; missing=[]; unexpected=[]; expected_total=0
    for row in rows:
        gid=row['geometry']; expected={v['name']:v for v in variants(row['spec'],max_threads)}
        expected_total+=len(expected)
        actual=Counter(c['variant']['name'] for c in row['candidates'])
        for name in expected:
            family[(name,'expected')]+=1
            if actual[name]==0: missing.append(dict(geometry=gid,variant=name))
        for name,n in actual.items():
            if n!=1 or name not in expected: unexpected.append(dict(geometry=gid,variant=name,count=n))
        for c in row['candidates']:
            v=c['variant']; name=v['name']; counts[c['status']]+=1
            ok=(c['status']=='PASS' and c.get('exact') is True and c.get('audit',{}).get('unexpected_dtypes')=={} and c.get('audit',{}).get('primfuncs')==1 and v==expected.get(name))
            if v.get('shared'):
                ok=ok and c.get('memory',{}).get('shared_static_bytes_sum',0)>0
            family[(name,'passed' if ok else 'failed')]+=1
            if not ok: failed.append(dict(geometry=gid,variant=name,status=c['status'],error=c.get('error_summary','Invalid correctness or memory evidence')))
    return dict(complete=[r['geometry'] for r in rows]==list(ids) and not (missing or unexpected or failed) and counts['PASS']==expected_total,expected_candidates=expected_total,candidate_status_counts=dict(counts),family_counts={name:{k:family[(name,k)] for k in ('expected','passed','failed')} for name in sorted({n for n,k in family})},missing=missing,unexpected=unexpected,failed=failed)


def memory_schedule(mod,spec,v):
    sch=tir.Schedule(mod,debug_mask='all')
    block=sch.get_block('lab_direct_conv',func_name='main')
    func=sch.mod['main']
    X,W=[func.buffer_map[p] for p in list(func.params)[:2]]
    # cache_write returns the write-back block; the original block computes in local scope.
    writeback=sch.cache_write(block,0,'local')
    n,h,w,oc,kh,kw,ic=axes(sch,block,spec)
    if v['kind']=='local_flat':
        bx,tx=sch.split(fuse(sch,[n,h,w,oc]),factors=[None,v['threads']])
        sch.reverse_compute_at(writeback,tx)
        sch.bind(bx,'blockIdx.x'); sch.bind(tx,'threadIdx.x')
        return sch
    wo,wi=sch.split(w,factors=[None,v['tw']])
    if v['lanes']>1:
        co,ci,vl=sch.split(oc,factors=[None,v['ct'],v['lanes']])
    else:
        co,ci=sch.split(oc,factors=[None,v['ct']]); vl=None
    ko,ki=sch.split(ic,factors=[None,v['rk']])
    order=[n,h,wo,co,wi,ci,ko,kh,kw,ki,vl]
    sch.reorder(*[l for l in order if l is not None])
    bx=fuse(sch,[n,h,wo,co]); tx=fuse(sch,[wi,ci])
    sch.reverse_compute_at(writeback,tx)
    sch.bind(bx,'blockIdx.x'); sch.bind(tx,'threadIdx.x')
    for name, buf in [('X',X),('W',W)]:
        if name not in v['shared']: continue
        # Identify reads by buffer identity, not assumed list index (C_local can be a read).
        indices=[i for i,r in enumerate(sch.get(block).reads) if r.buffer.same_as(buf)]
        require(len(indices)==1,f'Cannot identify {name} read')
        cache=sch.cache_read(block,indices[0],'shared')
        sch.compute_at(cache,ko,preserve_unit_loops=True)
        loops=list(sch.get_loops(cache))
        pos=[i for i,l in enumerate(loops) if sch.get(l).same_as(sch.get(ko))]
        require(len(pos)==1,'Cache must be inside reduction tile')
        inner=loops[pos[0]+1:]
        # A unit-size region can have no explicit loop. Give it a loop before binding.
        if not inner:
            inner=[sch.add_unit_loop(cache)]
        load=fuse(sch,inner)
        if v['vec']>1:
            _,lt,vec=sch.split(load,factors=[None,v['threads'],v['vec']])
            sch.vectorize(vec)
        else:
            _,lt=sch.split(load,factors=[None,v['threads']])
        sch.bind(lt,'threadIdx.x')
    # Decompose last: later binding/reorder can require a complete reduction block.
    sch.decompose_reduction(block,ko)
    if vl is not None: sch.unroll(vl)
    return sch


def memory_audit(mod,max_shared):
    rows=[]; sync=0; vectors=0
    for f in mod.functions.values():
        def visit(n):
            nonlocal sync,vectors
            if isinstance(n,tir.Allocate):
                dt=tvm.DataType(str(n.dtype))
                ex=[p5.constant_int(z) for z in n.extents]
                size=(math.prod(ex)*dt.bits*dt.lanes+7)//8 if all(z is not None for z in ex) else None
                scope=str(getattr(n.buffer_var.type_annotation,'storage_scope','unknown'))
                rows.append(dict(scope=scope,dtype=str(n.dtype),bytes=size,extents=[str(z) for z in n.extents]))
            if isinstance(n,tir.Call) and 'tvm_storage_sync' in str(n.op): sync+=1
            if isinstance(n,(tir.BufferLoad,tir.BufferStore)):
                if isinstance(n,tir.BufferLoad): dt=tvm.DataType(str(n.dtype))
                else: dt=tvm.DataType(str(n.value.dtype))
                if dt.lanes>1: vectors+=1
        tir.stmt_functor.post_order_visit(f.body,visit)
    shared=[r for r in rows if r['scope'].startswith('shared')]
    require(all(r['bytes'] is not None for r in shared),'Dynamic shared allocation outside experiment')
    total=sum(r['bytes'] for r in shared)
    require(total<=max_shared,f'Shared allocation {total} exceeds configured cap {max_shared}')
    return dict(allocations=rows,shared_static_bytes_sum=total,storage_sync_nodes=sync,vector_load_store_nodes=vectors,
                note='Static TIR allocation sum, not measured DRAM traffic or hardware register count')


def compile_mod(mod,target,folder,max_shared,sch=None,expect_shared=False):
    folder.mkdir(parents=True,exist_ok=True)
    dump_ir(folder/'scheduled',mod)
    if sch is not None:
        e.dump(folder/'trace.json',sch.trace.as_json())
        (folder/'trace.py').write_text('\n'.join(map(str,sch.trace.as_python()))+'\n')
    trace=c4.DeviceTrace()
    with tvm.transform.PassContext(opt_level=3,instruments=[trace]):
        lib=tvm.build(mod,target=target)
    audit=c4.inspect_device(trace.device)
    require(audit['primfuncs']==1,'Expected one isolated device kernel')
    mem=memory_audit(trace.device,max_shared)
    if expect_shared: require(mem['shared_static_bytes_sum']>0 and mem['storage_sync_nodes']>0,'Requested shared cache or synchronization not present in LowerIntrin')
    dump_ir(folder/'device_LowerIntrin',trace.device)
    e.dump(folder/'dtype_audit.json',audit); e.dump(folder/'memory_audit.json',mem)
    for i,sub in enumerate(lib.imported_modules):
        if sub.type_key=='cuda':
            try:
                cu=sub.get_source('cu')
                if cu and '__global__' in cu: (folder/f'device_{i}.cu').write_text(cu)
            except Exception: pass
    return lib,audit,mem


def evaluate(g,selected,inventory,weights,inputs,target,dev,a,out):
    gid=g['geometry']; sites=g['sites']; spec=dict(inventory[sites[0]])
    for k in ('data_shape','weight_shape','output_shape','strides','dilation','padding'): spec[k]=tuple(spec[k])
    require(spec['groups']==1 and not any(spec['padding']),'Only verified dense raw Conv with external padding')
    path=inputs/f'geometry_{gid:02d}'/'unscheduled.json'
    require(e.sha_file(path)==selected['unscheduled_sha256'],'Unscheduled hash mismatch')
    mod=tvm.ir.load_json(path.read_text()); dest=out/f'geometry_{gid:02d}'; dest.mkdir(exist_ok=True)
    e.dump(dest/'spec.json',spec)
    legacy,legacy_audit=c4.compile_custom(spec,target,dest/'legacy',128)
    baseline=legacy; base_audit=legacy_audit
    if selected['name']!='legacy':
        p=Path(selected['scheduled_json']); require(e.sha_file(p)==selected['scheduled_sha256'],'05b selected IR hash mismatch')
        baseline,base_audit,_=compile_mod(tvm.ir.load_json(p.read_text()),target,dest/'baseline_05b',a.max_shared_bytes)
    rng=np.random.default_rng(a.seed+sites[0]); x=rng.integers(-128,128,size=spec['data_shape'],dtype=np.int8); w=weights[sites[0]]
    xd=tvm.nd.array(x,dev); wd=tvm.nd.array(w,dev); yd=tvm.nd.empty(spec['output_shape'],'int32',dev); args=(xd,wd,yd)
    ref=b5.run(legacy,*args,dev); require(np.array_equal(ref,b5.run(baseline,*args,dev)),'05b baseline vs legacy mismatch')
    stock=c4.compile_stock(spec,target,dev); require(np.array_equal(ref,c4.run_stock(stock,x,w,dev)),'Legacy vs stock mismatch'); del stock
    c4.sample_oracle(x,w,spec,ref,rng,a.oracle_samples)
    rows=[]; libs={}
    for idx,v in enumerate(variants(spec,a.max_threads)):
        name=v['name']; folder=dest/name; row=dict(variant=v,status='RUNNING')
        try:
            sch=memory_schedule(mod,spec,v)
            lib,audit,mem=compile_mod(sch.mod,target,folder,a.max_shared_bytes,sch,expect_shared=bool(v.get('shared')))
        except Exception as exc:
            row.update(status='REJECTED_SCHEDULE' if type(exc).__name__=='ScheduleError' else 'REJECTED_BUILD_OR_DTYPE',error_summary=b5.error_summary(exc),error=traceback.format_exc())
            print('CANDIDATE_REJECT_BUILD',gid,name,row['status'],row['error_summary'],flush=True)
            rows.append(row); e.dump(dest/'candidates.json',rows); continue
        try:
            # Poison output to detect missing writes; input and weight buffers unchanged.
            yd.copyfrom(np.full(spec['output_shape'],0x5a5a5a5a,dtype=np.int32))
            actual=b5.run(lib,*args,dev); require(np.array_equal(actual,ref),'Candidate differs from reference')
            c4.sample_oracle(x,w,spec,actual,rng,a.oracle_samples)
            bench=b5.paired(baseline,lib,args,dev,a,a.repeat,reverse=bool(idx%2))
            require(np.array_equal(b5.run(lib,*args,dev),ref),'Post-benchmark mismatch')
            row.update(status='PASS',exact=True,audit=audit,memory=mem,benchmark=bench,scheduled_sha256=e.sha_file(folder/'scheduled.json'),trace_sha256=e.sha_file(folder/'trace.json'))
            libs[name]=lib
            print('CANDIDATE',gid,name,'base_ms=',round(bench['legacy']['median_ms'],6),'candidate_ms=',round(bench['candidate']['median_ms'],6),'paired=',round(bench['paired_speedup_median'],4),'shared_bytes=',mem['shared_static_bytes_sum'],'sync=',mem['storage_sync_nodes'],flush=True)
        except Exception as exc:
            row.update(status='REJECTED_RUNTIME_OR_CORRECTNESS',error_summary=b5.error_summary(exc),error=traceback.format_exc()); print('CANDIDATE_REJECT_RUNTIME',gid,name,row['error_summary'],flush=True)
        rows.append(row); e.dump(dest/'candidates.json',rows)
    good=sorted([z for z in rows if z['status']=='PASS'],key=lambda z:z['benchmark']['paired_speedup_median'],reverse=True)
    confirms=[]
    for z in good[:a.confirm_top_k]:
        name=z['variant']['name']; q=b5.paired(baseline,libs[name],args,dev,a,a.confirm_repeat,reverse=True)
        threshold=1+a.min_gain/100
        accepted=q['speedup']>=threshold and q['paired_speedup_median']>=threshold and q['candidate_wins']>a.confirm_repeat/2
        confirms.append(dict(name=name,accepted=accepted,benchmark=q))
    eligible=[z for z in confirms if z['accepted']]
    best=max(eligible,key=lambda z:z['benchmark']['paired_speedup_median']) if eligible else None
    chosen=best['name'] if best else 'baseline_05b'; winner=libs[chosen] if best else baseline
    # Final confirmation of all weights for this geometry and three input patterns.
    validations=[]
    for site in sites:
        s=inventory[site]; wv=weights[site]; wdv=tvm.nd.array(wv,dev); rr=np.random.default_rng(a.seed+site+100000)
        for case,xv in [('random',rr.integers(-128,128,size=spec['data_shape'],dtype=np.int8)),('all_min',np.full(spec['data_shape'],-128,dtype=np.int8)),('all_max',np.full(spec['data_shape'],127,dtype=np.int8))]:
            xdv=tvm.nd.array(xv,dev); expected=b5.run(legacy,xdv,wdv,yd,dev)
            yd.copyfrom(np.full(spec['output_shape'],0x5a5a5a5a,dtype=np.int32)); actual=b5.run(winner,xdv,wdv,yd,dev)
            require(np.array_equal(actual,expected),f'Selected schedule mismatch {site}/{case}')
            count=c4.sample_oracle(xv,wv,s,actual,rr,a.oracle_samples)
            validations.append(dict(site=site,case=case,values=int(actual.size),oracle_values=count,exact=True))
    if best:
        folder=dest/chosen; variant=next(z['variant'] for z in rows if z['variant']['name']==chosen)
        selection=dict(name=chosen,policy='TensorIR trace',variant=variant,scheduled_json=str(folder/'scheduled.json'),scheduled_sha256=e.sha_file(folder/'scheduled.json'),trace_json=str(folder/'trace.json'),trace_sha256=e.sha_file(folder/'trace.json'),unscheduled_json=str(path),unscheduled_sha256=e.sha_file(path))
    else:
        selection={k:v for k,v in selected.items() if k not in ('geometry','sites')}
    q=(best or (confirms[0] if confirms else None))
    if q is None:
        control=b5.paired(baseline,baseline,args,dev,a,a.confirm_repeat); bm=control['legacy']['median_ms']
    else: bm=q['benchmark']['legacy']['median_ms']
    cm=best['benchmark']['candidate']['median_ms'] if best else bm
    row=dict(geometry=gid,sites=sites,spec=spec,baseline_05b=selected['name'],baseline_audit=base_audit,candidates=rows,confirmation=confirms,selected=selection,accepted=bool(best),validation=validations,baseline_ms=bm,selected_ms=cm,speedup=bm/cm,weighted_saved_ms=(bm-cm)*len(sites))
    e.dump(dest/'selection.json',row)
    print('GEOMETRY_FINAL',gid,'selected=',selection['name'],'speedup=',round(row['speedup'],4),'validated=',len(validations),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','frontend-dir','step04e-dir','step05a-dir','step05b-dir','out-dir'): p.add_argument('--'+k,required=True)
    p.add_argument('--cuda-target',default='cuda -arch=sm_86'); p.add_argument('--device-id',type=int,default=0); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--geometries',type=int,nargs='+'); p.add_argument('--warmup',type=int,default=3); p.add_argument('--number',type=int,default=20); p.add_argument('--repeat',type=int,default=5); p.add_argument('--confirm-repeat',type=int,default=7); p.add_argument('--confirm-top-k',type=int,default=2)
    p.add_argument('--min-repeat-ms',type=int,default=5); p.add_argument('--min-gain',type=float,default=3.0); p.add_argument('--oracle-samples',type=int,default=32); p.add_argument('--max-threads',type=int,default=256); p.add_argument('--max-shared-bytes',type=int,default=49152)
    a=p.parse_args(); require(min(a.number,a.repeat,a.confirm_repeat,a.confirm_top_k,a.oracle_samples)>0 and min(a.warmup,a.min_repeat_ms,a.min_gain)>=0 and 128<=a.max_threads<=1024 and 0<a.max_shared_bytes<=49152,'Invalid settings')
    src,pa,pb,out=map(Path,(a.step04e_dir,a.step05a_dir,a.step05b_dir,a.out_dir))
    for f in (src,pa,pb): require(not out.resolve().is_relative_to(f.resolve()) and not f.resolve().is_relative_to(out.resolve()),'Separate output directory required')
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',revision='05c_memory_ablation_v1',config=vars(a)); rp=out/'05c_report.json'; e.dump(rp,report)
    try:
        _,sha,_,_,target,dev=e.context(a)
        r,ra,rb=read(src/'04e_report.json'),read(pa/'05a_report.json'),read(pb/'05b_report.json')
        require(r['status']=='LOWERING_FINAL_PASS' and r['exact'] and r['strict_device_tir'] and read(src/'selection.json')==r['selection'],'04e not accepted')
        require(ra['status']=='SCHEDULE_AUDIT_PASS' and ra['isolated_all_exact'] and ra['isolated_geometries']==44,'05a not accepted')
        require(rb['status']=='LOOP_TRANSFORM_PASS' and rb.get('revision')=='05b_v2_bind_before_decompose' and rb.get('candidate_coverage',{}).get('complete') is True,'Complete 05b v2 required')
        require(read(pb/'candidate_coverage.json')==rb['candidate_coverage'] and b5.coverage_summary(rb['geometries'],rb['requested_geometries'])==rb['candidate_coverage'],'05b candidate coverage mismatch')
        for v in (r,ra,rb): require((v['sha256'],v['target'],v['gpu'],v['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Model/target/device/TVM mismatch')
        require(rb['source_04e_sha256']==ra['source_04e_sha256']==e.sha_file(src/'04e_report.json') and rb['source_05a_sha256']==e.sha_file(pa/'05a_report.json') and rb['source_isolated_sha256']==e.sha_file(pa/'isolated_profile.json') and rb['bundle_manifest_sha256']==ra['bundle_manifest_sha256']==e.sha_file(src/'bundle_hashes.json'),'Provenance mismatch')
        require(a.seed==rb['config']['seed'],'Use same seed as 05b')
        selected_root=src/'selected'; hashes=read(src/'bundle_hashes.json')
        require(len(hashes)==r['bundle_file_count'] and set(hashes)=={str(p.relative_to(selected_root)) for p in selected_root.rglob('*') if p.is_file()},'Bundle inventory mismatch'); verify_hashes(selected_root,hashes)
        inputs=selected_root/'scheduling_inputs'; integrated=selected_root/'integrated'; inventory=read(inputs/'conv_inventory.json')
        mod=relay.transform.InferType()(tvm.ir.load_json((integrated/'input_relay.json').read_text())); require(d4.json_value(d4.inventory_from(mod,target))==inventory,'Conv inventory changed')
        canonical=c4.canonicalize(mod,target); weights={i:z.args[1].data.numpy() for i,z in enumerate(c4.collect(canonical,'nn.conv2d'))}
        require(len(weights)==len(inventory)==63 and all(hashlib.sha256(weights[s['index']].tobytes()).hexdigest()==s['weight_sha256'] for s in inventory),'Weight hash mismatch')
        groups={g['geometry']:g for g in rb['geometries']}; selected=read(pb/'selected_schedules.json'); by_sel={s['geometry']:s for s in selected}
        require(len(groups)==len(selected)==len(by_sel)==rb['completed_geometries'] and set(groups)==set(by_sel),'05b coverage mismatch')
        for gid,g in groups.items():
            s=by_sel[gid]; require(s==dict(geometry=gid,sites=g['sites'],**g['selected']),'05b selection differs from report')
            require(g['spec']==inventory[g['sites'][0]] and all(c4.key(inventory[i])==c4.key(g['spec']) for i in g['sites']),'Geometry mismatch')
            require(len(g['validation'])==3*len(g['sites']) and all(v['exact'] for v in g['validation']),'05b selected correctness missing')
            for pk,hk in [('scheduled_json','scheduled_sha256'),('unscheduled_json','unscheduled_sha256'),('trace_json','trace_sha256')]:
                if s[pk] is not None: require(e.sha_file(Path(s[pk]))==s[hk],f'05b {pk} changed')
        ids=list(dict.fromkeys(a.geometries or rb['requested_geometries'])); require(ids and set(ids)<=set(groups),'05c requires a completed 05b geometry')
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(src/'04e_report.json'),source_05a_sha256=e.sha_file(pa/'05a_report.json'),source_05b_sha256=e.sha_file(pb/'05b_report.json'),source_05b_selection_sha256=e.sha_file(pb/'selected_schedules.json'),bundle_manifest_sha256=e.sha_file(src/'bundle_hashes.json'),requested_geometries=ids,gpu_before=p5.smi(),scope='Isolated raw Conv only; no full-network accuracy or latency claim')
        print('PROVENANCE_PASS',ids,flush=True)
        report['planned_candidates']=sum(len(variants(groups[gid]['spec'],a.max_threads)) for gid in ids)
        print('PLANNED_CANDIDATES',report['planned_candidates'],flush=True)
        rows=[]
        for gid in ids:
            print('GEOMETRY_BEGIN',gid,groups[gid]['spec']['weight_shape'],flush=True)
            rows.append(evaluate(groups[gid],by_sel[gid],inventory,weights,inputs,target,dev,a,out)); report['geometries']=rows; e.dump(rp,report)
            # Keep selections from 05b for any geometry not included in this run.
            merged={g:dict(s) for g,s in by_sel.items()}
            for z in rows: merged[z['geometry']]=dict(geometry=z['geometry'],sites=z['sites'],**z['selected'])
            e.dump(out/'selected_schedules.json',[merged[g] for g in rb['requested_geometries']])
            p5.csv_rows(out/'geometry_summary.csv',[{k:z[k] for k in ('geometry','sites','baseline_05b','baseline_ms','selected_ms','speedup','accepted','weighted_saved_ms')}|{'selected':z['selected']['name']} for z in rows])
            p5.csv_rows(out/'candidate_summary.csv',[dict(geometry=z['geometry'],variant=c['variant']['name'],status=c['status'],baseline_ms=c.get('benchmark',{}).get('legacy',{}).get('median_ms'),candidate_ms=c.get('benchmark',{}).get('candidate',{}).get('median_ms'),speedup=c.get('benchmark',{}).get('speedup'),shared_bytes=c.get('memory',{}).get('shared_static_bytes_sum'),sync_nodes=c.get('memory',{}).get('storage_sync_nodes'),vector_nodes=c.get('memory',{}).get('vector_load_store_nodes'),paired_speedup_median=c.get('benchmark',{}).get('paired_speedup_median'),error_summary=c.get('error_summary')) for z in rows for c in z['candidates']])
        coverage=coverage_summary(rows,ids,a.max_threads)
        counts=coverage['candidate_status_counts']
        complete=coverage['complete'] and coverage['expected_candidates']==report['planned_candidates']
        e.dump(out/'candidate_coverage.json',coverage)
        status=('MEMORY_OPT_PASS' if set(ids)==set(groups) else 'MEMORY_OPT_PARTIAL') if complete else 'MEMORY_OPT_REVIEW'
        report.update(status=status,candidate_status_counts=dict(counts),candidate_coverage=coverage,completed_geometries=len(rows),accepted_geometries=sum(z['accepted'] for z in rows),validated_sites=sum(len(z['sites']) for z in rows),validated_output_values=sum(v['values'] for z in rows for v in z['validation']),oracle_values=sum(v['oracle_values'] for z in rows for v in z['validation']),weighted_isolated_baseline_ms=sum(z['baseline_ms']*len(z['sites']) for z in rows),weighted_isolated_selected_ms=sum(z['selected_ms']*len(z['sites']) for z in rows),gpu_after=p5.smi(),selection_sha256=e.sha_file(out/'selected_schedules.json'),note='No model rebuild. Untested 05b geometries keep their selected schedule; remaining 32 geometries keep 04d. Timings are isolated weighted sums, not full-network latency.')
        e.dump(rp,report); print('FINAL',status,'accepted=',report['accepted_geometries'],'candidates=',dict(counts),'coverage=',coverage['complete'],'weighted_ms=',report['weighted_isolated_baseline_ms'],'->',report['weighted_isolated_selected_ms'],flush=True)
        if status=='MEMORY_OPT_REVIEW': raise SystemExit(2)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); raise


if __name__=='__main__': main()
