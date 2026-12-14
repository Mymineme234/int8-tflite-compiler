#!/usr/bin/env python3
"""05b: manual TensorIR loop transformations for verified INT8 Conv2D.
Revision 2: bind before reduction decomposition; require complete candidate coverage.
Standalone kernels only. No graph replacement, shared-cache optimization or tensorization.
Every candidate is checked against the legacy direct kernel and an independent CPU oracle.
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

p5 = importlib.import_module('05a_schedule_audit')
v4, c4, d4, e = p5.v4, p5.c4, p5.d4, p5.e
read, require, verify_hashes = v4.read, v4.require, v4.verify_hashes
dump_ir = importlib.import_module('04a_integer_resize_lowering').dump_ir


def variant_specs(spec):
    """Ablation: thread count, 2D output tiles, reduction unroll, reduction order."""
    ci, co = spec['weight_shape'][2:]; kh, kw = spec['weight_shape'][:2]
    rows = [dict(name=f'flat{t}', kind='flat', threads=t) for t in (128, 32, 64, 256, 512)]
    for c in (16, 32, 64):
        if c <= co:
            rows.append(dict(name=f'tile128_c{c}', kind='tile', threads=128, channel_tile=c, spatial_tile=128//c))
    if co < 16:
        rows.append(dict(name=f'tile128_c{co}', kind='tile', threads=128, channel_tile=co, spatial_tile=128//co))
    if kh*kw > 1:
        rows.append(dict(name='flat128_unroll_hw', kind='flat', threads=128, unroll_hw=True))
    for k in (4, 8):
        if ci % k == 0:
            rows.append(dict(name=f'flat128_unroll_ci{k}',kind='flat',threads=128,ci_unroll=k))
    if kh*kw > 1 and ci % 4 == 0:
        rows.append(dict(name='flat128_reorder_ci4',kind='flat',threads=128,ci_unroll=4,reorder_ci=True))
    return rows


def make_schedule(mod, spec, variant):
    # The input is the BLOCK TensorIR from 04c/04e, not already lowered TE TIR.
    sch = tir.Schedule(mod, debug_mask='all')
    block = sch.get_block('lab_direct_conv', func_name='main')
    require(len(sch.get(block).iter_vars)==7, 'Unexpected Conv block axes')
    loops = list(sch.get_loops(block))
    expected = list(spec['output_shape']) + list(spec['weight_shape'][:3])
    actual = [int(sch.get(l).extent) for l in loops]
    # te.create_prim_func usually retains unit loops. Permit only removal of unit loops.
    axes = []
    j = 0
    for i, v in enumerate(expected):
        if j < len(actual) and actual[j] == v:
            axes.append(loops[j]); j += 1
        elif v == 1:
            axes.append(None)
        else:
            raise RuntimeError(f'Unexpected loop extents: {actual}, expected {expected}')
    require(j==len(loops), 'Unexpected extra loops')
    n,h,w,oc,kh,kw,ic = axes
    require(oc is not None and ic is not None, 'Missing channel axes')
    def fuse_many(ls):
        ls = [l for l in ls if l is not None]
        require(bool(ls), 'Empty fused axis')
        return sch.fuse(*ls) if len(ls)>1 else ls[0]
    if variant['kind']=='flat':
        flat=fuse_many([n,h,w,oc]); bx,tx=sch.split(flat,factors=[None,variant['threads']])
    else:
        p=fuse_many([n,h,w])
        po,pi=sch.split(p,factors=[None,variant['spatial_tile']])
        oo,oi=sch.split(oc,factors=[None,variant['channel_tile']])
        sch.reorder(po,oo,pi,oi)
        bx=sch.fuse(po,oo); tx=sch.fuse(pi,oi)
    # Keep the original reduction block (including T.init) intact for
    # split/reorder/bind, which require compact dataflow. Only then separate
    # initialization from updates. Never disable Schedule legality checks.
    red=[l for l in (kh,kw,ic) if l is not None]
    unroll=[]
    if variant.get('ci_unroll'):
        io,ii=sch.split(ic,factors=[None,variant['ci_unroll']])
        red=[l for l in (kh,kw,io,ii) if l is not None]
        if variant.get('reorder_ci'):
            red=[io]+[l for l in (kh,kw) if l is not None]+[ii]
            sch.reorder(*red)
        unroll=[ii]
    elif variant.get('unroll_hw'):
        unroll=[l for l in (kh,kw) if l is not None]
    sch.bind(bx,'blockIdx.x')
    sch.bind(tx,'threadIdx.x')
    if unroll:
        # Unroll only serial reduction loops, never the thread-binding loops.
        # The reduction init remains exactly once per spatial output.
        sch.decompose_reduction(block,red[0])
        for l in unroll:
            sch.unroll(l)
    return sch


def variant_family(variant):
    if variant.get('reorder_ci'):
        return 'reorder_ci4'
    if variant.get('ci_unroll'):
        return f"unroll_ci{variant['ci_unroll']}"
    if variant.get('unroll_hw'):
        return 'unroll_hw'
    return variant['kind']


def error_summary(exc):
    lines=[line.strip() for line in str(exc).splitlines() if line.strip()]
    for line in lines:
        if 'Error message:' in line:
            return line[:1000]
    for line in lines:
        if 'ScheduleError:' in line and 'primitive' in line:
            return line[:1000]
    return (lines[-1] if lines else type(exc).__name__)[:1000]


def coverage_summary(rows, requested_ids):
    """A valid fallback is not a completed ablation. PASS needs every planned trial."""
    families=Counter(); counts=Counter(); missing=[]; unexpected=[]
    failed=[]; expected_total=0
    for row in rows:
        gid=row['geometry']
        expected={v['name']:v for v in variant_specs(row['spec'])}
        actual=Counter(c['variant']['name'] for c in row['candidates'])
        expected_total+=len(expected)
        for name, v in expected.items():
            families[(variant_family(v),'expected')]+=1
            if actual[name]==0:
                missing.append(dict(geometry=gid,variant=name))
        for name,n in actual.items():
            if name not in expected or n!=1:
                unexpected.append(dict(geometry=gid,variant=name,count=n))
        for c in row['candidates']:
            name=c['variant']['name']; fam=variant_family(c['variant'])
            status=c['status']; counts[status]+=1
            ok=(status=='PASS' and c.get('exact') is True and
                c.get('audit',{}).get('unexpected_dtypes')=={} and
                c.get('audit',{}).get('primfuncs')==1 and
                c['variant']==expected.get(name))
            families[(fam,'passed' if ok else 'failed')]+=1
            if not ok:
                failed.append(dict(geometry=gid,variant=name,status=status,
                                   error=c.get('error_summary','Missing or invalid correctness/audit evidence')))
    gids=[r['geometry'] for r in rows]
    complete=(gids==list(requested_ids) and not missing and not unexpected and
              not failed and counts['PASS']==expected_total)
    family_rows={f:{k:families[(f,k)] for k in ('expected','passed','failed')}
                 for f in sorted({f for f,k in families})}
    return dict(complete=complete,expected_candidates=expected_total,
                candidate_status_counts=dict(counts),family_counts=family_rows,
                missing=missing,unexpected=unexpected,failed=failed)


def compile_variant(mod, spec, variant, target, folder):
    folder.mkdir(parents=True,exist_ok=True)
    sch=make_schedule(mod,spec,variant)
    dump_ir(folder/'scheduled',sch.mod)
    e.dump(folder/'trace.json',sch.trace.as_json())
    (folder/'trace.py').write_text('\n'.join(str(x) for x in sch.trace.as_python())+'\n')
    trace=c4.DeviceTrace()
    with tvm.transform.PassContext(opt_level=3,instruments=[trace]):
        lib=tvm.build(sch.mod,target=target)
    audit=c4.inspect_device(trace.device)
    require(audit['primfuncs']==1, 'Expected one isolated Conv device function')
    dump_ir(folder/'device_LowerIntrin',trace.device)
    e.dump(folder/'dtype_audit.json',audit)
    for i, sub in enumerate(lib.imported_modules):
        if sub.type_key=='cuda':
            try:
                cu=sub.get_source('cu')
                if cu and '__global__' in cu: (folder/f'device_{i}.cu').write_text(cu)
            except Exception: pass
    return lib,audit


def run(lib, xd, wd, yd, dev):
    lib(xd,wd,yd); dev.sync(); return yd.numpy()


def paired(base, candidate, args, dev, a, repeat, reverse=False):
    """Same direct PackedFunc interface, buffers preallocated, no transfer timed."""
    libs={'legacy':base,'candidate':candidate}
    for _ in range(a.warmup):
        for lib in libs.values(): lib(*args); dev.sync()
    timers={k:lib.time_evaluator(lib.entry_name,dev,number=a.number,repeat=1,min_repeat_ms=a.min_repeat_ms) for k,lib in libs.items()}
    samples={k:[] for k in libs}
    for i in range(repeat):
        order=list(libs)
        if (i+int(reverse))%2: order.reverse()
        for k in order:
            ms=float(timers[k](*args).results[0])*1000
            require(math.isfinite(ms) and ms>0,'Invalid GPU timing')
            samples[k].append(ms)
    result={k:p5.stats(v) for k,v in samples.items()}
    ratios=[b/c for b,c in zip(samples['legacy'],samples['candidate'])]
    result.update(speedup=result['legacy']['median_ms']/result['candidate']['median_ms'],paired_speedup_median=float(np.median(ratios)),candidate_wins=sum(c<b for b,c in zip(samples['legacy'],samples['candidate'])))
    return result


def evaluate_geometry(k, inventory, weights, inputs, target, dev, a, out):
    gid=k['geometry']; sites=k['sites']; spec=dict(inventory[sites[0]])
    for name in ('data_shape','weight_shape','output_shape','strides','dilation','padding'): spec[name]=tuple(spec[name])
    require(not any(spec['padding']) and spec['groups']==1,'05b covers actual zero internal padding dense Conv only')
    path=inputs/f'geometry_{gid:02d}'/'unscheduled.json'
    require(e.sha_file(path)==k['unscheduled_sha256'],'Unscheduled IR changed since 05a')
    mod=tvm.ir.load_json(path.read_text())
    require(len(mod.functions)==1 and isinstance(mod['main'],tir.PrimFunc),'Expected one block PrimFunc')
    dest=out/f'geometry_{gid:02d}'; dest.mkdir(exist_ok=True)
    e.dump(dest/'spec.json',spec)
    legacy,legacy_audit=c4.compile_custom(spec,target,dest/'legacy',128)
    rng=np.random.default_rng(a.seed+spec['index'])
    x=rng.integers(-128,128,size=spec['data_shape'],dtype=np.int8); w=weights[spec['index']]
    xd=tvm.nd.array(x,dev); wd=tvm.nd.array(w,dev); yd=tvm.nd.empty(spec['output_shape'],'int32',dev)
    args=(xd,wd,yd)
    ref=run(legacy,*args,dev)
    stock=c4.compile_stock(spec,target,dev)
    require(np.array_equal(ref,c4.run_stock(stock,x,w,dev)),'Legacy vs stock mismatch')
    c4.sample_oracle(x,w,spec,ref,rng,a.oracle_samples)
    del stock
    results=[]; candidates={}
    for idx, variant in enumerate(variant_specs(spec)):
        name=variant['name']; row=dict(variant=variant,status='RUNNING'); folder=dest/name
        try:
            lib,audit=compile_variant(mod,spec,variant,target,folder)
        except Exception as exc:
            status='REJECTED_SCHEDULE' if type(exc).__name__=='ScheduleError' else 'REJECTED_BUILD_OR_DTYPE'
            row.update(status=status,error_type=type(exc).__name__,error_summary=error_summary(exc),error=traceback.format_exc()); results.append(row)
            print('CANDIDATE_REJECT',gid,name,status,row['error_summary'],flush=True)
            e.dump(dest/'candidates.json',results); continue
        # Fail closed on runtime or arithmetic mismatch; not a selectable schedule.
        try:
            actual=run(lib,*args,dev)
            require(np.array_equal(actual,ref),'Candidate output differs from legacy')
            c4.sample_oracle(x,w,spec,actual,rng,a.oracle_samples)
            bench=paired(legacy,lib,args,dev,a,a.repeat,reverse=bool(idx%2))
            require(np.array_equal(run(lib,*args,dev),ref),'Candidate changed after timing')
            row.update(status='PASS',exact=True,audit=audit,benchmark=bench,scheduled_sha256=e.sha_file(folder/'scheduled.json'),trace_sha256=e.sha_file(folder/'trace.json'))
            candidates[name]=lib
            print('CANDIDATE',gid,name,'legacy_ms=',round(bench['legacy']['median_ms'],6),'candidate_ms=',round(bench['candidate']['median_ms'],6),'speedup=',round(bench['speedup'],4),flush=True)
        except Exception as exc:
            row.update(status='REJECTED_RUNTIME_OR_CORRECTNESS',error_type=type(exc).__name__,error_summary=error_summary(exc),error=traceback.format_exc())
            print('CANDIDATE_REJECT',gid,name,row['status'],row['error_summary'],flush=True)
        results.append(row); e.dump(dest/'candidates.json',results)
    good=[r for r in results if r['status']=='PASS']
    require(any(r['variant']['name']=='flat128' for r in good),'TensorIR flat128 control must compile and match')
    best=max(good,key=lambda r:r['benchmark']['paired_speedup_median'])
    best_name=best['variant']['name']; best_lib=candidates[best_name]
    confirm=paired(legacy,best_lib,args,dev,a,a.confirm_repeat,reverse=True)
    accepted=confirm['speedup']>=1+a.min_gain/100 and confirm['paired_speedup_median']>=1+a.min_gain/100 and confirm['candidate_wins']>a.confirm_repeat/2
    chosen=best_name if accepted else 'legacy'; winner=best_lib if accepted else legacy
    # Confirm the chosen schedule on ALL actual weight tensors in this geometry,
    # including extreme input patterns. No assumption that identical shapes imply identical weights.
    validation=[]
    for site in sites:
        s=dict(inventory[site]); wv=weights[site]; wdv=tvm.nd.array(wv,dev)
        rr=np.random.default_rng(a.seed+site+100000)
        for case,xv in [('random',rr.integers(-128,128,size=spec['data_shape'],dtype=np.int8)),('all_min',np.full(spec['data_shape'],-128,dtype=np.int8)),('all_max',np.full(spec['data_shape'],127,dtype=np.int8))]:
            xdv=tvm.nd.array(xv,dev)
            expected=run(legacy,xdv,wdv,yd,dev); actual=run(winner,xdv,wdv,yd,dev)
            require(np.array_equal(actual,expected),f'Final selected schedule mismatch site={site} case={case}')
            count=c4.sample_oracle(xv,wv,s,actual,rr,a.oracle_samples)
            validation.append(dict(site=site,case=case,values=int(actual.size),oracle_values=count,exact=True))
    selected=dict(name=chosen,policy='TensorIR trace' if accepted else 'keep 04c TE root schedule',variant=best['variant'] if accepted else None,scheduled_json=str(dest/chosen/'scheduled.json'),scheduled_sha256=e.sha_file(dest/chosen/'scheduled.json'),trace_json=str(dest/chosen/'trace.json') if accepted else None,trace_sha256=e.sha_file(dest/chosen/'trace.json') if accepted else None,unscheduled_json=str(path),unscheduled_sha256=k['unscheduled_sha256'])
    row=dict(geometry=gid,sites=sites,spec=spec,total_macs=k['total_macs'],historical_05a_ms=k['custom_median_ms'],candidates=results,best_trial=best_name,confirmation=confirm,selected=selected,validation=validation,legacy_audit=legacy_audit,legacy_ms=confirm['legacy']['median_ms'],selected_ms=confirm['candidate']['median_ms'] if accepted else confirm['legacy']['median_ms'],speedup=confirm['speedup'] if accepted else 1.0,accepted=accepted)
    row['weighted_saved_ms']=(row['legacy_ms']-row['selected_ms'])*len(sites)
    e.dump(dest/'selection.json',row)
    print('GEOMETRY_FINAL',gid,'best=',best_name,'selected=',chosen,'speedup=',round(row['speedup'],4),'validation=',len(validation),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--frontend-dir',required=True)
    p.add_argument('--step04e-dir',required=True); p.add_argument('--step05a-dir',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--cuda-target',default='cuda -arch=sm_86'); p.add_argument('--device-id',type=int,default=0)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--extra-geometries',type=int,nargs='*',default=[0,28]); p.add_argument('--geometries',type=int,nargs='+',help='Override top-k and extras')
    p.add_argument('--warmup',type=int,default=3); p.add_argument('--number',type=int,default=20); p.add_argument('--repeat',type=int,default=5); p.add_argument('--confirm-repeat',type=int,default=7)
    p.add_argument('--min-repeat-ms',type=int,default=5); p.add_argument('--min-gain',type=float,default=3.0); p.add_argument('--oracle-samples',type=int,default=32)
    a=p.parse_args(); require(1<=a.top_k<=44 and min(a.number,a.repeat,a.confirm_repeat,a.oracle_samples)>0 and min(a.min_repeat_ms,a.warmup,a.min_gain)>=0,'Invalid settings')
    src=Path(a.step04e_dir); prev=Path(a.step05a_dir); out=Path(a.out_dir)
    for f in (src,prev): require(not out.resolve().is_relative_to(f.resolve()) and not f.resolve().is_relative_to(out.resolve()),'Separate output folder required')
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',revision='05b_v2_bind_before_decompose',config=vars(a)); rp=out/'05b_report.json'; e.dump(rp,report)
    try:
        _,sha,_,_,target,dev=e.context(a)
        r=read(src/'04e_report.json'); ra=read(prev/'05a_report.json'); sel=read(src/'selection.json')
        require(r['status']=='LOWERING_FINAL_PASS' and r['exact'] and r['strict_device_tir'] and sel==r['selection'],'04e not accepted')
        require(ra['status']=='SCHEDULE_AUDIT_PASS' and ra['isolated_all_exact'] and ra['graph_site_mapping_complete'] and ra['isolated_geometries']==44,'05a incomplete')
        for v in (r,ra): require((v['sha256'],v['target'],v['gpu'],v['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Model/device/TVM mismatch')
        require(ra['source_04e_sha256']==e.sha_file(src/'04e_report.json') and ra['bundle_manifest_sha256']==e.sha_file(src/'bundle_hashes.json'),'05a provenance mismatch')
        require(a.seed==ra['config']['seed'],'Use same seed as 05a')
        selected=src/'selected'; hashes=read(src/'bundle_hashes.json')
        require(len(hashes)==r['bundle_file_count'] and set(hashes)=={str(p.relative_to(selected)) for p in selected.rglob('*') if p.is_file()},'Bundle file inventory mismatch')
        verify_hashes(selected,hashes)
        inputs=selected/'scheduling_inputs'; integrated=selected/'integrated'
        inventory=read(inputs/'conv_inventory.json'); require(len(inventory)==63,'Wrong Conv count')
        mod=relay.transform.InferType()(tvm.ir.load_json((integrated/'input_relay.json').read_text()))
        require(d4.json_value(d4.inventory_from(mod,target))==inventory,'Conv inventory changed')
        canonical=c4.canonicalize(mod,target); calls=c4.collect(canonical,'nn.conv2d'); weights={i:z.args[1].data.numpy() for i,z in enumerate(calls)}
        require(len(weights)==63 and all(hashlib.sha256(weights[s['index']].tobytes()).hexdigest()==s['weight_sha256'] for s in inventory),'Weight hash mismatch')
        isolated=read(prev/'isolated_profile.json'); priorities=read(prev/'05b_priorities.json')
        require(priorities==ra['priorities'],'Priority list differs from report')
        by_gid={k['geometry']:k for k in isolated}; require(len(isolated)==len(by_gid)==44 and set(by_gid)==set(range(44)),'Isolated geometry coverage mismatch')
        require(sorted(i for k in isolated for i in k['sites'])==list(range(63)),'Site coverage mismatch')
        for k in isolated:
            require(k['exact'] and k['site_count']==len(k['sites']) and k['total_macs']==sum(inventory[i]['macs'] for i in k['sites']),'Invalid 05a isolated result')
            require(k['spec']==inventory[k['sites'][0]] and all(c4.key(inventory[i])==c4.key(k['spec']) for i in k['sites']),'Geometry/spec mismatch')
            path=inputs/f"geometry_{k['geometry']:02d}"/'unscheduled.json'
            require(e.sha_file(path)==k['unscheduled_sha256'],'05a TIR hash mismatch')
        require({x['geometry'] for x in priorities}==set(by_gid),'Priority coverage mismatch')
        ids=list(dict.fromkeys(a.geometries if a.geometries is not None else [k['geometry'] for k in priorities[:a.top_k]]+a.extra_geometries))
        require(ids and set(ids)<=set(by_gid),'Invalid requested geometries')
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(src/'04e_report.json'),source_05a_sha256=e.sha_file(prev/'05a_report.json'),source_isolated_sha256=e.sha_file(prev/'isolated_profile.json'),bundle_manifest_sha256=e.sha_file(src/'bundle_hashes.json'),requested_geometries=ids,requested_sites=sum(by_gid[i]['site_count'] for i in ids),requested_macs=sum(by_gid[i]['total_macs'] for i in ids),gpu_before=p5.smi(),scope='Isolated raw Conv2D only; no full-model mAP or speedup claim')
        print('PROVENANCE_PASS','geometries=',ids,'sites=',report['requested_sites'],'MACs=',report['requested_macs'],flush=True)
        report['planned_candidates']=sum(len(variant_specs(by_gid[gid]['spec'])) for gid in ids)
        print('PLANNED_CANDIDATES',report['planned_candidates'],flush=True)
        rows=[]
        for gid in ids:
            print('GEOMETRY_BEGIN',gid,by_gid[gid]['spec']['weight_shape'],flush=True)
            row=evaluate_geometry(by_gid[gid],inventory,weights,inputs,target,dev,a,out); rows.append(row)
            report['geometries']=rows; e.dump(rp,report)
            e.dump(out/'selected_schedules.json',[dict(geometry=z['geometry'],sites=z['sites'],**z['selected']) for z in rows])
            p5.csv_rows(out/'geometry_summary.csv',[
                {k:z[k] for k in ('geometry','sites','legacy_ms','selected_ms','speedup','accepted','best_trial','weighted_saved_ms')} |
                {'selected':z['selected']['name'],
                 'expected_candidates':len(variant_specs(z['spec'])),
                 'passed_candidates':sum(c['status']=='PASS' for c in z['candidates']),
                 'confirmation_paired_speedup':z['confirmation']['paired_speedup_median'],
                 'confirmation_wins':z['confirmation']['candidate_wins'],
                 'confirmation_count':z['confirmation']['candidate']['count']}
                for z in rows])
            p5.csv_rows(out/'candidate_summary.csv',[
                dict(geometry=z['geometry'],variant=c['variant']['name'],family=variant_family(c['variant']),status=c['status'],
                     legacy_ms=c.get('benchmark',{}).get('legacy',{}).get('median_ms'),
                     candidate_ms=c.get('benchmark',{}).get('candidate',{}).get('median_ms'),
                     speedup=c.get('benchmark',{}).get('speedup'),
                     paired_speedup_median=c.get('benchmark',{}).get('paired_speedup_median'),
                     candidate_wins=c.get('benchmark',{}).get('candidate_wins'),
                     error_summary=c.get('error_summary'))
                for z in rows for c in z['candidates']])
        coverage=coverage_summary(rows,ids)
        counts=coverage['candidate_status_counts']
        complete=coverage['complete'] and coverage['expected_candidates']==report['planned_candidates']
        e.dump(out/'candidate_coverage.json',coverage)
        print('CANDIDATE_COVERAGE',coverage['family_counts'],'complete=',complete,flush=True)
        report.update(status='LOOP_TRANSFORM_PASS' if complete else 'LOOP_TRANSFORM_REVIEW',candidate_coverage=coverage,candidate_status_counts=dict(counts),completed_geometries=len(rows),accepted_geometries=sum(z['accepted'] for z in rows),validated_sites=sum(len(z['sites']) for z in rows),validated_output_values=sum(v['values'] for z in rows for v in z['validation']),oracle_values=sum(v['oracle_values'] for z in rows for v in z['validation']),weighted_isolated_legacy_ms=sum(z['legacy_ms']*len(z['sites']) for z in rows),weighted_isolated_selected_ms=sum(z['selected_ms']*len(z['sites']) for z in rows),gpu_after=p5.smi(),note='PASS requires all planned candidates to compile, satisfy the device dtype audit and match the reference. REVIEW selections are provisional. Weighted isolated sums are not whole-model latency. Unselected geometries retain 04d schedule. No model rebuild.',next='05c: cache_read/cache_write, shared/local scopes and vectorization on unscheduled block TIR; use 05b trace as reference, not mandatory starting point')
        e.dump(rp,report)
        print('FINAL',report['status'],'geometries=',len(rows),'accepted=',report['accepted_geometries'],'candidate_counts=',dict(counts),'weighted_ms=',report['weighted_isolated_legacy_ms'],'->',report['weighted_isolated_selected_ms'],flush=True)
        if not complete: raise SystemExit(2)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); raise

if __name__=='__main__': main()
