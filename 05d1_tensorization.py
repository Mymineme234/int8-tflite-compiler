#!/usr/bin/env python3
"""05d1: real INT8 Conv DP4A pilot, including a true TIR tensorize candidate.
All timings include on-device packing. Raw NHWC/HWIO ABI is unchanged.
The one documented 05c rejection can be explicitly waived; no unchecked winner is used.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import re
from pathlib import Path
import traceback
import numpy as np
import tvm
from tvm import relay, te, tir
from tvm.script import tir as T

m5=importlib.import_module('05c_memory_optimization')
b5,p5,c4,d4,e=m5.b5,m5.p5,m5.c4,m5.d4,m5.e
read,require,verify_hashes,dump_ir=m5.read,m5.require,m5.verify_hashes,m5.dump_ir


def upstream(a,target,dev,sha):
    src,pc=Path(a.step04e_dir),Path(a.step05c_dir)
    r,rc=read(src/'04e_report.json'),read(pc/'05c_report.json')
    require(r['status']=='LOWERING_FINAL_PASS' and r['exact'] and r['strict_device_tir'],'04e incomplete')
    for z in (r,rc):
        require((z['sha256'],z['target'],z['gpu'],z['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Model/target/device/version mismatch')
    require(rc['source_04e_sha256']==e.sha_file(src/'04e_report.json') and rc['bundle_manifest_sha256']==e.sha_file(src/'bundle_hashes.json'),'04e provenance mismatch')
    pa,pb=Path(rc['config']['step05a_dir']),Path(rc['config']['step05b_dir'])
    require(rc['source_05a_sha256']==e.sha_file(pa/'05a_report.json') and rc['source_05b_sha256']==e.sha_file(pb/'05b_report.json') and rc['source_05b_selection_sha256']==e.sha_file(pb/'selected_schedules.json'),'05a/05b provenance mismatch')
    cov=m5.coverage_summary(rc['geometries'],rc['requested_geometries'],rc['config']['max_threads'])
    require(cov==rc['candidate_coverage']==read(pc/'candidate_coverage.json'),'05c coverage mismatch')
    waiver=(rc['status']=='MEMORY_OPT_REVIEW' and len(cov['failed'])==1 and not cov['missing'] and not cov['unexpected'] and cov['candidate_status_counts']=={'PASS':104,'REJECTED_BUILD_OR_DTYPE':1} and cov['failed'][0]['geometry']==25 and cov['failed'][0]['variant']=='shared_xw_smallk' and 'Wrong stage_pipeline' in cov['failed'][0]['error'])
    require((rc['status']=='MEMORY_OPT_PASS' and cov['complete']) or (a.allow_05c_review and waiver),'05c incomplete: only the documented Geometry 25 rejection may be waived')
    root=src/'selected'; hashes=read(src/'bundle_hashes.json'); require(len(hashes)==r['bundle_file_count'],'Bundle count mismatch'); verify_hashes(root,hashes)
    sels=read(pc/'selected_schedules.json'); require(e.sha_file(pc/'selected_schedules.json')==rc['selection_sha256'],'05c selection hash mismatch')
    groups={g['geometry']:g for g in rc['geometries']}; by={s['geometry']:s for s in sels}
    require(len(groups)==len(by)==len(sels)==12 and set(groups)==set(by),'Expected complete 12 geometry pilot')
    for gid,g in groups.items():
        s=by[gid]; require(s==dict(geometry=gid,sites=g['sites'],**g['selected']),'Selection not from verified report')
        require(len(g['validation'])==3*len(g['sites']) and all(v['exact'] for v in g['validation']),'Selected kernel missing correctness evidence')
        if g['accepted']:
            chosen=[v for v in g['candidates'] if v['variant']['name']==s['name']]
            require(len(chosen)==1 and chosen[0]['status']=='PASS' and chosen[0]['exact'] and not chosen[0]['audit']['unexpected_dtypes'],'Selected failed candidate')
        for pk,hk in [('scheduled_json','scheduled_sha256'),('unscheduled_json','unscheduled_sha256'),('trace_json','trace_sha256')]:
            if s[pk] is not None: require(e.sha_file(Path(s[pk]))==s[hk],f'05c {pk} changed')
    inv=read(root/'scheduling_inputs/conv_inventory.json')
    mod=relay.transform.InferType()(tvm.ir.load_json((root/'integrated/input_relay.json').read_text()))
    require(d4.json_value(d4.inventory_from(mod,target))==inv,'Conv inventory changed')
    canon=c4.canonicalize(mod,target); weights={i:z.args[1].data.numpy() for i,z in enumerate(c4.collect(canon,'nn.conv2d'))}
    require(len(weights)==len(inv)==63 and all(hashlib.sha256(weights[i].tobytes()).hexdigest()==s['weight_sha256'] for i,s in enumerate(inv)),'Weight hash mismatch')
    for gid,g in groups.items():
        require(g['spec']==inv[g['sites'][0]] and all(c4.key(inv[i])==c4.key(g['spec']) for i in g['sites']),'Geometry mismatch')
    return r,rc,root,mod,inv,weights,groups,by,waiver


def pack4(values):
    # Mask each signed byte before shifting; no signed overflow or INT64.
    v=tir.const(0,'uint32')
    for i,x in enumerate(values):
        v=tir.bitwise_or(v,tir.shift_left(tir.bitwise_and(x.astype('uint32'),tir.const(255,'uint32')),tir.const(8*i,'uint32')))
    return v.astype('int32')


def packed_conv(spec):
    require(not any(spec['padding']) and spec['groups']==1,'Raw dense Conv only')
    kh,kw,ci,co=spec['weight_shape']; require(ci%4==0,'CI must divide by 4')
    sh,sw=spec['strides']; dh,dw=spec['dilation']
    x=te.placeholder(spec['data_shape'],'int8',name='X'); w=te.placeholder(spec['weight_shape'],'int8',name='W')
    ry=te.reduce_axis((0,kh),'ry'); rx=te.reduce_axis((0,kw),'rx'); k=te.reduce_axis((0,ci//4),'rc4')
    def term(n,h,j,o):
        a=pack4([x[n,h*sh+ry*dh,j*sw+rx*dw,k*4+i] for i in range(4)])
        b=pack4([w[ry,rx,k*4+i,o] for i in range(4)])
        return te.sum(tir.call_pure_extern('int32','__dp4a',a,b,tir.const(0,'int32')),axis=[ry,rx,k])
    y=te.compute(spec['output_shape'],term,name='lab_direct_conv',tag='conv2d_nhwc')
    return tvm.IRModule({'main':te.create_prim_func([x,w,y])})


def register_strided_dot4():
    # Descriptor describes four scalar MACs with arbitrary source strides.
    # Implementation gathers the four bytes explicitly; no alignment assumption.
    @T.prim_func
    def desc(a:T.handle,b:T.handle,c:T.handle):
        sa=T.int32(); sb=T.int32()
        A=T.match_buffer(a,(4,), 'int8',strides=[sa],offset_factor=1)
        B=T.match_buffer(b,(4,), 'int8',strides=[sb],offset_factor=1)
        C=T.match_buffer(c,(1,), 'int32',scope='local',offset_factor=1)
        with T.block('root'):
            T.reads(C[0],A[0:4],B[0:4]); T.writes(C[0])
            for k in range(4):
                with T.block('update'):
                    vk=T.axis.reduce(4,k)
                    C[0]=C[0]+T.Cast('int32',A[vk])*T.Cast('int32',B[vk])
    @T.prim_func
    def impl(a:T.handle,b:T.handle,c:T.handle):
        sa=T.int32(); sb=T.int32()
        A=T.match_buffer(a,(4,), 'int8',strides=[sa],offset_factor=1)
        B=T.match_buffer(b,(4,), 'int8',strides=[sb],offset_factor=1)
        C=T.match_buffer(c,(1,), 'int32',scope='local',offset_factor=1)
        with T.block('root'):
            T.reads(C[0],A[0:4],B[0:4]); T.writes(C[0])
            ap=T.Cast('uint32',A[0]) & T.uint32(255) | ((T.Cast('uint32',A[1]) & T.uint32(255)) << T.uint32(8)) | ((T.Cast('uint32',A[2]) & T.uint32(255)) << T.uint32(16)) | ((T.Cast('uint32',A[3]) & T.uint32(255)) << T.uint32(24))
            bp=T.Cast('uint32',B[0]) & T.uint32(255) | ((T.Cast('uint32',B[1]) & T.uint32(255)) << T.uint32(8)) | ((T.Cast('uint32',B[2]) & T.uint32(255)) << T.uint32(16)) | ((T.Cast('uint32',B[3]) & T.uint32(255)) << T.uint32(24))
            C[0]=T.call_pure_extern('__dp4a',T.Cast('int32',ap),T.Cast('int32',bp),C[0],dtype='int32')
    name='lab_dp4a_strided_s8s8s32_05d'
    tir.TensorIntrin.register(name,desc,impl,override=True)
    return name,desc,impl


def tensorize_conv(mod,spec,folder):
    name,desc,impl=register_strided_dot4()
    dump_ir(folder/'intrin_desc',tvm.IRModule({'main':desc})); dump_ir(folder/'intrin_impl',tvm.IRModule({'main':impl}))
    sch=tir.Schedule(mod,debug_mask='all'); block=sch.get_block('lab_direct_conv',func_name='main')
    wb=sch.cache_write(block,0,'local'); n,h,w,oc,kh,kw,ic=m5.axes(sch,block,spec)
    bx,tx=sch.split(m5.fuse(sch,[n,h,w,oc]),factors=[None,128])
    io,ii=sch.split(ic,factors=[None,4])
    sch.reverse_compute_at(wb,tx); sch.bind(bx,'blockIdx.x'); sch.bind(tx,'threadIdx.x')
    sch.decompose_reduction(block,next(l for l in (kh,kw,io) if l is not None))
    sch.tensorize(ii,name)
    return sch


def instruction_evidence(lib,folder):
    source=0; ptx=0; ptx_available=False
    for i,s in enumerate(lib.imported_modules):
        if s.type_key!='cuda': continue
        try:
            cu=s.get_source('cu'); source+=len(re.findall(r'\b__dp4a\s*\(',cu))
        except Exception: pass
        try:
            text=s.get_source('ptx')
            # CUDA module can return CUDA C for unsupported formats. Check PTX header.
            if re.search(r'(?m)^\s*\.version\s+\d',text) and '.target' in text:
                ptx_available=True; ptx+=len(re.findall(r'\bdp4a\.s32\.s32\b',text)); (folder/f'device_{i}.ptx').write_text(text)
        except Exception: pass
    lowered=(folder/'device_LowerIntrin.tir').read_text()
    evidence=dict(tir_dp4a_mentions=lowered.count('__dp4a'),cuda_dp4a_calls=source,ptx_available=ptx_available,ptx_signed_dp4a=ptx)
    require(evidence['tir_dp4a_mentions']>0 and (ptx>0 if ptx_available else source>0),'No matching DP4A codegen evidence')
    evidence['level']='PTX_SIGNED_DP4A' if ptx_available else 'CUDA_INTRINSIC_SOURCE_ONLY'
    e.dump(folder/'instruction_evidence.json',evidence); return evidence


def run_geometry(g,s,inv,weights,target,dev,a,out):
    gid=g['geometry']; sites=g['sites']; spec=dict(g['spec']); dst=out/f'geometry_{gid:02d}'; dst.mkdir(parents=True,exist_ok=True)
    for k in ('data_shape','weight_shape','output_shape','strides','dilation','padding'): spec[k]=tuple(spec[k])
    legacy,_=c4.compile_custom(spec,target,dst/'legacy',128)
    baseline=legacy
    if s['name']!='legacy': baseline,_,_=m5.compile_mod(tvm.ir.load_json(Path(s['scheduled_json']).read_text()),target,dst/'baseline_05c',a.max_shared_bytes)
    source_mod=tvm.ir.load_json(Path(s['unscheduled_json']).read_text())
    rng=np.random.default_rng(a.seed+sites[0]); x=rng.integers(-128,128,size=spec['data_shape'],dtype=np.int8); w=weights[sites[0]]
    xd=tvm.nd.array(x,dev); wd=tvm.nd.array(w,dev); yd=tvm.nd.empty(spec['output_shape'],'int32',dev); args=(xd,wd,yd)
    ref=b5.run(legacy,*args,dev); require(np.array_equal(ref,b5.run(baseline,*args,dev)),'05c baseline differs from legacy')
    c4.sample_oracle(x,w,spec,ref,rng,a.oracle_samples)
    rows=[]; libs={}; selections={}; ci=spec['weight_shape'][2]
    if ci%4:
        # No padding/tail rewrite in this pilot: explicit legal fallback for CI=3.
        print('INELIGIBLE',gid,'CI_NOT_DIVISIBLE_BY_4',flush=True); variants=[]
    else:
        variants=[('dp4a_flat64',dict(kind='local_flat',threads=64)),('dp4a_flat128',dict(kind='local_flat',threads=128))]
        reg=next((v for v in m5.variants(spec,256) if v['name']=='local_reg2'),None)
        if reg: variants.append(('dp4a_reg2',dict(reg,rk=max(1,reg['rk']//4))))
        variants.append(('tensorize_dot4',None))
    for idx,(name,v) in enumerate(variants):
        folder=dst/name; folder.mkdir(exist_ok=True); row=dict(name=name,variant=v,status='RUNNING')
        try:
            if v is None:
                sch=tensorize_conv(source_mod,spec,folder); unscheduled=Path(s['unscheduled_json']); rep='tensorize_original_conv'
            else:
                pm=packed_conv(spec); dump_ir(folder/'unscheduled',pm); unscheduled=folder/'unscheduled.json'
                ps=dict(spec,weight_shape=(spec['weight_shape'][0],spec['weight_shape'][1],ci//4,spec['weight_shape'][3]))
                sch=m5.memory_schedule(pm,ps,v); rep='explicit_packed_dp4a_compute'
            lib,audit,mem=m5.compile_mod(sch.mod,target,folder,a.max_shared_bytes,sch)
            evidence=instruction_evidence(lib,folder)
        except Exception as exc:
            row.update(status='REJECTED_BUILD_OR_EVIDENCE',error_summary=b5.error_summary(exc),error=traceback.format_exc()); rows.append(row); print('REJECT',gid,name,row['error_summary'],flush=True); continue
        try:
            yd.copyfrom(np.full(spec['output_shape'],0x5a5a5a5a,dtype=np.int32)); actual=b5.run(lib,*args,dev)
            require(np.array_equal(actual,ref),'DP4A output differs'); c4.sample_oracle(x,w,spec,actual,rng,a.oracle_samples)
            bench=b5.paired(baseline,lib,args,dev,a,a.repeat,reverse=bool(idx%2)); require(np.array_equal(b5.run(lib,*args,dev),ref),'Post-benchmark mismatch')
            row.update(status='PASS',exact=True,audit=audit,memory=mem,instruction=evidence,benchmark=bench,representation=rep)
            libs[name]=lib; selections[name]=dict(name=name,policy=rep,variant=v,scheduled_json=str(folder/'scheduled.json'),scheduled_sha256=e.sha_file(folder/'scheduled.json'),trace_json=str(folder/'trace.json'),trace_sha256=e.sha_file(folder/'trace.json'),unscheduled_json=str(unscheduled),unscheduled_sha256=e.sha_file(unscheduled),source_unscheduled_json=s['unscheduled_json'],source_unscheduled_sha256=s['unscheduled_sha256'],instruction=evidence)
            print('CANDIDATE',gid,name,'base_ms=',round(bench['legacy']['median_ms'],6),'candidate_ms=',round(bench['candidate']['median_ms'],6),'paired=',round(bench['paired_speedup_median'],4),evidence['level'],flush=True)
        except Exception as exc:
            row.update(status='REJECTED_RUNTIME_OR_CORRECTNESS',error_summary=b5.error_summary(exc),error=traceback.format_exc()); print('REJECT_RUNTIME',gid,name,row['error_summary'],flush=True)
        rows.append(row); e.dump(dst/'candidates.json',rows)
    good=sorted((r for r in rows if r['status']=='PASS'),key=lambda r:r['benchmark']['paired_speedup_median'],reverse=True); confirms=[]
    for r in good[:a.confirm_top_k]:
        name=r['name']; q=b5.paired(baseline,libs[name],args,dev,a,a.confirm_repeat,reverse=True); t=1+a.min_gain/100
        confirms.append(dict(name=name,benchmark=q,accepted=q['speedup']>=t and q['paired_speedup_median']>=t and q['candidate_wins']>a.confirm_repeat/2))
    best=max((z for z in confirms if z['accepted']),key=lambda z:z['benchmark']['paired_speedup_median'],default=None)
    winner=libs[best['name']] if best else baseline; selection=selections[best['name']] if best else {k:v for k,v in s.items() if k not in ('geometry','sites')}
    validations=[]
    for site in sites:
        rr=np.random.default_rng(a.seed+site+200000); wv=weights[site]; wdv=tvm.nd.array(wv,dev)
        for case,xv in [('random',rr.integers(-128,128,size=spec['data_shape'],dtype=np.int8)),('all_min',np.full(spec['data_shape'],-128,dtype=np.int8)),('all_max',np.full(spec['data_shape'],127,dtype=np.int8))]:
            xdv=tvm.nd.array(xv,dev); expected=b5.run(legacy,xdv,wdv,yd,dev); yd.copyfrom(np.full(spec['output_shape'],0x5a5a5a5a,dtype=np.int32)); actual=b5.run(winner,xdv,wdv,yd,dev)
            require(np.array_equal(expected,actual),f'Selected mismatch {site}/{case}')
            validations.append(dict(site=site,case=case,exact=True,values=int(actual.size),oracle_values=c4.sample_oracle(xv,wv,inv[site],actual,rr,a.oracle_samples)))
    q=best or (confirms[0] if confirms else None); bm=q['benchmark']['legacy']['median_ms'] if q else b5.paired(baseline,baseline,args,dev,a,a.confirm_repeat)['legacy']['median_ms']; cm=best['benchmark']['candidate']['median_ms'] if best else bm
    row=dict(geometry=gid,sites=sites,spec=spec,baseline_05c=s['name'],eligible=ci%4==0,planned_candidates=len(variants),candidates=rows,confirmation=confirms,selected=selection,accepted=best is not None,validation=validations,baseline_ms=bm,selected_ms=cm,speedup=bm/cm,weighted_saved_ms=(bm-cm)*len(sites))
    e.dump(dst/'selection.json',row); print('GEOMETRY_FINAL',gid,selection['name'],'speedup=',round(bm/cm,4),flush=True); return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','frontend-dir','step04e-dir','step05c-dir','out-dir'): p.add_argument('--'+k,required=True)
    p.add_argument('--cuda-target',default='cuda -arch=sm_86'); p.add_argument('--device-id',type=int,default=0); p.add_argument('--seed',type=int,default=42); p.add_argument('--allow-05c-review',action='store_true'); p.add_argument('--geometries',type=int,nargs='+')
    for k,v in [('warmup',3),('number',20),('repeat',5),('confirm-repeat',7),('confirm-top-k',2),('min-repeat-ms',5),('oracle-samples',32),('max-shared-bytes',49152)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--min-gain',type=float,default=3.0); a=p.parse_args(); require(min(a.number,a.repeat,a.confirm_repeat,a.confirm_top_k,a.oracle_samples)>0 and a.min_gain>=0,'Invalid benchmark settings')
    out=Path(a.out_dir)
    for src in (Path(a.step04e_dir),Path(a.step05c_dir)): require(not out.resolve().is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out.resolve()),'Use separate output directory')
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',config=vars(a)); rp=out/'05d1_report.json'; e.dump(rp,report)
    try:
        _,sha,_,_,target,dev=e.context(a)
        _,rc,root,_,inv,weights,groups,by,waiver=upstream(a,target,dev,sha)
        ids=list(dict.fromkeys(a.geometries or rc['requested_geometries'])); require(ids and set(ids)<=set(groups),'Unknown geometry')
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(Path(a.step04e_dir)/'04e_report.json'),source_05c_sha256=e.sha_file(Path(a.step05c_dir)/'05c_report.json'),source_05c_selection_sha256=rc['selection_sha256'],waived_05c_rejection=rc['candidate_coverage']['failed'] if waiver else [],requested_geometries=ids,scope='Isolated raw Conv. DP4A packing included, no full-model latency claim.',gpu_before=p5.smi())
        print('PROVENANCE_PASS',ids,'waiver=',waiver,flush=True)
        rows=[]
        for gid in ids:
            rows.append(run_geometry(groups[gid],by[gid],inv,weights,target,dev,a,out)); report['geometries']=rows; e.dump(rp,report)
            merged=dict(by)
            for z in rows: merged[z['geometry']]=dict(geometry=z['geometry'],sites=z['sites'],**z['selected'])
            e.dump(out/'selected_schedules.json',[merged[g] for g in rc['requested_geometries']])
            p5.csv_rows(out/'geometry_summary.csv',[dict(geometry=z['geometry'],sites=z['sites'],baseline=z['baseline_05c'],selected=z['selected']['name'],baseline_ms=z['baseline_ms'],selected_ms=z['selected_ms'],speedup=z['speedup'],weighted_saved_ms=z['weighted_saved_ms']) for z in rows])
            p5.csv_rows(out/'candidate_summary.csv',[dict(geometry=z['geometry'],name=c['name'],status=c['status'],speedup=c.get('benchmark',{}).get('paired_speedup_median'),evidence=c.get('instruction',{}).get('level'),error=c.get('error_summary')) for z in rows for c in z['candidates']])
        counts=Counter(c['status'] for z in rows for c in z['candidates']); tc=sum(c['name']=='tensorize_dot4' and c['status']=='PASS' for z in rows for c in z['candidates']); dc=sum(c['name'].startswith('dp4a_') and c['status']=='PASS' for z in rows for c in z['candidates']); planned=sum(z['planned_candidates'] for z in rows)
        full=all(not z['eligible'] or any(c['status']=='PASS' and c['name'].startswith('dp4a_') for c in z['candidates']) for z in rows)
        status='DP4A_PILOT_PASS' if full and counts['PASS']==planned and dc else 'DP4A_PILOT_REVIEW'
        report.update(status=status,candidate_status_counts=dict(counts),planned_candidates=planned,explicit_dp4a_pass=dc,tensorize_api_pass=tc,ineligible_geometries=[z['geometry'] for z in rows if not z['eligible']],accepted_geometries=sum(z['accepted'] for z in rows),weighted_baseline_ms=sum(z['baseline_ms']*len(z['sites']) for z in rows),weighted_selected_ms=sum(z['selected_ms']*len(z['sites']) for z in rows),validated_sites=sum(len(z['sites']) for z in rows),validated_values=sum(v['values'] for z in rows for v in z['validation']),selection_sha256=e.sha_file(out/'selected_schedules.json'),gpu_after=p5.smi())
        e.dump(rp,report); print('FINAL',status,dict(counts),'explicit=',dc,'tensorize=',tc,'weighted_ms=',report['weighted_baseline_ms'],'->',report['weighted_selected_ms'],flush=True)
        if status!='DP4A_PILOT_PASS': raise SystemExit(2)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); raise

if __name__=='__main__': main()
