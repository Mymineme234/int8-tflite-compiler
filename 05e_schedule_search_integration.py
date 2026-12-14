#!/usr/bin/env python3
"""05e: in-network geometry schedule search, TVM 0.19 / CUDA.
Reuses the exact 04e and 05d2 binaries, ports register tiling to the existing
TE strategy (not replaying isolated TensorIR traces), profiles every Conv group,
builds a mixed policy, and validates the measured winner on the 200-image set.
No external compute libraries, no model weight or Relay modification.
"""
import argparse
from collections import Counter
import gc
import importlib
import math
from pathlib import Path
import re
import traceback

import cv2
import numpy as np
import tvm
from tvm import relay, te, tir
from tvm.relay.backend import te_compiler
from tvm.relay.op import op as reg

p = importlib.import_module('05d1_tensorization')
c4,d4,e,b4,a4,p5 = p.c4,p.d4,p.e,p.c4.b4,p.c4.a4,p.p5
v4=p5.v4
read,require,verify_hashes=p.read,p.require,p.verify_hashes


def verify_d1(a, r, rc, groups, old):
    path=Path(a.step05d1_dir); q=read(path/'05d1_report.json')
    require(q['status'] in ('DP4A_PILOT_PASS','DP4A_PILOT_REVIEW'),'05d1 not complete')
    for k in ('sha256','target','gpu','tvm'): require(q[k]==r[k],f'05d1 {k} mismatch')
    require(q['source_04e_sha256']==e.sha_file(Path(a.step04e_dir)/'04e_report.json') and q['source_05c_sha256']==e.sha_file(Path(a.step05c_dir)/'05c_report.json') and q['source_05c_selection_sha256']==rc['selection_sha256'],'05d1 upstream mismatch')
    sel=read(path/'selected_schedules.json'); require(e.sha_file(path/'selected_schedules.json')==q['selection_sha256'],'05d1 selection hash mismatch')
    by={s['geometry']:s for s in sel}; rows={g['geometry']:g for g in q['geometries']}
    require(len(by)==len(sel)==len(rows)==12 and set(by)==set(rows)==set(groups),'05d1 geometry coverage mismatch')
    failures=[]; counts=Counter()
    for gid,g in rows.items():
        s=by[gid]; require(g['sites']==groups[gid]['sites'] and g['spec']==groups[gid]['spec'] and s==dict(geometry=gid,sites=g['sites'],**g['selected']),'05d1 selected spec mismatch')
        require(len(g['validation'])==3*len(g['sites']) and all(v['exact'] for v in g['validation']),'05d1 selected kernel not validated')
        require(len(g['candidates'])==g['planned_candidates'],'05d1 missing candidates')
        for c in g['candidates']:
            counts[c['status']]+=1
            if c['status']=='PASS':
                require(c['exact'] and not c['audit']['unexpected_dtypes'] and c['instruction']['tir_dp4a_mentions']>0,'Invalid successful DP4A candidate')
            else:
                require(c['name']=='tensorize_dot4' and c['status']=='REJECTED_BUILD_OR_EVIDENCE' and 'can not be blockized' in c.get('error_summary',''),'Unexpected 05d1 failure; do not waive')
                failures.append(dict(geometry=gid,name=c['name'],error=c['error_summary']))
        if g['accepted']:
            win=[c for c in g['candidates'] if c['name']==s['name']]
            require(len(win)==1 and win[0]['status']=='PASS' and win[0]['exact'],'Unvalidated 05d1 winner')
        else: require(s==old[gid],'Unaccepted 05d1 schedule changed')
        for k,h in [('scheduled_json','scheduled_sha256'),('unscheduled_json','unscheduled_sha256'),('trace_json','trace_sha256')]:
            if s[k] is not None: require(e.sha_file(Path(s[k]))==s[h],f'05d1 {k} hash mismatch')
    require(dict(counts)==q['candidate_status_counts'] and sum(counts.values())==q['planned_candidates'],'05d1 count mismatch')
    require(not failures or (a.allow_05d1_review and len(failures)==11 and counts['PASS']==28 and q['tensorize_api_pass']==0),'Use explicit waiver only for 11 documented blockize errors')
    return q,by,failures


def policy(fuse=True,threads=128,lanes=1,dp4a=False):
    return dict(fuse=fuse,threads=threads,lanes=lanes,dp4a=dp4a)


def legal_policy(spec, v):
    require(v['threads'] in (64,128,256) and v['lanes'] in (1,2,4),'Illegal thread or lane configuration')
    require(v['fuse'] or v['lanes']==1,'Only scalar split policy is implemented')
    require(spec['weight_shape'][3]%v['lanes']==0,'Output channel remainder unsupported')
    require(not v['dp4a'] or (spec['weight_shape'][2]%4==0 and not any(spec['padding'])),'DP4A contract mismatch')
    return v


def make_policies(specs, dp4a):
    base={g:policy(False) for g in specs}; fusion={g:policy() for g in specs}
    rows={'baseline':base,'fusion':fusion,'fused64':{g:policy(threads=64) for g in specs}}
    for name,t,lanes in [('fused_reg2_128',128,2),('fused_reg2_64',64,2),('fused_reg4_128',128,4)]:
        rows[name]={g:policy(threads=t,lanes=lanes) if s['weight_shape'][3]%lanes==0 else policy() for g,s in specs.items()}
    if dp4a: rows['fused_dp4a28']={g:policy(threads=64,dp4a=True) if g==28 else policy() for g in specs}
    for row in rows.values():
        for g,v in row.items(): legal_policy(specs[g],v)
    return rows


def packed_compute(x,w,s):
    kh,kw,ci,_=s['weight_shape']; sh,sw=s['strides']; dh,dw=s['dilation']
    ry=te.reduce_axis((0,kh),'ry'); rx=te.reduce_axis((0,kw),'rx'); k=te.reduce_axis((0,ci//4),'rc4')
    def term(n,h,j,o):
        aa=p.pack4([x[n,h*sh+ry*dh,j*sw+rx*dw,k*4+i] for i in range(4)])
        bb=p.pack4([w[ry,rx,k*4+i,o] for i in range(4)])
        return te.sum(tir.call_pure_extern('int32','__dp4a',aa,bb,tir.const(0,'int32')),axis=[ry,rx,k])
    return te.compute(s['output_shape'],term,name='lab_direct_conv_dp4a',tag='conv2d_nhwc')


def install_strategy(specs):
    # One registration for all builds. The policy and records change only between
    # builds, and the TE compiler cache is cleared before every new build.
    by_key={c4.key(s):g for g,s in specs.items()}; by_shape={d4.shape_key(s):g for g,s in specs.items()}
    require(len(by_key)==len(by_shape)==44,'Geometry keys not unique')
    state={}; original=tvm.ir.Op.get('nn.conv2d').get_attr('FTVMStrategy')
    def compute(attrs,inputs,out_type):
        s=c4.spec_from(attrs,inputs,out_type); gid=by_key[c4.key(s)]; v=state['policies'][gid]
        state['records']['compute'].append(dict(s,geometry=gid,policy=v))
        if v['dp4a']: return [packed_compute(inputs[0],inputs[1],s)]
        return c4.conv_compute(attrs,inputs,out_type)
    def schedule(attrs,outs,target):
        with target:
            outputs=list(outs); sch=te.create_schedule([x.op for x in outputs]); out_ops={x.op for x in outputs}
            stages=[st.op for st in sch.stages if isinstance(st.op,te.ComputeOp)]
            convs=[op for op in stages if op.name.startswith('lab_direct_conv')]
            require(len(convs)==1,'Expected one custom Conv per scheduled primitive')
            conv=convs[0]; require(len(conv.input_tensors)==2,'Unexpected Conv inputs')
            cs=dict(name=conv.name,data_shape=c4.shape(conv.input_tensors[0]),weight_shape=c4.shape(conv.input_tensors[1]),output_shape=c4.shape(conv.output(0)),reduction_extents=[int(ax.dom.extent) for ax in conv.reduce_axis])
            gid=by_shape[d4.shape_key(cs)]; v=state['policies'][gid]; s=specs[gid]
            require(conv.name.startswith('lab_direct_conv_dp4a')==v['dp4a'],'Wrong compute for selected geometry')
            record=dict(geometry=gid,requested_policy=v,conv=[cs],inline=[],root=[],output_shapes=[c4.shape(t) for t in outputs])
            state['records']['schedule'].append(record)
            can=(len(outputs)==1 and conv not in out_ops and not outputs[0].op.reduce_axis and c4.shape(conv.output(0))==c4.shape(outputs[0]) and all(not op.reduce_axis or op.same_as(conv) for op in stages) and all(int(op.num_outputs)==1 for op in stages))
            if can:
                dep={conv}
                for op in stages:
                    if op not in dep and any(t.op in dep for t in op.input_tensors): dep.add(op)
                downstream=[op for op in dep if not op.same_as(conv)]
                can=outputs[0].op in dep and all(c4.shape(op.output(0))==c4.shape(outputs[0]) and (str(op.tag).startswith(('elemwise','broadcast')) or str(op.tag)=='injective') for op in downstream)
            # In this exact model 05d2 verified all scheduled groups can fuse.
            # Reject an unexpected incompatibility, rather than pretend to apply policy.
            require(not v['fuse'] or can,f'Fusion contract failed for geometry {gid}')
            inline=set()
            for op in stages:
                if op not in out_ops and not op.reduce_axis and int(op.num_outputs)==1:
                    sch[op].compute_inline(); inline.add(op); record['inline'].append(op.name)
            def bind_root(op,threads,lanes=1):
                axes=list(op.axis); require(bool(axes),'Scalar root stage')
                lane=None
                if lanes>1:
                    require(len(axes)==4 and int(op.output(0).shape[-1])%lanes==0,'Cannot split output channels')
                    outer,lane=sch[op].split(axes[-1],factor=lanes); axes=axes[:-1]+[outer]
                flat=sch[op].fuse(*axes) if len(axes)>1 else axes[0]
                bx,tx=sch[op].split(flat,factor=threads)
                sch[op].bind(bx,te.thread_axis('blockIdx.x')); sch[op].bind(tx,te.thread_axis('threadIdx.x'))
                if lane is not None: sch[op].unroll(lane)
                record['root'].append(dict(name=op.name,threads=threads,lanes=lanes,shape=c4.shape(op.output(0))))
                return tx
            if v['fuse']:
                output=outputs[0].op; tx=bind_root(output,v['threads'],v['lanes'])
                for op in stages:
                    if op not in inline and not op.same_as(conv) and not op.same_as(output): bind_root(op,v['threads'])
                sch[conv].set_scope('local'); sch[conv].compute_at(sch[output],tx)
                if v['lanes']>1:
                    # The consumer thread owns adjacent output channels. Keep
                    # reductions outside the local output-channel loop, as in reg2.
                    spatial=list(conv.axis); reduction=list(conv.reduce_axis)
                    require(len(spatial)==4 and reduction,'Unexpected Conv axes')
                    sch[conv].reorder(*(spatial[:-1]+reduction+[spatial[-1]]))
                    sch[conv].unroll(spatial[-1])
                record['applied_policy']=v; record['fusion']='LOCAL_CONV_EPILOGUE'
            else:
                for op in stages:
                    if op not in inline: bind_root(op,v['threads'])
                record['applied_policy']=v; record['fusion']='SPLIT_ROOT'
            return sch
    def dispatch(attrs,inputs,out_type,target):
        require(target.kind.name=='cuda','Unexpected non-CUDA target')
        s=c4.spec_from(attrs,inputs,out_type); gid=by_key[c4.key(s)]; v=legal_policy(s,state['policies'][gid])
        state['records']['dispatch'].append(dict(s,geometry=gid,policy=v))
        strategy=reg.OpStrategy(); strategy.add_implementation(compute,schedule,name='lab.direct_conv2d.int8.cuda.05e',plevel=20); return strategy
    generic=tvm.target.get_native_generic_func('lab_integer_conv2d_strategy_05e'); generic.set_default(dispatch,allow_override=True); reg.register_strategy('nn.conv2d',generic,level=100)
    return state,(original,generic,dispatch,compute,schedule)


def build_variant(name,policies,state,resize,intrinsics,mod,inv,target,dev,out):
    dest=out/'builds'/name; dest.mkdir(parents=True,exist_ok=True)
    records=dict(dispatch=[],compute=[],schedule=[],fallback=[])
    state.update(policies=policies,records=records); resize.clear(); intrinsics.clear(); te_compiler.get().clear()
    try:
        build=e.build(mod,dest,target,dev)
        cov=d4.coverage(records,inv); require(cov['complete'],'Incomplete Conv coverage')
        require(all(z.get('applied_policy')==policies[z['geometry']] for z in records['schedule']),'Policy not applied')
        require(len(set(resize))==2 and intrinsics and all(z['status']=='REPLACED' for z in intrinsics),'Resize/Requant override missing')
        require(build['relay_calls']==676 and build['groups']==153 and not build['relay_fp32_ops'] and build['conv_dtype_layout_counts']=={'nn.conv2d NHWC / HWIO : int8 x int8 -> int32':63},'Unexpected Relay graph')
        require(tvm.ir.structural_equal(mod,relay.transform.InferType()(tvm.ir.load_json((dest/'input_relay.json').read_text()))),'Relay IR changed')
        audit=d4.audit_all_device(dest,build); q=build['device_audit']
        require(q['status']=='INTEGER_DEVICE_TIR' and q['strict_width_status']=='NO_INT16_INT64_NODES_DETECTED' and q['graph_interface_status']=='INT8_INT32_GRAPH' and not audit['unexpected_dtypes'],'Device dtype audit failed')
        if any(v['dp4a'] for v in policies.values()):
            lower=read(dest/'lowered/lowering_report.json'); cu='\n'.join((dest/'lowered'/r['cu']).read_text() for r in lower['cuda_sources'] if 'cu' in r)
            require(re.search(r'\b__dp4a\s*\(',cu),'DP4A requested but missing in CUDA source')
        info=dict(status='BUILT',folder=str(dest),build=build,coverage=cov,all_device_audit=audit,extra_artifact_hashes={'all_device_dtype_audit.json':e.sha_file(dest/'all_device_dtype_audit.json')},policy_counts=dict(Counter(str(v) for v in policies.values())))
        return info
    finally:
        e.dump(dest/'conv_strategy_records.json',records); e.dump(dest/'intrinsic_lowering_records.json',intrinsics)


def open_model(info,dev):
    return e.load_artifact(Path(info['folder']),dev,info['build']['artifact_hashes'])


def smoke(info,base,tests,dev,meta):
    rt=open_model(info,dev)
    try: return v4.compare({'baseline':base,'candidate':rt},tests,dev,meta)
    finally: del rt; gc.collect()


def profile_one(name,info,x,dev,meta,a,inv,site_gid,out,round_id):
    folder=Path(info['folder']); audit=p5.schedule_inventory(folder); graph,rows=p5.graph_inventory(folder,audit['kernels'],inv,site_gid)
    mapped=[z for z in rows if z['category']=='conv_group']; require(len(mapped)==63 and all(z['site'] is not None for z in mapped) and sorted(z['site'] for z in mapped)==list(range(63)),'Incomplete graph/weight mapping')
    rt=open_model(info,dev); dest=out/'profiles'/f'round_{round_id}'/name
    try: prof=p5.profile_graph(folder,graph,rows,rt,x,dev,meta,a,dest)
    finally: del rt; gc.collect()
    require(prof['status']=='PASS' and prof['mapped_conv_nodes']==63,'Graph profiler unavailable/incomplete')
    sums={g:sum(z['median_ms'] for z in mapped if z['geometry']==g) for g in set(site_gid.values())}
    require(len(sums)==44 and all(math.isfinite(t) and t>0 for t in sums.values()),'Missing geometry timing')
    e.dump(dest/'geometry_times.json',sums); return sums


def mixed_plan(policies,profiles,reference,min_gain):
    # Both profiling sweeps must show a gain. Compare full Conv group (including
    # epilogue), summed over all sites of the same geometry. Never add isolated gains.
    result={}; rows=[]; threshold=1+min_gain/100
    for gid,bv in policies[reference].items():
        candidates=[]
        for name,rounds in profiles.items():
            if name==reference or len(rounds)!=2 or policies[name][gid]==bv: continue
            # Avoid selecting a duplicate policy merely because of clock drift.
            if name=='fused_dp4a28' and gid!=28: continue
            ratios=[profiles[reference][i][gid]/rounds[i][gid] for i in range(2)]
            candidates.append(dict(name=name,ratios=ratios,score=min(ratios),policy=policies[name][gid]))
        good=[z for z in candidates if z['score']>=threshold]
        winner=max(good,key=lambda z:z['score'],default=None)
        result[gid]=winner['policy'] if winner else bv
        rows.append(dict(geometry=gid,reference=reference,selected=winner['name'] if winner else reference,policy=result[gid],candidates=candidates))
    return result,rows


def compare_speed(anchor,other,x,dev,a,repeat):
    am=open_model(anchor,dev); bm=open_model(other,dev)
    try: bench=v4.benchmark_sync({'baseline':am,'candidate':bm},x,dev,a.warmup,a.benchmark_number,repeat)
    finally: del am,bm; gc.collect()
    b,c=bench['baseline'],bench['candidate']; ratios=[u/v for u,v in zip(b['repeat_median_ms'],c['repeat_median_ms'])]
    speed=b['median_ms']/c['median_ms']; paired=float(np.median(ratios)); wins=sum(z>1 for z in ratios); t=1+a.min_gain/100
    return dict(benchmark=bench,speedup=speed,paired_speedup_median=paired,wins=wins,accepted=speed>=t and paired>=t and wins>repeat/2)


def main():
    ap=argparse.ArgumentParser(description=__doc__); e.common_args(ap)
    for key in ('step04e-dir','step05c-dir','step05d1-dir','step05d2-dir'): ap.add_argument('--'+key,required=True)
    ap.add_argument('--allow-05c-review',action='store_true'); ap.add_argument('--allow-05d1-review',action='store_true'); ap.add_argument('--try-dp4a28',action='store_true')
    ap.add_argument('--node-number',type=int,default=10); ap.add_argument('--node-repeat',type=int,default=5); ap.add_argument('--min-repeat-ms',type=int,default=5)
    ap.add_argument('--min-gain',type=float,default=3.0); ap.add_argument('--confirm-repeat',type=int,default=7); ap.add_argument('--confirm-top-k',type=int,default=2); ap.add_argument('--threads',type=int,default=4)
    ap.set_defaults(warmup=10,benchmark_number=10,benchmark_repeat=5)
    a=ap.parse_args(); a.expected_images=200
    require(a.limit==200 and a.manifest and min(a.node_number,a.node_repeat,a.benchmark_number,a.benchmark_repeat,a.confirm_repeat,a.confirm_top_k)>0 and a.min_gain>=0,'Invalid protocol')
    out=Path(a.out_dir)
    for d in (a.step04e_dir,a.step05c_dir,a.step05d1_dir,a.step05d2_dir):
        src=Path(d).resolve(); require(not out.resolve().is_relative_to(src) and not src.is_relative_to(out.resolve()),'Separate output directory required')
    out.mkdir(parents=True,exist_ok=True); (out/'selection.json').unlink(missing_ok=True)
    rp=out/'05e_report.json'; report=dict(status='RUNNING',revision='05e_in_network_search_v1',config=vars(a)); e.dump(rp,report)
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r,rc,root,mod,inv,weights,groups,old,waiver=p.upstream(a,target,dev,sha)
        del weights
        q,selected,failures=verify_d1(a,r,rc,groups,old)
        path=Path(a.step05d2_dir); f=read(path/'05d2_report.json'); fused=path/'fused'
        require(f['status']=='FUSION_PILOT_PASS' and f['exact'] and f['strict_device_tir'] and f['images']==200 and f['coverage']['complete'],'05d2 not accepted')
        for k in ('sha256','target','gpu','tvm'): require(f[k]==r[k],f'05d2 {k} mismatch')
        require(f['source_04e_sha256']==e.sha_file(Path(a.step04e_dir)/'04e_report.json') and f['source_05c_sha256']==e.sha_file(Path(a.step05c_dir)/'05c_report.json'),'05d2 provenance mismatch')
        verify_hashes(fused,f['build']['artifact_hashes']); verify_hashes(fused,f['extra_artifact_hashes'])
        require(f['evaluation_hashes']['ground_truth.json']==r['evaluation_hashes']['ground_truth.json'] and f['evaluation_hashes']['fused_detections.json']==f['evaluation_hashes']['baseline_detections.json'],'05d2 evaluation mismatch')
        require(f['device_functions']==120 and f['schedule_policies']=={'LOCAL_CONV_EPILOGUE':57},'Unexpected 05d2 fusion coverage')
        for k in ('seed','limit','names','conf','nms_iou','max_det','max_map_drop'): require(vars(a)[k]==r['config'][k]==f['config'][k],f'Protocol changed: {k}')
        require(e.sha_file(Path(a.manifest))==r['evaluation_hashes']['image_manifest.txt']==f['evaluation_hashes']['image_manifest.txt'],'Manifest mismatch')
        manifest=Path(a.manifest).read_text().splitlines(); require(len(manifest)==len(set(manifest))==200,'Invalid manifest')
        c=read(root/'evidence/04c_report.json'); site_gid={i:k['geometry'] for k in c['kernels'] for i in k['sites']}; specs={k['geometry']:inv[k['sites'][0]] for k in c['kernels']}
        require(len(specs)==44 and set(site_gid)==set(range(63)) and all(c4.key(specs[site_gid[i]])==c4.key(s) for i,s in enumerate(inv)),'Inventory mismatch')
        if a.try_dp4a28: require(selected[28]['name']=='dp4a_flat64' and q['geometries'][-1]['geometry']==28,'DP4A28 not verified upstream')
        policies=make_policies(specs,a.try_dp4a28)
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(Path(a.step04e_dir)/'04e_report.json'),source_05c_sha256=e.sha_file(Path(a.step05c_dir)/'05c_report.json'),source_05d1_sha256=e.sha_file(Path(a.step05d1_dir)/'05d1_report.json'),source_05d2_sha256=e.sha_file(path/'05d2_report.json'),waived_05c_rejection=rc['candidate_coverage']['failed'] if waiver else [],waived_05d1_rejections=failures,scope='Search actual Relay Conv groups; TE port of register tiling, not replay of 05c TensorIR traces; no MMA or successful tensorize claim',gpu_before=p5.smi(),geometries=44,sites=63,policies=policies)
        infos={'baseline':dict(status='VERIFIED_REFERENCE',folder=str(root/'integrated'),build=r['build']), 'fusion':dict(status='VERIFIED_REFERENCE',folder=str(fused),build=f['build'],extra_artifact_hashes=f['extra_artifact_hashes'])}
        report['variants']=infos; e.dump(rp,report)
        cv2.setNumThreads(1); image=r['benchmark']['image']; require(image in manifest,'Benchmark image missing'); im=cv2.imread(str(Path(a.images)/image)); require(im is not None,'Cannot read benchmark image'); x,_=e.prepare_x(im,inp)
        z=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8); tests=[('real_zero',z),('integer_zero',np.zeros_like(z)),('random_int8',np.random.default_rng(a.seed).integers(-128,128,size=z.shape,dtype=np.int8)),('fixed_real',x)]
        base=open_model(infos['baseline'],dev); report['fusion_smoke']=smoke(infos['fusion'],base,tests,dev,meta)
        resize,keep_resize=a4.install_strategy(); intrinsics,keep_intrin=b4.install_intrinsics(); state,keep_conv=install_strategy(specs)
        print('PROVENANCE_PASS sites=63 geometries=44',flush=True)
        def attempt(name):
            try:
                info=build_variant(name,policies[name],state,resize,intrinsics,mod,inv,target,dev,out)
                info['smoke']=smoke(info,base,tests,dev,meta); info['status']='SMOKE_PASS'; infos[name]=info
                print('BUILD_PASS',name,'device_functions=',info['all_device_audit']['primfuncs'],flush=True)
            except Exception as exc:
                infos[name]=dict(status='REJECTED',error=str(exc),traceback=traceback.format_exc()); print('BUILD_REJECT',name,str(exc),flush=True)
            e.dump(rp,report)
        for name in list(policies)[2:]: attempt(name)
        del base; gc.collect()
        # Choose a proven reference using a fresh paired benchmark. Do not pick
        # a new policy solely because an earlier session ran it at a higher clock.
        ref_test=compare_speed(infos['baseline'],infos['fusion'],x,dev,a,a.confirm_repeat)
        reference='fusion' if ref_test['accepted'] else 'baseline'; report.update(reference=reference,reference_comparison=ref_test)
        good=[n for n,v in infos.items() if v['status'] in ('VERIFIED_REFERENCE','SMOKE_PASS')]
        profiles={n:[] for n in good}; profile_errors={}
        for i in range(2):
            for name in good if i==0 else good[::-1]:
                if name in profile_errors: continue
                try: profiles[name].append(profile_one(name,infos[name],x,dev,meta,a,inv,site_gid,out,i+1))
                except Exception as exc: profile_errors[name]=dict(error=str(exc),traceback=traceback.format_exc()); print('PROFILE_REJECT',name,str(exc),flush=True)
        report.update(profile_rounds=profiles,profile_errors=profile_errors)
        if len(profiles[reference])==2 and any(len(v)==2 for n,v in profiles.items() if n!=reference):
            mixed,rows=mixed_plan(policies,profiles,reference,a.min_gain); e.dump(out/'geometry_policy_search.json',rows)
            p5.csv_rows(out/'geometry_policy_search.csv',[dict(geometry=z['geometry'],sites=[i for i,g in site_gid.items() if g==z['geometry']],selected=z['selected'],policy=z['policy']) for z in rows])
            report['mixed_policy']=mixed; report['mixed_changed_geometries']=sum(mixed[g]!=policies[reference][g] for g in specs)
            duplicate=next((n for n in good if policies[n]==mixed),None)
            if duplicate is None:
                policies['mixed']=mixed; base=open_model(infos['baseline'],dev); attempt('mixed'); del base; gc.collect()
            else: report['mixed_reuses']=duplicate
        else: report['mixed_skipped']='Reference or candidate graph profiles incomplete'
        # Compare all valid newly built models against the SAME proven reference.
        screen={}
        for name,info in infos.items():
            if name in ('baseline','fusion') or info['status']!='SMOKE_PASS': continue
            screen[name]=compare_speed(infos[reference],info,x,dev,a,a.benchmark_repeat)
            print('SCREEN',name,'speedup=',round(screen[name]['speedup'],4),'paired=',round(screen[name]['paired_speedup_median'],4),flush=True)
        report['screen']=screen
        ranked=sorted(screen,key=lambda n:screen[n]['paired_speedup_median'],reverse=True)[:a.confirm_top_k]
        confirms={n:compare_speed(infos[reference],infos[n],x,dev,a,a.confirm_repeat) for n in ranked}; report['confirmation']=confirms
        accepted=sorted((n for n in confirms if confirms[n]['accepted']),key=lambda n:confirms[n]['paired_speedup_median'],reverse=True)
        # Validate each accepted finalist on the actual dataset before selecting.
        # Keep the old proven reference when no finalist passes performance + parity.
        models={'baseline':open_model(infos['baseline'],dev),'fusion':open_model(infos['fusion'],dev)}
        for n in accepted: models[n]=open_model(infos[n],dev)
        results,count=e.evaluate(models,inp,meta,dev,a,out,tflite=False); del models; gc.collect()
        require(count==200 and e.sha_file(out/'ground_truth.json')==r['evaluation_hashes']['ground_truth.json'],'Dataset mismatch')
        def exact(n):
            return all(z['exact_pct']==100 and z['max_lsb']==0 for z in results[n]['tensor_vs_baseline']) and (n=='baseline' or results[n]['task_status']=='WITHIN_TOLERANCE') and e.sha_file(out/f'{n}_detections.json')==e.sha_file(out/'baseline_detections.json')
        require(exact('fusion') and results['baseline']['accuracy']==r['results']['integrated']['accuracy'],'Previously accepted model no longer agrees')
        rejected_final=[n for n in accepted if not exact(n)]; winner=next((n for n in accepted if exact(n)),reference)
        # Retain all errors in the report. A validated winner can be used even if
        # another experimental schedule failed; do not label the search complete.
        selection=dict(name=winner,folder=infos[winner]['folder'],build=infos[winner]['build'],policy=policies[winner],extra_artifact_hashes=infos[winner].get('extra_artifact_hashes',{}),exact=True,images=count,accuracy=results[winner]['accuracy'],reference=reference,evaluation_hashes={n:e.sha_file(out/n) for n in ('image_manifest.txt','ground_truth.json','baseline_detections.json',f'{winner}_detections.json')},scope='Selected saved full-network binary; 05f must independently verify hashes, dtype audit and task parity')
        e.dump(out/'selection.json',selection)
        errors=[n for n,v in infos.items() if v['status']=='REJECTED']
        status='SCHEDULE_SEARCH_PASS' if not (errors or profile_errors or rejected_final) and 'mixed_policy' in report else 'SCHEDULE_SEARCH_REVIEW'
        report.update(status=status,selection=selection,selection_sha256=e.sha_file(out/'selection.json'),results=results,images=count,exact=True,strict_device_tir=True,build_rejections=errors,final_parity_rejections=rejected_final,gpu_after=p5.smi(),note='No arithmetic or weights changed. Successful full-network selection is separate from search completeness. No machine-code tensorize/MMA claim.')
        e.dump(rp,report); print('FINAL',status,'selected=',winner,'reference=',reference,'exact=',True,'build_rejections=',errors,'profile_rejections=',list(profile_errors),'parity_rejections=',rejected_final,flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); raise


if __name__=='__main__': main()
