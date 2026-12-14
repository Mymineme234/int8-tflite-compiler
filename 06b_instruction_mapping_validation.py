#!/usr/bin/env python3
"""06b: bounded instruction-mapping experiment, TVM 0.19 / CUDA.
True TensorIR tensorize on a contiguous dot4 micro-test; separate full-model
DP4A operand-packing experiments with all runtime packing costs included.
No MMA claim, no weight permutation outside the graph, no external libraries.
The proven 05f binary is retained unless a new binary wins and passes 200 images.
"""
import argparse
from collections import Counter
import gc
import importlib
import json
from pathlib import Path
import re
import shutil
import traceback
import cv2
import numpy as np
import tvm
from tvm import relay, te, tir
from tvm.script import tir as T
from tvm.relay.op import op as reg

s5=importlib.import_module('05e_schedule_search_integration')
v5=importlib.import_module('05f_schedule_validation')
a6=importlib.import_module('06a_codegen_audit')
p,c4,d4,e,b4,a4,p5,v4=s5.p,s5.c4,s5.d4,s5.e,s5.b4,s5.a4,s5.p5,s5.v4
read,require,verify_hashes=s5.read,s5.require,s5.verify_hashes
PACK_NAMES={'lab_pack_x','lab_pack_w'}


def packed_compute(x,w,s,mode):
    kh,kw,ci,co=s['weight_shape']; sh,sw=s['strides']; dh,dw=s['dilation']
    require(ci%4==0 and not any(s['padding']) and s['groups']==1,'Packed Conv contract')
    # INT32 bit containers, not four-channel numeric accumulation.
    # Explicit root packing stages: W packing is paid every invocation.
    wp=te.compute((kh,kw,ci//4,co),lambda r,t,k,o:p.pack4([w[r,t,k*4+i,o] for i in range(4)]),name='lab_pack_w',tag='injective')
    xp=None
    if mode=='pack_xw':
        n,h,j,_=s['data_shape']
        xp=te.compute((n,h,j,ci//4),lambda b,y,z,k:p.pack4([x[b,y,z,k*4+i] for i in range(4)]),name='lab_pack_x',tag='injective')
    ry=te.reduce_axis((0,kh),'ry'); rx=te.reduce_axis((0,kw),'rx'); k=te.reduce_axis((0,ci//4),'rc4')
    def term(n,h,j,o):
        y=h*sh+ry*dh; z=j*sw+rx*dw
        aa=xp[n,y,z,k] if xp is not None else p.pack4([x[n,y,z,k*4+i] for i in range(4)])
        return te.sum(tir.call_pure_extern('int32','__dp4a',aa,wp[ry,rx,k,o],tir.const(0,'int32')),axis=[ry,rx,k])
    return te.compute(s['output_shape'],term,name='lab_direct_conv_dp4a',tag='conv2d_nhwc')


def make_dot_functions():
    @T.prim_func
    def dot_desc(a:T.handle,b:T.handle,c:T.handle):
        A=T.match_buffer(a,(4,),dtype='int8',offset_factor=1)
        B=T.match_buffer(b,(4,),dtype='int8',offset_factor=1)
        C=T.match_buffer(c,(),dtype='int32',offset_factor=1)
        with T.block('root'):
            T.reads(C[()],A[0:4],B[0:4]); T.writes(C[()])
            for k in range(4):
                with T.block('update'):
                    vk=T.axis.reduce(4,k)
                    C[()]=C[()]+T.Cast('int32',A[vk])*T.Cast('int32',B[vk])


    @T.prim_func
    def dot_impl(a:T.handle,b:T.handle,c:T.handle):
        A=T.match_buffer(a,(4,),dtype='int8',offset_factor=1)
        B=T.match_buffer(b,(4,),dtype='int8',offset_factor=1)
        C=T.match_buffer(c,(),dtype='int32',offset_factor=1)
        with T.block('root'):
            T.reads(C[()],A[0:4],B[0:4]); T.writes(C[()])
            aa=(T.Cast('uint32',A[0]) & T.uint32(255)) | ((T.Cast('uint32',A[1]) & T.uint32(255)) << T.uint32(8)) | ((T.Cast('uint32',A[2]) & T.uint32(255)) << T.uint32(16)) | ((T.Cast('uint32',A[3]) & T.uint32(255)) << T.uint32(24))
            bb=(T.Cast('uint32',B[0]) & T.uint32(255)) | ((T.Cast('uint32',B[1]) & T.uint32(255)) << T.uint32(8)) | ((T.Cast('uint32',B[2]) & T.uint32(255)) << T.uint32(16)) | ((T.Cast('uint32',B[3]) & T.uint32(255)) << T.uint32(24))
            C[()]=T.call_pure_extern('__dp4a',T.Cast('int32',aa),T.Cast('int32',bb),C[()],dtype='int32')


    @T.prim_func
    def dot_batch(A:T.Buffer((4096,4),'int8'), B:T.Buffer((4096,4),'int8'), C:T.Buffer((4096,),'int32')):
        T.func_attr({'global_symbol':'main','tir.noalias':True})
        for bx in T.thread_binding(32,thread='blockIdx.x'):
            for tx in T.thread_binding(128,thread='threadIdx.x'):
                for k in range(4):
                    with T.block('dot'):
                        vi=T.axis.spatial(4096,bx*128+tx)
                        vk=T.axis.reduce(4,k)
                        with T.init(): C[vi]=0
                        C[vi]=C[vi]+T.Cast('int32',A[vi,vk])*T.Cast('int32',B[vi,vk])

    return dot_desc,dot_impl,dot_batch


def micro_test(folder,target,dev,tools,arch,seed):
    folder.mkdir(parents=True,exist_ok=True)
    name='lab_contiguous_dot4_06b'
    dot_desc,dot_impl,dot_batch=make_dot_functions()
    tir.TensorIntrin.register(name,dot_desc,dot_impl,override=True)
    for key,f in [('desc',dot_desc),('impl',dot_impl),('before',dot_batch)]:
        a4.dump_ir(folder/key,tvm.IRModule({'main':f}))
    sch=tir.Schedule(tvm.IRModule({'main':dot_batch}),debug_mask='all')
    block=sch.get_block('dot',func_name='main'); k=sch.get_loops(block)[-1]
    sch.decompose_reduction(block,k)
    sch.tensorize(k,name)
    a4.dump_ir(folder/'after',sch.mod); e.dump(folder/'trace.json',sch.trace.as_json())
    require('__dp4a' in sch.mod.script(),'Tensorize did not substitute the intrinsic')
    trace=c4.DeviceTrace()
    with tvm.transform.PassContext(opt_level=3,instruments=[trace]):
        lib=tvm.build(sch.mod,target=target)
    audit=c4.inspect_device(trace.device); a4.dump_ir(folder/'device_LowerIntrin',trace.device)
    require(audit['primfuncs']==1,'Expected single micro kernel')
    rng=np.random.default_rng(seed); cases=[]
    for case,x,w in [('random',rng.integers(-128,128,(4096,4),dtype=np.int8),rng.integers(-128,128,(4096,4),dtype=np.int8)),('min_min',np.full((4096,4),-128,np.int8),np.full((4096,4),-128,np.int8)),('min_max',np.full((4096,4),-128,np.int8),np.full((4096,4),127,np.int8)),('max_max',np.full((4096,4),127,np.int8),np.full((4096,4),127,np.int8))]:
        y=tvm.nd.empty((4096,),dtype='int32',device=dev)
        lib(tvm.nd.array(x,dev),tvm.nd.array(w,dev),y); dev.sync()
        ref=np.sum(x.astype(np.int32)*w.astype(np.int32),axis=1,dtype=np.int32)
        actual=y.numpy(); require(np.array_equal(actual,ref),f'Tensorize mismatch {case}')
        cases.append(dict(case=case,values=int(ref.size),exact=True))
    lib.export_library(str(folder/'dot.so')); saved=tvm.runtime.load_module(str(folder/'dot.so'))
    mods=[m for m in saved.imported_modules if m.type_key=='cuda']; require(len(mods)==1,'Missing micro CUDA module')
    dest=folder/'payload'; dest.mkdir(exist_ok=True)
    payload,fmt,errs=a6.extract(mods[0],dest); require(payload is not None and fmt in ('cubin','fatbin'),'Micro binary not extracted')
    binary=a6.inspect_binary(payload,dest/'exact_binary',tools,arch,'EXACT_SAVED_CUDA_PAYLOAD')
    expected={str(f.attrs['global_symbol']) if f.attrs is not None and 'global_symbol' in f.attrs.keys() else g.name_hint for g,f in trace.device.functions.items()}
    require(binary['architecture_match'] and set(binary['sass'])==expected and set(binary['resources'])==expected and not binary['parse_errors'],'Micro SASS coverage mismatch')
    dot=sum(n for ops in binary['sass'].values() for op,n in ops.items() if op.startswith('IDP.4A.S8.S8'))
    require(dot>0 and not any(a6.sass_flags(ops).get('float_opcode_candidate') for ops in binary['sass'].values()),'Micro instruction audit failed')
    e.dump(folder/'binary_audit.json',binary)
    return dict(status='PASS',tensorize_api=True,exact=True,values=sum(z['values'] for z in cases),cases=cases,device_audit=audit,idp_signed_static=dot,payload_sha256=e.sha_file(payload),model_so_sha256=e.sha_file(folder/'dot.so'))


def install_strategy(specs):
    # One registration for all builds. The policy and records change only between
    # builds, and the TE compiler cache is cleared before every new build.
    by_key={c4.key(s):g for g,s in specs.items()}; by_shape={d4.shape_key(s):g for g,s in specs.items()}
    require(len(by_key)==len(by_shape)==44,'Geometry keys not unique')
    state={}; original=tvm.ir.Op.get('nn.conv2d').get_attr('FTVMStrategy')
    def compute(attrs,inputs,out_type):
        s=c4.spec_from(attrs,inputs,out_type); gid=by_key[c4.key(s)]; v=state['policies'][gid]
        state['records']['compute'].append(dict(s,geometry=gid,policy=v))
        if v['dp4a']: return [packed_compute(inputs[0],inputs[1],s,state['mode'])]
        return c4.conv_compute(attrs,inputs,out_type)
    def schedule(attrs,outs,target):
        with target:
            outputs=list(outs); sch=te.create_schedule([x.op for x in outputs]); out_ops={x.op for x in outputs}
            stages=[st.op for st in sch.stages if isinstance(st.op,te.ComputeOp)]
            convs=[op for op in stages if op.name.startswith('lab_direct_conv')]
            require(len(convs)==1,'Expected one custom Conv per scheduled primitive')
            conv=convs[0]; require(len(conv.input_tensors)==2,'Unexpected Conv inputs')
            def raw_tensor(t):
                return t.op.input_tensors[0] if t.op.name in PACK_NAMES else t
            raw_x,raw_w=map(raw_tensor,conv.input_tensors)
            cs=dict(name=conv.name,data_shape=c4.shape(raw_x),weight_shape=c4.shape(raw_w),output_shape=c4.shape(conv.output(0)),reduction_extents=[int(ax.dom.extent) for ax in conv.reduce_axis])
            gid=by_shape[d4.shape_key(cs)]; v=state['policies'][gid]; s=specs[gid]
            require(conv.name.startswith('lab_direct_conv_dp4a')==v['dp4a'],'Wrong compute for selected geometry')
            pack_ops=[op for op in stages if op.name in PACK_NAMES]
            require({op.name for op in pack_ops}==({'lab_pack_w','lab_pack_x'} if v['dp4a'] and state['mode']=='pack_xw' else {'lab_pack_w'} if v['dp4a'] else set()),'Packing stage mismatch')
            record=dict(geometry=gid,requested_policy=v,conv=[cs],inline=[],root=[],packing_stages=[op.name for op in pack_ops],output_shapes=[c4.shape(t) for t in outputs])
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
                if op not in out_ops and op not in pack_ops and not op.reduce_axis and int(op.num_outputs)==1:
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
        strategy=reg.OpStrategy(); strategy.add_implementation(compute,schedule,name='lab.direct_conv2d.int8.cuda.06b',plevel=20); return strategy
    generic=tvm.target.get_native_generic_func('lab_integer_conv2d_strategy_06b'); generic.set_default(dispatch,allow_override=True); reg.register_strategy('nn.conv2d',generic,level=100)
    return state,(original,generic,dispatch,compute,schedule)



legal_policy=s5.legal_policy


def audit_candidate(name,info,tools,arch,out,inventory,site_gid,targets,a):
    folder=Path(info['folder']); dest=out/'codegen'/name
    symbols=set(info['all_device_audit']['symbols'])
    result,rows=a6.audit_variant(name,folder,info['build'],symbols,dest,tools,arch,a,tvm)
    require(result['exact_cubin_audit_complete'] and result['float_opcode_status']=='NO_CANDIDATES_DETECTED','Candidate machine-code audit incomplete or float candidates found')
    hist=read(dest/'instruction_histograms.json')['exact_sass']
    _,nodes=p5.graph_inventory(folder,[{'symbol':sym} for sym in symbols],inventory,site_gid)
    mapped=[n for n in nodes if n['category']=='conv_group' and n['site'] is not None]
    require(sorted(n['site'] for n in mapped)==list(range(63)),'Candidate Conv graph mapping incomplete')
    wanted=[n for n in mapped if n['geometry'] in targets]
    require({n['geometry'] for n in wanted}==set(targets),'Missing target geometry')
    def dots(n): return sum(c for sym in n['device_symbols'] for op,c in hist[sym].items() if op.startswith('IDP.4A.S8.S8'))
    evidence=[dict(site=n['site'],geometry=n['geometry'],symbols=n['device_symbols'],idp_signed_static=dots(n)) for n in wanted]
    require(all(n['idp_signed_static']>0 for n in evidence),'DP4A requested but no signed IDP in target group')
    result.update(mapped_conv_sites=len(mapped),target_instruction_evidence=evidence,static_idp_signed=sum(c for h in hist.values() for op,c in h.items() if op.startswith('IDP.4A.S8.S8')))
    e.dump(dest/'graph_mapping.json',nodes); e.dump(dest/'audit.json',result)
    return result


def check_protocol(a,r):
    for k in ('names','conf','nms_iou','max_det','max_map_drop','seed','limit','threads','device_id'):
        require(getattr(a,k)==r['config'][k],f'Protocol mismatch {k}')
    require(a.manifest and a.limit==200 and min(a.warmup,a.benchmark_number,a.benchmark_repeat,a.confirm_repeat)>0,'Invalid validation protocol')


def main():
    ap=argparse.ArgumentParser(description=__doc__); e.common_args(ap)
    ap.add_argument('--step05f-dir',required=True); ap.add_argument('--step06a-dir',required=True)
    ap.add_argument('--cuda-home',default='/usr/local/cuda-12.4'); ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--geometries',type=int,nargs='+',default=[27,25,28,16,41])
    ap.add_argument('--min-gain',type=float,default=3.0); ap.add_argument('--confirm-repeat',type=int,default=7)
    ap.set_defaults(warmup=10,benchmark_number=10,benchmark_repeat=5)
    a=ap.parse_args(); a.expected_images=200; a.reconstruct_ptx=False
    src=Path(a.step05f_dir).resolve(); auditdir=Path(a.step06a_dir).resolve(); out=Path(a.out_dir).resolve()
    require(all(not out.is_relative_to(z) and not z.is_relative_to(out) for z in (src,auditdir)), 'Output must be separate from previous steps')
    out.mkdir(parents=True,exist_ok=True); marker=out/'selection.json'; marker.unlink(missing_ok=True)
    rp=out/'06b_report.json'; report=dict(status='RUNNING',revision='06b_bounded_mapping_v1',config=vars(a)); e.dump(rp,report)
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=read(src/'05f_report.json'); sel=read(src/'selection.json'); ar=read(auditdir/'06a_report.json')
        require(r['status']==sel['status']=='SCHEDULE_FINAL_PASS' and r['selection']==sel and r['exact'] and r['strict_device_tir'] and r['images']==200,'05f incomplete')
        require(ar['status']=='CODEGEN_AUDIT_PASS' and ar['exact_cubin_coverage'] and ar['exact_instruction_coverage'] and not ar['float_opcode_review'] and ar['artifact_unchanged'],'06a incomplete')
        require(ar['revision']=='06a_v2_payload_format' and hasattr(a6,'payload_format'),'Install 06a v2 as pipeline/06a_codegen_audit.py')
        for v in (r,ar): require((v['sha256'],v['target'],v['gpu'],v['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Identity mismatch')
        require(ar['source_05f_sha256']==e.sha_file(src/'05f_report.json') and ar['source_selection_sha256']==e.sha_file(src/'selection.json') and ar['source_bundle_manifest_sha256']==e.sha_file(src/'bundle_hashes.json'),'06a provenance mismatch')
        check_protocol(a,r); require(0<=a.min_gain and len(a.geometries)==len(set(a.geometries)),'Invalid search options')
        root=src/'selected'; bundle=read(src/'bundle_hashes.json'); require(a6.tree(root)==bundle and len(bundle)==r['bundle_file_count'] and e.sha_file(src/'bundle_hashes.json')==r['bundle_manifest_sha256'],'05f bundle changed')
        ev=root/'evidence'; mixed=root/'mixed'; verify_hashes(mixed,r['build']['artifact_hashes']); require(v5.audit_device(mixed,r['build'],r['recomputed_device_audit'])==r['recomputed_device_audit'],'05f TIR audit changed')
        for k,h in r['source_reports'].items(): require(e.sha_file(ev/f'{k}_report.json')==h,f'{k} source report changed')
        require(e.sha_file(ev/'05e_report.json')==r['source_05e_sha256'] and e.sha_file(ev/'05e_selection.json')==r['source_selection_sha256'],'05e evidence changed')
        base_policy={int(k):v for k,v in read(root/'schedule_policy.json').items()}; require(read(root/'schedule_policy.json')==read(ev/'05e_selection.json')['policy'] and not any(v['dp4a'] for v in base_policy.values()),'Unexpected 05f policy')
        av=ar['variants']['mixed']; require(av['model_so_sha256']==e.sha_file(mixed/'model.so') and av['expected_symbols']==r['recomputed_device_audit']['symbols'] and av['coverage']['exact_sass']['complete'] and av['coverage']['exact_resources']['complete'],'06a Mixed binary identity mismatch')
        # Re-read exact saved fatbin and its disassembly, not just summary flags.
        hist={}
        for rec in av['modules']:
            payload=Path(rec['payload']); require(payload.is_file() and e.sha_file(payload)==rec['sha256'],'06a payload missing/changed')
            b=rec['binary']; require(b['architecture_match'] and b['sha256']==rec['sha256'],'06a binary identity mismatch')
            sass=a6.sass_inventory(Path(b['commands'][0]['stdout']).read_text()); a6.merge_unique(hist,sass)
        require(set(hist)==set(av['expected_symbols']) and hist==read(auditdir/'mixed/instruction_histograms.json')['exact_sass'],'06a exact SASS inventory mismatch')
        require(not any(a6.sass_flags(z).get('float_opcode_candidate') for z in hist.values()),'06a float opcode candidates found')
        inventory=read(ev/'conv_inventory.json'); mod=relay.transform.InferType()(tvm.ir.load_json((mixed/'input_relay.json').read_text()))
        require(d4.json_value(d4.inventory_from(mod,target))==inventory,'Conv geometry/weight hash mismatch')
        keys={}; specs={}; site_gid={}
        for s in sorted(inventory,key=lambda z:z['index']):
            g=keys.setdefault(c4.key(s),len(keys)); specs.setdefault(g,s); site_gid[s['index']]=g
        require(len(specs)==44 and set(site_gid)==set(range(63)) and set(base_policy)==set(specs),'Incomplete Conv inventory')
        targets=set(a.geometries); require(targets<=set(specs) and all(specs[g]['weight_shape'][2]%4==0 and not any(specs[g]['padding']) for g in targets),'Unsupported target geometry')
        arch=ar['arch']; require(arch=='sm_'+dev.compute_version.replace('.',''),'Wrong GPU architecture')
        tools={k:a6.tool(Path(a.cuda_home),k) for k in ('cuobjdump','nvdisasm','ptxas','nvcc')}; require(tools['cuobjdump'],'cuobjdump required')
        evaluation=root/'evaluation'; verify_hashes(evaluation,r['evaluation_hashes'])
        require(e.sha_file(a.manifest)==r['evaluation_hashes']['image_manifest.txt'],'Image manifest changed')
        image=r['benchmark']['image']; require(image in Path(a.manifest).read_text().splitlines(),'Benchmark image missing')
        cv2.setNumThreads(1); im=cv2.imread(str(Path(a.images)/image)); require(im is not None,'Benchmark image unreadable'); x,_=e.prepare_x(im,inp)
        z=np.full(tuple(inp['shape']),inp['zero_points'][0],np.int8)
        tests=[('real_zero',z),('integer_zero',np.zeros_like(z)),('random_int8',np.random.default_rng(a.seed).integers(-128,128,z.shape,dtype=np.int8)),('fixed_real',x)]
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_05f_sha256=e.sha_file(src/'05f_report.json'),source_06a_sha256=e.sha_file(auditdir/'06a_report.json'),source_bundle_manifest_sha256=e.sha_file(src/'bundle_hashes.json'),geometry_targets=[dict(geometry=g,spec=specs[g],sites=[i for i,v in site_gid.items() if v==g]) for g in sorted(targets)],gpu_before=p5.smi(),variants={},benchmark_image=image)
        e.dump(rp,report); print('PROVENANCE_PASS',arch,'geometries=',sorted(targets),flush=True)
        # A failed experimental Tensorize is not silently replaced by direct DP4A.
        try:
            report['tensorize_micro']=micro_test(out/'tensorize_dot4',target,dev,tools,arch,a.seed)
            print('TENSORIZE_PASS',report['tensorize_micro']['values'],'IDP=',report['tensorize_micro']['idp_signed_static'],flush=True)
        except Exception as exc:
            report['tensorize_micro']=dict(status='REVIEW',tensorize_api=False,error=str(exc),traceback=traceback.format_exc()); print('TENSORIZE_REVIEW',str(exc),flush=True)
        e.dump(rp,report)
        base=dict(status='VERIFIED_REFERENCE',folder=str(mixed),build=r['build'],policy=base_policy)
        models={'mixed':base}; policies={g:dict(v,dp4a=g in targets) for g,v in base_policy.items()}
        resize,keep_resize=a4.install_strategy(); intrinsics,keep_intrin=b4.install_intrinsics(); state,keep_conv=install_strategy(specs)
        for name in ('pack_w','pack_xw'):
            state['mode']=name
            try:
                info=s5.build_variant(name,policies,state,resize,intrinsics,mod,inventory,target,dev,out)
                info['policy']=policies; info['packing_mode']=name
                anchor=s5.open_model(base,dev)
                try: info['smoke']=s5.smoke(info,anchor,tests,dev,meta)
                finally: del anchor; gc.collect()
                info['machine_code']=audit_candidate(name,info,tools,arch,out,inventory,site_gid,targets,a)
                info['screen']=s5.compare_speed(base,info,x,dev,a,a.benchmark_repeat)
                info['status']='PASS'; models[name]=info; report['variants'][name]=info
                print('SCREEN',name,'speedup=',info['screen']['speedup'],'paired=',info['screen']['paired_speedup_median'],'kernels=',info['build']['device_audit']['device_primfuncs'],flush=True)
            except Exception as exc:
                report['variants'][name]=dict(status='REJECTED',error=str(exc),traceback=traceback.format_exc()); print('CANDIDATE_REJECT',name,str(exc),flush=True)
            e.dump(rp,report)
        # Confirm both successfully built candidates, including a marginal first result.
        confirmed=[]
        for name in models:
            if name=='mixed': continue
            info=models[name]; info['confirmation']=s5.compare_speed(base,info,x,dev,a,a.confirm_repeat)
            print('CONFIRM',name,'speedup=',info['confirmation']['speedup'],'wins=',info['confirmation']['wins'],'accepted=',info['confirmation']['accepted'],flush=True)
            if info['confirmation']['accepted'] and info['screen']['accepted']: confirmed.append(name)
        confirmed.sort(key=lambda n:models[n]['confirmation']['paired_speedup_median'],reverse=True)
        e.dump(rp,report)
        # Always re-run Mixed on all 200 images, and test only speed-eligible finalists.
        dest=out/'evaluation'; dest.mkdir(exist_ok=True)
        runtimes={'baseline':s5.open_model(base,dev)}
        for n in confirmed: runtimes[n]=s5.open_model(models[n],dev)
        try: results,count=e.evaluate(runtimes,inp,meta,dev,a,dest,tflite=False)
        finally: del runtimes; gc.collect()
        require(count==200 and e.sha_file(dest/'ground_truth.json')==r['evaluation_hashes']['ground_truth.json'] and e.sha_file(dest/'image_manifest.txt')==r['evaluation_hashes']['image_manifest.txt'],'Evaluation dataset changed')
        require(results['baseline']['accuracy']==r['results']['mixed']['accuracy'] and e.sha_file(dest/'baseline_detections.json')==r['evaluation_hashes']['mixed_detections.json'],'05f reference changed')
        def parity(n):
            return results[n]['accuracy']==results['baseline']['accuracy'] and results[n]['task_status']=='WITHIN_TOLERANCE' and all(z['exact_pct']==100 and z['max_lsb']==0 for z in results[n]['tensor_vs_baseline']) and e.sha_file(dest/f'{n}_detections.json')==e.sha_file(dest/'baseline_detections.json')
        parity_reject=[n for n in confirmed if not parity(n)]; winner=next((n for n in confirmed if parity(n)),'mixed'); chosen=models[winner]
        # Final paired fixed-input benchmark, including the 05f reference, no CPU TFLite interleaving.
        final_models={'mixed':s5.open_model(base,dev)}
        if winner!='mixed': final_models[winner]=s5.open_model(chosen,dev)
        try: bench=v4.benchmark_sync(final_models,x,dev,a.warmup,a.benchmark_number,a.confirm_repeat)
        finally: del final_models; gc.collect()
        # No promotion when the final benchmark does not reproduce the gain.
        tentative=winner; final_gain=bench['mixed']['median_ms']/bench[winner]['median_ms']
        if winner!='mixed':
            ratios=[u/v for u,v in zip(bench['mixed']['repeat_median_ms'],bench[winner]['repeat_median_ms'])]; threshold=1+a.min_gain/100
            if final_gain<threshold or float(np.median(ratios))<threshold or sum(z>1 for z in ratios)<=len(ratios)/2: winner='mixed'; chosen=base
        report.update(results=results,images=count,parity_rejections=parity_reject,benchmark=bench,tentative_winner=tentative,selected_speedup=bench['mixed']['median_ms']/bench[winner]['median_ms'],gpu_after=p5.smi())
        # New package is independent of the older verified bundle; no source mutation.
        final=out/'selected'; require(not final.exists(),'Use a fresh output directory or remove old selected/ after backing it up')
        final.mkdir(); artifact=final/'artifact'; shutil.copytree(chosen['folder'],artifact)
        verify_hashes(artifact,chosen['build']['artifact_hashes']); e.dump(final/'schedule_policy.json',chosen['policy'])
        final_ev=final/'evidence'; final_ev.mkdir()
        for f in (src/'05f_report.json',src/'selection.json',auditdir/'06a_report.json'):
            shutil.copy2(f,final_ev/('05f_selection.json' if f.name=='selection.json' else f.name))
        shutil.copy2(Path(__file__),final_ev/Path(__file__).name)
        shutil.copytree(dest,final/'evaluation')
        if winner!='mixed': shutil.copytree(out/'codegen'/winner,final/'machine_code')
        else: shutil.copytree(auditdir/'mixed',final/'machine_code')
        ref=s5.open_model(base,dev); reloaded=e.load_artifact(artifact,dev,chosen['build']['artifact_hashes'])
        try: report['final_reload']=v4.compare({'baseline':ref,'selected':reloaded},tests,dev,meta)
        finally: del ref,reloaded; gc.collect()
        require(a6.tree(root)==bundle,'05f bundle changed during experiment')
        hashes=a6.tree(final); e.dump(out/'bundle_hashes.json',hashes)
        errors=[n for n,v in report['variants'].items() if v['status']!='PASS']
        status='CODEGEN_FINAL_PASS' if report['tensorize_micro']['status']=='PASS' and not errors and not parity_reject else 'CODEGEN_FINAL_REVIEW'
        accuracy=results['baseline' if winner=='mixed' else winner]['accuracy']
        selection=dict(status=status,selected=winner,artifact_dir=str(artifact),policy_json=str(final/'schedule_policy.json'),bundle_hashes=str(out/'bundle_hashes.json'),sha256=sha,target=str(target),build=chosen['build'],exact=True,strict_device_tir=True,images=200,accuracy=accuracy,benchmark_median_ms=bench[winner]['median_ms'],speedup_vs_05f=report['selected_speedup'],scope='Verified final binary; micro-test Tensorize is not full-Conv Tensorize; full model candidates use direct DP4A with runtime operand packing, MMA not attempted')
        e.dump(marker,selection); report.update(status=status,selection=selection,bundle_file_count=len(hashes),bundle_manifest_sha256=e.sha_file(out/'bundle_hashes.json'),exact=True,strict_device_tir=True,experimental_rejections=errors,tflite_reference_from_05f=r['results']['tflite']['accuracy'],evaluation_hashes=a6.tree(dest),scope=selection['scope'])
        e.dump(rp,report); print('FINAL',status,'selected=',winner,'median_ms=',selection['benchmark_median_ms'],'speedup=',selection['speedup_vs_05f'],'exact=True strict=True images=200 tensorize=',report['tensorize_micro']['status'],flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); raise


if __name__=='__main__': main()
