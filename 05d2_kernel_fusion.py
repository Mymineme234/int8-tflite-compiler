#!/usr/bin/env python3
"""05d2: fuse a direct Conv reduction with its same-shape pointwise epilogue.
Independent full-network ablation against 04e, not against isolated 05c/05d1.
All 200 images and 3 synthetic inputs must match the original INT8 outputs.
"""
import argparse
from collections import Counter
import importlib
from pathlib import Path
import traceback
import numpy as np
import tvm
from tvm import relay, te
from tvm.relay.backend import te_compiler
from tvm.relay.op import op as reg

p=importlib.import_module('05d1_tensorization')
c4,d4,e=p.c4,p.d4,p.e
b4,a4=c4.b4,c4.a4
v4=p.p5.v4
require,read=p.require,p.read


def install_fusion_strategy(threads):
    original=tvm.ir.Op.get('nn.conv2d').get_attr('FTVMStrategy')
    records=dict(dispatch=[],compute=[],schedule=[],fallback=[])
    def compute(attrs,inputs,out_type):
        spec=c4.spec_from(attrs,inputs,out_type); records['compute'].append(spec)
        return c4.conv_compute(attrs,inputs,out_type)
    def schedule(attrs,outs,target):
        with target:
            outputs=list(outs); sch=te.create_schedule([x.op for x in outputs]); out_ops={x.op for x in outputs}
            stages=[st.op for st in sch.stages if isinstance(st.op,te.ComputeOp)]
            convs=[op for op in stages if op.name.startswith('lab_direct_conv')]; require(bool(convs),'Missing custom Conv compute')
            record=dict(conv=[],inline=[],root=[],output_shapes=[c4.shape(t) for t in outputs],fusion='ROOT_FALLBACK')
            for op in convs:
                require(len(op.input_tensors)==2,'Unexpected Conv input count')
                record['conv'].append(dict(name=op.name,data_shape=c4.shape(op.input_tensors[0]),weight_shape=c4.shape(op.input_tensors[1]),output_shape=c4.shape(op.output(0)),reduction_extents=[int(ax.dom.extent) for ax in op.reduce_axis]))
            # Safe pilot: exactly one reduction, one final output, same shape,
            # no other materialized reduction, and pointwise/injective consumers.
            # Other graph primitives retain exactly the 04d root policy.
            can=(len(convs)==1 and len(outputs)==1 and convs[0] not in out_ops and not outputs[0].op.reduce_axis and c4.shape(convs[0].output(0))==c4.shape(outputs[0]) and all(not op.reduce_axis or op in convs for op in stages) and all(int(op.num_outputs)==1 for op in stages))
            if can:
                # Conservative check: all stages that transitively consume Conv
                # have the same shape and are explicitly elementwise/broadcast.
                depend={convs[0]}
                for op in stages:
                    if op in depend: continue
                    if any(t.op in depend for t in op.input_tensors): depend.add(op)
                downstream=[op for op in depend if op not in convs]
                can=outputs[0].op in depend and all(c4.shape(op.output(0))==c4.shape(outputs[0]) and (str(op.tag).startswith(('elemwise','broadcast')) or str(op.tag)=='injective') for op in downstream)
                record['downstream']=[dict(name=op.name,tag=str(op.tag),shape=c4.shape(op.output(0))) for op in downstream]
            # Track actual TE Operation objects, not their non-unique names.
            # Names are retained only for human-readable diagnostics.
            record['duplicate_stage_names']={str(k):v for k,v in Counter(op.name for op in stages).items() if v>1}
            record['output_op_names']=[str(t.op.name) for t in outputs]
            inline_ops=set()
            for op in stages:
                if op not in out_ops and not op.reduce_axis and int(op.num_outputs)==1:
                    sch[op].compute_inline()
                    inline_ops.add(op)
                    record['inline'].append(op.name)

            def bind_root(op):
                require(bool(op.axis),f'Scalar root stage {op.name}')
                flat=sch[op].fuse(*op.axis) if len(op.axis)>1 else op.axis[0]
                bx,tx=sch[op].split(flat,factor=threads)
                sch[op].bind(bx,te.thread_axis('blockIdx.x'))
                sch[op].bind(tx,te.thread_axis('threadIdx.x'))
                record['root'].append(dict(name=op.name,shape=c4.shape(op.output(0)),threads=threads,reduction=bool(op.reduce_axis),is_output=op in out_ops))
                return tx

            # Schedule the output explicitly, so it cannot be skipped because
            # an inlined intermediate happens to have the same name.
            output_op=outputs[0].op if can else None
            output_thread=None
            if can:
                require(output_op in stages and output_op not in inline_ops,
                        f'Output operation missing or inlined: {output_op.name}')
                output_thread=bind_root(output_op)
            for op in stages:
                if op in inline_ops: continue
                if can and (op.same_as(convs[0]) or op.same_as(output_op)): continue
                bind_root(op)
            records['schedule'].append(record)
            if can:
                require(output_thread is not None,'Missing output thread after explicit output binding')
                conv=convs[0]
                sch[conv].set_scope('local')
                sch[conv].compute_at(sch[output_op],output_thread)
                record['fusion']='LOCAL_CONV_EPILOGUE'; record['local_scope']='local'; record['output_thread']='threadIdx.x'
            return sch
    def dispatch(attrs,inputs,out_type,target):
        if target.kind.name=='cuda':
            try: spec=c4.spec_from(attrs,inputs,out_type)
            except (AssertionError,TypeError,ValueError,tvm.error.TVMError) as exc: reason=str(exc) or 'Unsupported contract'
            else:
                records['dispatch'].append(spec); strategy=reg.OpStrategy(); strategy.add_implementation(compute,schedule,name='lab.direct_conv2d.int8.cuda.05d2',plevel=20); return strategy
        else: reason='Non-CUDA target'
        records['fallback'].append(dict(reason=reason,target=str(target)))
        with target: return original(attrs,inputs,out_type,target)
    generic=tvm.target.get_native_generic_func('lab_integer_conv2d_strategy_05d2'); generic.set_default(dispatch,allow_override=True); reg.register_strategy('nn.conv2d',generic,level=100)
    return records,(original,generic,dispatch,compute,schedule)


def main():
    ap=argparse.ArgumentParser(description=__doc__); e.common_args(ap)
    ap.add_argument('--step04e-dir',required=True); ap.add_argument('--step05c-dir',required=True); ap.add_argument('--allow-05c-review',action='store_true'); ap.add_argument('--block-threads',type=int,default=128); ap.add_argument('--threads',type=int,default=4); a=ap.parse_args(); a.expected_images=200
    require(a.limit==200 and a.manifest and a.block_threads==128,'Use 200 fixed images and original 128-thread baseline')
    out=Path(a.out_dir)
    for src in (Path(a.step04e_dir),Path(a.step05c_dir)): require(not out.resolve().is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out.resolve()),'Separate output directory required')
    out.mkdir(parents=True,exist_ok=True); rp=out/'05d2_report.json'; report=dict(status='RUNNING',revision='05d2_v2_operation_identity',config=vars(a)); e.dump(rp,report); records=None
    try:
        import cv2
        _,sha,inp,meta,target,dev=e.context(a); r,rc,root,mod,inv,_,_,_,waiver=p.upstream(a,target,dev,sha)
        paths=Path(a.manifest).read_text().splitlines(); require(len(paths)==len(set(paths))==200 and e.sha_file(Path(a.manifest))==r['evaluation_hashes']['image_manifest.txt'],'Manifest mismatch against 04e')
        base=e.load_artifact(root/'integrated',dev,r['build']['artifact_hashes'])
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04e_sha256=e.sha_file(Path(a.step04e_dir)/'04e_report.json'),source_05c_sha256=e.sha_file(Path(a.step05c_dir)/'05c_report.json'),waived_05c_rejection=rc['candidate_coverage']['failed'] if waiver else [],scope='Full-model fusion-only ablation vs 04e. No 05c selected schedules or DP4A are applied.',baseline_device_functions=r['build']['device_audit']['device_primfuncs'])
        print('PROVENANCE_PASS fusion-only, 04e baseline',flush=True)
        resize,keep_resize=a4.install_strategy(); intrinsics,keep_intrin=b4.install_intrinsics(); records,keep_conv=install_fusion_strategy(a.block_threads); te_compiler.get().clear()
        dest=out/'fused'; build=e.build(mod,dest,target,dev); report['build']=build
        cov=d4.coverage(records,inv); report['coverage']=cov; e.dump(out/'conv_strategy_records.json',records); e.dump(out/'intrinsic_lowering_records.json',intrinsics)
        require(cov['complete'],'Incomplete custom Conv coverage'); require(len(set(resize))==2,'Resize override missing'); require(intrinsics and all(z['status']=='REPLACED' for z in intrinsics),'Requant override missing')
        policies=Counter(s['fusion'] for s in records['schedule']); report['schedule_policies']=dict(policies)
        require(policies['LOCAL_CONV_EPILOGUE']>0,'No eligible fusion groups; inspect downstream tags')
        require(tvm.ir.structural_equal(mod,relay.transform.InferType()(tvm.ir.load_json((dest/'input_relay.json').read_text()))),'Relay changed')
        audit=d4.audit_all_device(dest,build); s=build['device_audit']; strict=s['status']=='INTEGER_DEVICE_TIR' and s['strict_width_status']=='NO_INT16_INT64_NODES_DETECTED' and s['graph_interface_status']=='INT8_INT32_GRAPH' and not audit['unexpected_dtypes']
        report.update(strict_device_tir=strict,all_device_audit=audit,device_functions=audit['primfuncs'],device_function_delta=audit['primfuncs']-report['baseline_device_functions']); e.dump(rp,report)
        require(strict,'Strict device dtype audit failed')
        cand=e.load_artifact(dest,dev,build['artifact_hashes']); models={'baseline':base,'fused':cand}
        x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
        tests=[('real_zero',x),('integer_zero',np.zeros_like(x)),('random_int8',np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8))]
        report['smoke']=v4.compare(models,tests,dev,meta)
        im=cv2.imread(str(Path(a.images)/paths[0])); require(im is not None,'Cannot load benchmark image'); real,_=e.prepare_x(im,inp)
        bench=v4.benchmark_sync(models,real,dev,a.warmup,a.benchmark_number,a.benchmark_repeat); report['benchmark']=bench; report['speedup']=bench['baseline']['median_ms']/bench['fused']['median_ms']
        print('BENCHMARK_FUSION', {k:v['median_ms'] for k,v in bench.items()},'speedup=',report['speedup'],flush=True)
        results,n=e.evaluate(models,inp,meta,dev,a,out,tflite=False); report.update(results=results,images=n)
        exact=all(t['exact_pct']==100 and t['max_lsb']==0 for t in results['fused']['tensor_vs_baseline']); require(exact,'Fused raw outputs differ')
        require(results['fused']['task_status']=='WITHIN_TOLERANCE','Task accuracy mismatch')
        # Reconfirm dataset consistency with the previous run, not just image names.
        require(e.sha_file(out/'ground_truth.json')==r['evaluation_hashes']['ground_truth.json'],'Ground truth changed vs 04e')
        report.update(status='FUSION_PILOT_PASS',exact=True,evaluation_hashes={f:e.sha_file(out/f) for f in ('image_manifest.txt','ground_truth.json','baseline_detections.json','fused_detections.json')},extra_artifact_hashes={'all_device_dtype_audit.json':e.sha_file(dest/'all_device_dtype_audit.json')},note='Fusion of existing Relay primitive only; no global 05c/DP4A integration. Kernel definitions are not dynamic launch counts. No SASS proof of physical registers.')
        e.dump(rp,report); print('FINAL',report['status'],'functions=',report['baseline_device_functions'],'->',report['device_functions'],'speedup=',report['speedup'],'exact=',exact,flush=True)
    except Exception:
        if records is not None: e.dump(out/'conv_strategy_records.json',records)
        report.update(status='FUSION_PILOT_REVIEW',error=traceback.format_exc()); e.dump(rp,report); raise

if __name__=='__main__': main()
