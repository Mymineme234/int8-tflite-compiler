#!/usr/bin/env python3
"""04d: integrate the tested 04c direct INT8 convolution into the 04b Relay graph.
Keep the graph, integer resize and two-word requantization unchanged. The CUDA
schedule is deliberately a correctness schedule: one thread per spatial output,
inline pure pointwise intermediate stages, materialize root reductions and outputs.
No TVM source edits, external libraries, or TOPS-based estimates.
Run in a fresh Python process (registrations are process local).
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import traceback

import numpy as np
import tvm
from tvm import relay, te, tir
from tvm.relay.backend import te_compiler
from tvm.relay.op import op as reg

c4 = importlib.import_module('04c_integer_conv_lowering')
b4, a4, e = c4.b4, c4.a4, c4.e


def shape_key(spec):
    return tuple(tuple(spec[k]) for k in ('data_shape', 'weight_shape', 'output_shape'))


def install_conv_strategy(threads=128):
    """Keep the stock strategy outside the supported static dense INT8 contract.
    For a matching CUDA convolution, use exactly the compute tested at 04c.
    The schedule must handle the WHOLE fused primitive, not only the conv tensor.
    """
    original = tvm.ir.Op.get('nn.conv2d').get_attr('FTVMStrategy')
    assert original is not None
    records = dict(dispatch=[], compute=[], schedule=[], fallback=[])

    def compute(attrs, inputs, out_type):
        spec = c4.spec_from(attrs, inputs, out_type)
        result = c4.conv_compute(attrs, inputs, out_type)
        records['compute'].append(spec)
        return result

    def schedule(attrs, outs, target):
        # Unlike simple_schedule in 04c, outs can be the final clip/cast/add
        # of a fused primitive. Build the schedule from the complete TE DAG.
        with target:
            outputs = list(outs)
            sch = te.create_schedule([t.op for t in outputs])
            out_ops = {t.op for t in outputs}
            stages = [st.op for st in sch.stages if isinstance(st.op, te.ComputeOp)]
            convs = [op for op in stages if op.name.startswith('lab_direct_conv')]
            assert convs, 'Custom convolution schedule called without custom compute'
            record = dict(conv=[], inline=[], root=[], output_shapes=[c4.shape(t) for t in outputs])
            for op in convs:
                # All 63 model convolutions have padding=0 after QNN lowering.
                # For standalone nonzero padding the first input here is padded.
                assert len(op.input_tensors) == 2
                record['conv'].append(dict(name=op.name,
                    data_shape=c4.shape(op.input_tensors[0]),
                    weight_shape=c4.shape(op.input_tensors[1]),
                    output_shape=c4.shape(op.output(0)),
                    reduction_extents=[int(ax.dom.extent) for ax in op.reduce_axis]))
            # Inline pure, single-result non-reduction intermediates, including
            # lab_conv_pad. Do not inline a conv/reduction or a public output.
            for op in stages:
                if op not in out_ops and not op.reduce_axis and int(op.num_outputs) == 1:
                    sch[op].compute_inline()
                    record['inline'].append(op.name)
                    continue
                assert op.axis, f'Scalar root stage needs explicit scheduling: {op.name}'
                flat = sch[op].fuse(*op.axis) if len(op.axis)>1 else op.axis[0]
                bx, tx = sch[op].split(flat, factor=threads)
                sch[op].bind(bx, te.thread_axis('blockIdx.x'))
                sch[op].bind(tx, te.thread_axis('threadIdx.x'))
                # Keep reduction axes serial; an intermediate conv stays at root
                # (global workspace), so epilogue stages can consume it safely.
                record['root'].append(dict(name=op.name,
                    shape=c4.shape(op.output(0)), reduction=bool(op.reduce_axis),
                    is_output=op in out_ops, threads=threads))
            records['schedule'].append(record)
            return sch

    def dispatch(attrs, inputs, out_type, target):
        reason = None
        if target.kind.name == 'cuda':
            try:
                spec = c4.spec_from(attrs, inputs, out_type)
            except (AssertionError, TypeError, ValueError, tvm.error.TVMError) as exc:
                reason = str(exc) or 'outside tested dense NHWC/HWIO INT8 contract'
            else:
                records['dispatch'].append(spec)
                strategy = reg.OpStrategy()
                strategy.add_implementation(compute, schedule,
                    name='lab.direct_conv2d.int8.cuda.04d', plevel=20)
                return strategy
        else:
            reason = 'non-CUDA target'
        records['fallback'].append(dict(reason=reason, target=str(target),
            data_layout=str(attrs.data_layout), kernel_layout=str(attrs.kernel_layout),
            input_dtypes=[str(t.dtype) for t in inputs], output_dtype=str(out_type.dtype)))
        with target:
            return original(attrs, inputs, out_type, target)

    generic = tvm.target.get_native_generic_func('lab_integer_conv2d_strategy_04d')
    generic.set_default(dispatch, allow_override=True)
    reg.register_strategy('nn.conv2d', generic, level=100)
    # Keep callbacks/native generic alive for the entire build.
    return records, (original, generic, dispatch, compute, schedule)


def inventory_from(mod, target):
    canonical = c4.canonicalize(mod, target)
    calls = c4.collect(canonical, 'nn.conv2d')
    assert len(calls) == 63 and not c4.collect(canonical, 'qnn.conv2d')
    rows=[]
    for i, call in enumerate(calls):
        spec = c4.spec_from(call.attrs, [x.checked_type for x in call.args], call.checked_type)
        assert isinstance(call.args[1], relay.Constant)
        w=call.args[1].data.numpy()
        assert w.dtype==np.int8 and tuple(w.shape)==spec['weight_shape']
        rows.append(dict(index=i, **spec, weight_sha256=hashlib.sha256(w.tobytes()).hexdigest()))
    return rows


def json_value(v):
    return json.loads(json.dumps(v))


def coverage(records, inventory):
    expected={c4.key(s) for s in inventory}
    computed={c4.key(s) for s in records['compute']}
    scheduled={shape_key(c) for s in records['schedule'] for c in s['conv']}
    expected_shapes={shape_key(s) for s in inventory}
    # In this exact model geometry triples uniquely determine the full spec.
    assert len(expected)==len(expected_shapes)==44
    missing_compute=expected-computed; missing_schedule=expected_shapes-scheduled
    extra_compute=computed-expected; extra_schedule=scheduled-expected_shapes
    return dict(expected_sites=len(inventory), expected_geometries=len(expected),
        compute_callbacks=len(records['compute']), strategy_callbacks=len(records['dispatch']),
        schedule_callbacks=len(records['schedule']),
        scheduled_conv_stages=sum(len(s['conv']) for s in records['schedule']),
        covered_compute_geometries=len(expected & computed),
        covered_schedule_geometries=len(expected_shapes & scheduled),
        missing_compute=sorted(missing_compute), missing_schedule=sorted(missing_schedule),
        extra_compute=sorted(extra_compute), extra_schedule=sorted(extra_schedule),
        fallback_count=len(records['fallback']),
        complete=not (missing_compute or missing_schedule or extra_compute or extra_schedule or records['fallback']))


def audit_all_device(folder, build):
    # Check every CUDA PrimFunc in actual final LowerIntrin snapshot, including
    # multiple device kernels produced by one fused Relay primitive.
    summary=build['device_audit']
    lr=json.loads((folder/'lowered/lowering_report.json').read_text())
    rows=[v for v in lr['tir_snapshots'] if v['pass_name'].split('.')[-1]=='LowerIntrin']
    assert rows, 'Missing final device TIR snapshot'
    path=(folder/'lowered'/rows[-1]['file']).with_suffix('.json')
    m=tvm.ir.load_json(path.read_text()); funcs={}; symbols=[]
    for g,f in m.functions.items():
        if not isinstance(f,tir.PrimFunc): continue
        attrs=f.attrs
        tg=attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        sym=str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
        if (tg is not None and tg.kind.name=='cuda') or (tg is None and '_kernel' in sym):
            funcs[g]=f; symbols.append(sym)
    assert funcs
    audit=c4.inspect_device(tvm.IRModule(funcs))
    actual=json.loads((folder/'device_dtype_audit.json').read_text())
    matched={f['symbol'] for f in actual['functions']}
    audit.update(symbols=sorted(symbols), all_symbols_matched=set(symbols)==matched,
        expected_graph_functions=summary['expected_graph_functions'],
        covered_graph_functions=summary['covered_graph_functions'],
        cuda_kernel_definitions=summary['cuda_kernel_definitions'],
        snapshot=str(path))
    assert audit['all_symbols_matched'], 'Some device functions escaped graph-linked audit'
    assert audit['primfuncs']==summary['device_primfuncs']==summary['cuda_kernel_definitions']
    e.dump(folder/'all_device_dtype_audit.json',audit)
    print('ALL_DEVICE_AUDIT', {k:v for k,v in audit.items() if k!='symbols'},flush=True)
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.add_argument('--step04b-dir',required=True); p.add_argument('--step04c-dir',required=True)
    p.add_argument('--threads',type=int,default=4); p.add_argument('--block-threads',type=int,default=128)
    a=p.parse_args(); a.expected_images=200
    src=Path(a.step04b_dir); unit=Path(a.step04c_dir); out=Path(a.out_dir)
    assert a.limit==200 and a.manifest and a.block_threads in (64,128,256)
    for upstream in (src,unit):
        assert out.resolve()!=upstream.resolve() and not out.resolve().is_relative_to(upstream.resolve())
    out.mkdir(parents=True,exist_ok=True)
    report=dict(status='RUNNING',config=vars(a)); records=None; intrinsics=None
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=json.loads((src/'04b_report.json').read_text()); u=json.loads((unit/'04c_report.json').read_text())
        assert r['status']=='INTEGER_REQUANT_PASS' and r['exact'] and r['strict_device_tir']
        assert u['status']=='INTEGER_CONV_UNIT_PASS' and u['exact'] and u['verified_sites']==63 and u['verified_geometries']==44
        assert u['source_04b_sha256']==e.sha_file(src/'04b_report.json')
        for upstream in (r,u):
            assert (upstream['sha256'],upstream['target'],upstream['tvm'],upstream['gpu'])==(sha,str(target),tvm.__version__,dev.device_name)
        assert u['config']['block_threads']==a.block_threads, 'Use tested 04c thread count'
        assert all(r['config'][k]==getattr(a,k) for k in ('names','conf','nms_iou','max_det','max_map_drop','images','labels','seed','limit'))
        assert Path(a.manifest).read_text().splitlines()==(src/'image_manifest.txt').read_text().splitlines()
        assert all(t['exact'] and t['max_abs']==0 for t in u['tests']) and len(u['tests'])==151
        assert all(not k['audit']['unexpected_dtypes'] for k in u['kernels']) and len(u['kernels'])==44
        assert all(t['exact'] for t in u['toy_test']['cases']) and not u['toy_test']['audit']['unexpected_dtypes']
        base_dir=src/'integer_requant'
        base=e.load_artifact(base_dir,dev,r['build']['artifact_hashes'])
        assert not relay.load_param_dict((base_dir/'input_relay.params').read_bytes())
        mod=relay.transform.InferType()(tvm.ir.load_json((base_dir/'input_relay.json').read_text()))
        expected_resize={(a4.shape(c.args[0].checked_type),a4.shape(c.checked_type)) for c in a4.find_resize(mod)}
        inventory=inventory_from(mod,target)
        assert json_value(inventory)==u['inventory']==json.loads((unit/'conv_inventory.json').read_text()), 'Conv contract or actual weights changed after 04c'
        assert all(not any(s['padding']) for s in inventory)
        assert sum(s['macs'] for s in inventory)==u['conv_macs']==3331532800
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,
            source_04b_sha256=e.sha_file(src/'04b_report.json'),source_04c_sha256=e.sha_file(unit/'04c_report.json'),
            conv_sites=63,unique_geometries=44,conv_macs=u['conv_macs'],conv_ops=u['conv_ops'],
            schedule_policy='root-stage correctness: inline non-reduction intermediates; one thread per output of each materialized stage; no tiling or tensorization')
        e.dump(out/'conv_inventory.json',inventory)
        print('PROVENANCE_PASS sites=63 geometries=44 MACs=',u['conv_macs'],flush=True)
        # Reinstall all process-local overrides, then clear cached TE lowering.
        resize_records, keep_resize=a4.install_strategy()
        intrinsics, keep_intrin=b4.install_intrinsics()
        records, keep_conv=install_conv_strategy(a.block_threads)
        te_compiler.get().clear()
        dest=out/'integrated'; build=e.build(mod,dest,target,dev)
        report['build']=build
        cv=coverage(records,inventory); report['conv_strategy_coverage']=cv
        print('CONV_STRATEGY_COVERAGE',json.dumps(cv),flush=True)
        e.dump(out/'conv_strategy_records.json',records)
        e.dump(out/'intrinsic_lowering_records.json',intrinsics)
        report['intrinsic_records_summary']=dict(Counter(x['op']+':'+x['status'] for x in intrinsics))
        print('INTRINSIC_RULES',report['intrinsic_records_summary'],flush=True)
        assert cv['complete'], 'Not all 04c conv geometries reached custom compute and schedule'
        assert expected_resize<=set(resize_records), '04a resize strategy not used'
        assert all(row['status']=='REPLACED' for row in intrinsics) and intrinsics, 'Missing or fallback requantization'
        assert {'tir.q_multiply_shift','tir.q_multiply_shift_per_axis'}=={x['op'] for x in intrinsics}
        report['custom_resize_shapes']=sorted(set(resize_records))
        assert build['conv_dtype_layout_counts']=={'nn.conv2d NHWC / HWIO : int8 x int8 -> int32':63}
        assert not build['relay_fp32_ops']
        saved=relay.transform.InferType()(tvm.ir.load_json((dest/'input_relay.json').read_text()))
        assert tvm.ir.structural_equal(mod,saved)
        report['same_relay_ir']=True
        # Same Relay graph and params input do not imply identical runtime graph.
        audit=build['device_audit']; all_audit=audit_all_device(dest,build)
        report['all_device_audit']=all_audit
        strict=(audit['status']=='INTEGER_DEVICE_TIR' and audit['strict_width_status']=='NO_INT16_INT64_NODES_DETECTED'
                and audit['graph_interface_status']=='INT8_INT32_GRAPH' and not all_audit['unexpected_dtypes'])
        report['strict_device_tir']=strict
        e.dump(out/'04d_report.json',report)
        assert strict, 'Integer device audit not passed; do not evaluate an unverified program'
        candidate=e.load_artifact(dest,dev,build['artifact_hashes'])
        x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
        smoke=[]
        for z in (x,np.zeros_like(x),np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8)):
            old,_=e.run(base,z,dev,meta); fresh,_=e.run(candidate,z,dev,meta)
            smoke.append([int(np.abs(v.astype(np.int32)-w.astype(np.int32)).max()) for v,w in zip(old,fresh)])
        report['smoke_max_lsb']=smoke; print('SMOKE_MAX_LSB',smoke,flush=True)
        # Accuracy is the gate; timings are observed only, not selection criteria.
        results,n=e.evaluate({'baseline':base,'integrated':candidate},inp,meta,dev,a,out,tflite=True)
        report.update(results=results,images=n)
        exact=all(t['exact_pct']==100.0 and t['max_lsb']==0 for t in results['integrated']['tensor_vs_baseline']) and all(max(s)==0 for s in smoke)
        ok=exact and strict and results['integrated']['task_status']=='WITHIN_TOLERANCE'
        report.update(status='LOWERING_INTEGRATION_PASS' if ok else 'LOWERING_INTEGRATION_REVIEW',exact=exact,
            evaluation_hashes={f:e.sha_file(out/f) for f in ('image_manifest.txt','ground_truth.json','baseline_detections.json','integrated_detections.json','tflite_detections.json')},
            extra_artifact_hashes={'all_device_dtype_audit.json':e.sha_file(dest/'all_device_dtype_audit.json')},
            note='Callback counts are not layer execution counts; graph primitive groups may launch multiple CUDA kernels. Device TIR only, host ABI excluded.',
            next='04e: reload saved 04d artifacts, verify provenance and finalize lowering before scheduling experiments')
        e.dump(out/'04d_report.json',report)
        print('FINAL',report['status'],'exact=',exact,'strict=',strict,'conv_geometries=',cv['covered_schedule_geometries'],flush=True)
        if not ok: raise SystemExit(2)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc())
        if records is not None: e.dump(out/'conv_strategy_records.json',records)
        if intrinsics is not None: e.dump(out/'intrinsic_lowering_records.json',intrinsics)
        e.dump(out/'04d_report.json',report); raise


if __name__=='__main__': main()
