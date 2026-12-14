#!/usr/bin/env python3
"""04e: finalize the already validated 04d binary; never rebuild the model.
Recheck upstream reports, artifact hashes, strategy coverage and device TIR;
reload both binaries, compare outputs, repeat synchronized timing, and export
an immutable-by-manifest baseline plus unscheduled Conv IR for step 05.
The 200-image mAP is inherited from 04d, not remeasured here.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
import traceback

import numpy as np
import tvm
from tvm import relay, tir
import cv2

d4 = importlib.import_module('04d_lowering_integration')
c4, e = d4.c4, d4.e


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def verify_hashes(root, hashes):
    root = Path(root).resolve()
    for name, expected in hashes.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f'Missing/invalid file: {name}')
        require(e.sha_file(path) == expected, f'Hash mismatch: {path}')


def tree_hashes(root):
    return {str(p.relative_to(root)): e.sha_file(p)
            for p in sorted(root.rglob('*')) if p.is_file()}


def strict_audit(folder, report):
    """Repeat the 04d all-device audit without rewriting hashed artifact files."""
    build = report['build']; old = report['all_device_audit']
    lower = read(folder / 'lowered/lowering_report.json')
    rows = [r for r in lower['tir_snapshots'] if r['pass_name'].split('.')[-1] == 'LowerIntrin']
    require(bool(rows), 'No LowerIntrin snapshot')
    path = (folder / 'lowered' / rows[-1]['file']).with_suffix('.json')
    module = tvm.ir.load_json(path.read_text())
    funcs = {}; symbols = []
    for g, f in module.functions.items():
        if not isinstance(f, tir.PrimFunc):
            continue
        attrs = f.attrs
        target = attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        sym = str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
        if (target is not None and target.kind.name == 'cuda') or (target is None and '_kernel' in sym):
            funcs[g] = f; symbols.append(sym)
    require(bool(funcs), 'Missing CUDA PrimFuncs')
    audit = c4.inspect_device(tvm.IRModule(funcs))
    actual = read(folder / 'device_dtype_audit.json')
    require(sorted(symbols) == sorted(f['symbol'] for f in actual['functions']) == old['symbols'], 'Device symbol coverage mismatch')
    require(len(symbols) == len(set(symbols)) == 177, 'Unexpected device symbol count')
    require(audit['primfuncs'] == build['device_audit']['cuda_kernel_definitions'], 'CUDA count mismatch')
    for k in ('expression_dtypes', 'buffer_dtype_mentions', 'unexpected_dtypes', 'primfuncs'):
        require(audit[k] == old[k], f'New audit disagrees with 04d: {k}')
    require(not audit['unexpected_dtypes'], 'Non-integer device arithmetic')
    require(actual['status'] == 'INTEGER_DEVICE_TIR' and actual['strict_width_status'] == 'NO_INT16_INT64_NODES_DETECTED', 'Device audit failed')
    require(actual['graph_interface_status'] == 'INT8_INT32_GRAPH' and set(actual['graph_tensor_dtypes']) == {'int8','int32'}, 'Graph tensor type mismatch')
    return dict(**audit, symbols=sorted(symbols), snapshot_sha256=e.sha_file(path),
                scope='Device LowerIntrin only; UINT32 bit operations, bool and handles allowed; not machine-code proof')


def compare(models, inputs, dev, meta):
    results = []
    for label, x in inputs:
        raw = {k: e.run(m, x, dev, meta)[0] for k,m in models.items()}
        base = raw['baseline']
        row = dict(case=label, comparisons={})
        for k, outputs in raw.items():
            if k == 'baseline': continue
            metrics = []
            for a,b in zip(base,outputs):
                diff = np.abs(a.astype(np.int32)-b.astype(np.int32))
                metrics.append(dict(max_lsb=int(diff.max()), exact_pct=float(100*np.mean(diff==0))))
            require(all(v['max_lsb']==0 for v in metrics), f'Smoke mismatch: {label}/{k}')
            row['comparisons'][k] = metrics
        results.append(row)
        print('RELOAD_CHECK', json.dumps(row), flush=True)
    return results


def benchmark_sync(models, x, dev, warmup, number, repeat):
    """Single invocation synchronized wall time; alternate variants each repeat.
    Includes graph dispatch and sync, excludes input/output copies and decoding.
    Fixed real tensor, no TOPS estimates, no timing-based pass criterion.
    """
    names=list(models); samples={n:[] for n in names}; per_repeat={n:[] for n in names}
    for rt,name in models.values():
        rt.set_input(name,x)
    # Warm both in alternating order, synchronize every invocation.
    for i in range(warmup):
        for k in names if i%2==0 else names[::-1]:
            models[k][0].run(); dev.sync()
    for i in range(repeat):
        for k in names if i%2==0 else names[::-1]:
            rt,_=models[k]; block=[]
            for _ in range(number):
                dev.sync(); t=time.perf_counter(); rt.run(); dev.sync()
                block.append((time.perf_counter()-t)*1000)
            samples[k].extend(block); per_repeat[k].append(float(np.median(block)))
        print('BENCH_REPEAT',i+1,{k:per_repeat[k][-1] for k in names},flush=True)
    return {k:dict(samples_ms=v,repeat_median_ms=per_repeat[k], count=len(v),
                   median_ms=float(np.median(v)), mean_ms=float(np.mean(v)),
                   p90_ms=float(np.percentile(v,90)), p95_ms=float(np.percentile(v,95)),
                   min_ms=float(np.min(v)), max_ms=float(np.max(v))) for k,v in samples.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.add_argument('--step04d-dir',required=True)
    p.add_argument('--threads',type=int,default=4)
    p.set_defaults(warmup=10,benchmark_number=10,benchmark_repeat=7)
    a=p.parse_args()
    require(a.limit==200 and a.manifest, 'Use the original 200-image manifest')
    require(min(a.warmup,a.benchmark_number,a.benchmark_repeat)>0, 'Positive benchmark settings required')
    src=Path(a.step04d_dir); out=Path(a.out_dir)
    require(src.resolve()!=out.resolve() and not out.resolve().is_relative_to(src.resolve()), 'Separate 04e output directory required')
    r=read(src/'04d_report.json'); bdir=Path(r['config']['step04b_dir']); cdir=Path(r['config']['step04c_dir'])
    for upstream in (bdir,cdir):
        require(out.resolve()!=upstream.resolve() and not out.resolve().is_relative_to(upstream.resolve()), 'Do not overwrite upstream artifacts')
    out.mkdir(parents=True,exist_ok=True); marker=out/'selection.json'; marker.unlink(missing_ok=True)
    report=dict(status='RUNNING',config=vars(a)); e.dump(out/'04e_report.json',report)
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        b=read(bdir/'04b_report.json'); c=read(cdir/'04c_report.json')
        for u,expected in ((b,'INTEGER_REQUANT_PASS'),(c,'INTEGER_CONV_UNIT_PASS'),(r,'LOWERING_INTEGRATION_PASS')):
            require(u['status']==expected and u['exact'], f'Upstream not accepted: {expected}')
            require((u['sha256'],u['target'],u['gpu'],u['tvm'])==(sha,str(target),dev.device_name,tvm.__version__), 'Upstream identity mismatch')
        require(e.sha_file(bdir/'04b_report.json')==r['source_04b_sha256']==c['source_04b_sha256'], '04b provenance mismatch')
        require(e.sha_file(cdir/'04c_report.json')==r['source_04c_sha256'], '04c provenance mismatch')
        adir=Path(b['config']['step04a_dir']); ar=read(adir/'04a_report.json')
        require(ar['status']=='INTEGER_RESIZE_PASS_WIDE_REVIEW' and e.sha_file(adir/'04a_report.json')==b['source_04a_sha256'], '04a provenance mismatch')
        require(r['strict_device_tir'] and r['same_relay_ir'] and b['strict_device_tir'], 'Missing strict integer/Relay validation')
        require(r['images']==200 and r['conv_sites']==63 and r['unique_geometries']==44 and r['conv_macs']==3331532800, '04d workload mismatch')
        require(all(r['config'][k]==getattr(a,k) for k in ('names','conf','nms_iou','max_det','max_map_drop','device_id','images','labels','seed','limit','threads')), 'Evaluation protocol mismatch')
        inventory=read(src/'conv_inventory.json')
        require(inventory==c['inventory']==read(cdir/'conv_inventory.json'), 'Conv inventory mismatch')
        cov=d4.json_value(d4.coverage(read(src/'conv_strategy_records.json'),inventory))
        require(cov==r['conv_strategy_coverage'] and cov['complete'], 'Custom convolution coverage mismatch')
        records=read(src/'intrinsic_lowering_records.json')
        counts=dict(Counter(x['op']+':'+x['status'] for x in records))
        require(counts==r['intrinsic_records_summary']=={'tir.q_multiply_shift:REPLACED':6,'tir.q_multiply_shift_per_axis:REPLACED':57}, 'Intrinsic replacement mismatch')
        require(r['custom_resize_shapes']==ar['custom_strategy_shapes'], 'Resize coverage mismatch')
        source=src/'integrated'; base_dir=bdir/'integer_requant'
        verify_hashes(source,r['build']['artifact_hashes']); verify_hashes(source,r['extra_artifact_hashes'])
        verify_hashes(src,r['evaluation_hashes']); verify_hashes(base_dir,b['build']['artifact_hashes'])
        require(r['evaluation_hashes']['baseline_detections.json']==r['evaluation_hashes']['integrated_detections.json'], 'Detections are not identical')
        require(r['results']['integrated']['task_status']=='WITHIN_TOLERANCE' and all(t['exact_pct']==100 and t['max_lsb']==0 for t in r['results']['integrated']['tensor_vs_baseline']), '04d accuracy not accepted')
        require(r['results']['integrated']['accuracy']==r['results']['baseline']['accuracy'], '04d accuracy mismatch')
        paths=(src/'image_manifest.txt').read_text().splitlines()
        require(paths==Path(a.manifest).read_text().splitlines() and len(paths)==len(set(paths))==200, 'Image manifest mismatch')
        require(read(src/'ground_truth.json')['images'] and len(read(src/'ground_truth.json')['images'])==200, 'Ground truth image count mismatch')
        for rel in paths:
            image=Path(a.images)/rel; label=Path(a.labels)/Path(rel).with_suffix('.txt')
            require(image.resolve().is_relative_to(Path(a.images).resolve()) and label.resolve().is_relative_to(Path(a.labels).resolve()) and image.is_file() and label.is_file(), f'Missing/invalid dataset path: {rel}')
        # Serialization may differ even when IR is structurally equivalent.
        m1=tvm.ir.load_json((base_dir/'input_relay.json').read_text()); m2=tvm.ir.load_json((source/'input_relay.json').read_text())
        require(tvm.ir.structural_equal(relay.transform.InferType()(m1),relay.transform.InferType()(m2)), 'Relay differs from 04b')
        require((base_dir/'input_relay.params').read_bytes()==(source/'input_relay.params').read_bytes(), 'Relay params changed')
        base=e.load_artifact(base_dir,dev,b['build']['artifact_hashes']); original=e.load_artifact(source,dev,r['build']['artifact_hashes'])
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_reports={f'04{k}':e.sha_file(path/f'04{k}_report.json') for k,path in [('a',adir),('b',bdir),('c',cdir),('d',src)]},
                      conv_sites=63,unique_geometries=44,conv_macs=r['conv_macs'],conv_ops=r['conv_ops'],coverage=cov,results=r['results'],images=200,
                      evaluation_source='Reused 04d evaluation of the exact hashed binary; no second 200-image mAP evaluation',evaluation_hashes=r['evaluation_hashes'])
        print('PROVENANCE_PASS',report['source_reports'],flush=True)
        with tempfile.TemporaryDirectory(prefix='04e_stage_',dir=out) as tmp:
            pack=Path(tmp)/'integrated'; shutil.copytree(source,pack)
            verify_hashes(pack,r['build']['artifact_hashes']); verify_hashes(pack,r['extra_artifact_hashes'])
            report['recomputed_device_audit']=strict_audit(pack,r)
            copied=e.load_artifact(pack,dev,r['build']['artifact_hashes'])
            x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
            rng=np.random.default_rng(a.seed); cv2.setNumThreads(1)
            real=[]
            for i in (0,99,199):
                im=cv2.imread(str(Path(a.images)/paths[i])); require(im is not None,'Unreadable image')
                z,_=e.prepare_x(im,inp); real.append((paths[i],z))
            tests=[('real_zero',x),('integer_zero',np.zeros_like(x)),('random_int8',rng.integers(-128,128,size=x.shape,dtype=np.int8))]+real
            report['reload_checks']=compare({'baseline':base,'source_04d':original,'copied_04e':copied},tests,dev,meta)
            # Timing uses exactly the same fixed real input for both variants.
            bench=benchmark_sync({'baseline':base,'integrated':copied},real[0][1],dev,a.warmup,a.benchmark_number,a.benchmark_repeat)
            report['benchmark']=dict(method='per-invocation synchronized wall time, fixed real tensor, interleaved, no transfers or decode',image=real[0][0],warmup=a.warmup,number=a.benchmark_number,repeat=a.benchmark_repeat,results=bench,speedup=bench['baseline']['median_ms']/bench['integrated']['median_ms'],real_04d_speedup=r['results']['baseline']['run_median_ms']/r['results']['integrated']['run_median_ms'])
            print('BENCHMARK', {k:{n:v for n,v in s.items() if n not in ('samples_ms','repeat_median_ms')} for k,s in bench.items()},'speedup=',report['benchmark']['speedup'],flush=True)
            # Preserve unscheduled inputs, not the already scheduled whole-network TIR.
            inputs=Path(tmp)/'scheduling_inputs'; inputs.mkdir()
            shutil.copy2(src/'conv_inventory.json',inputs/'conv_inventory.json')
            for k in c['kernels']:
                gid=k['geometry']; folder=cdir/'kernels'/f'geometry_{gid:02d}'; dest=inputs/f'geometry_{gid:02d}'; dest.mkdir()
                spec=read(folder/'spec.json'); row=inventory[k['sites'][0]]
                require(c4.key(spec)==c4.key(row),f'Geometry mismatch: {gid}')
                for name in ('spec.json','unscheduled.json','unscheduled.tir','scheduled.json','scheduled.tir','device_LowerIntrin.json','device_LowerIntrin.tir','dtype_audit.json'):
                    shutil.copy2(folder/name,dest/name)
                # Validate that saved block IR is readable by current TVM.
                tvm.ir.load_json((dest/'unscheduled.json').read_text())
            require(len(list(inputs.glob('geometry_*')))==44,'Missing scheduling inputs')
            # Preserve evaluation evidence and compiler sources as a separate bundle.
            evidence=Path(tmp)/'evidence'; evidence.mkdir()
            for k,path in [('a',adir),('b',bdir),('c',cdir),('d',src)]: shutil.copy2(path/f'04{k}_report.json',evidence)
            for name in r['evaluation_hashes']: shutil.copy2(src/name,evidence/name)
            for name in ('conv_strategy_records.json','intrinsic_lowering_records.json'): shutil.copy2(src/name,evidence/name)
            verify_hashes(evidence,r['evaluation_hashes'])
            sources=Path(tmp)/'compiler_sources'; sources.mkdir()
            for name in ('02h_verify_real_images.py','03a_graph_passes.py','03d_operator_fusion.py','03e_silu_lut.py','04a_integer_resize_lowering.py','04b_integer_requant_lowering.py','04c_integer_conv_lowering.py','04d_lowering_integration.py','04e_lowering_validation.py'):
                shutil.copy2(Path(__file__).with_name(name),sources/name)
            # Fresh manifest hashes all exported files, including snapshots not hashed in 04d.
            final=out/'selected'; final.mkdir(exist_ok=True)
            for name in ('integrated','scheduling_inputs','evidence','compiler_sources'):
                dest=final/name
                if dest.exists(): shutil.rmtree(dest)
                shutil.move(str(Path(tmp)/name),str(dest))
            hashes=tree_hashes(final); verify_hashes(final,hashes); e.dump(out/'bundle_hashes.json',hashes)
            dest=final/'integrated'; verify_hashes(dest,r['build']['artifact_hashes'])
            # Reload from final location as well, not only staging.
            final_model=e.load_artifact(dest,dev,r['build']['artifact_hashes'])
            report['final_location_check']=compare({'baseline':copied,'final':final_model},[real[0]],dev,meta)
        selection=dict(status='LOWERING_FINAL_PASS',selected='integrated',artifact_dir=str(dest),relay_json=str(dest/'input_relay.json'),relay_params=str(dest/'input_relay.params'),scheduling_inputs=str(final/'scheduling_inputs'),bundle_hashes=str(out/'bundle_hashes.json'),evidence=str(final/'evidence'),sha256=sha,target=str(target),integer_status='INTEGER_DEVICE_TIR',strict_width_status='NO_INT16_INT64_NODES_DETECTED',graph_interface_status='INT8_INT32_GRAPH',note='04d binary unchanged; use unscheduled isolated Conv TensorIR or pre-target Relay for new schedules. 04d lowered whole-model TIR is already scheduled.')
        report.update(status='LOWERING_FINAL_PASS',exact=True,strict_device_tir=True,selection=selection,build=r['build'],bundle_file_count=len(hashes),next='05a: profile and characterize baseline; optimize schedules with per-kernel correctness gates')
        e.dump(out/'04e_report.json',report); e.dump(marker,selection)
        print('FINAL LOWERING_FINAL_PASS exact=True strict=True geometries=44 images=200 (reused 04d evaluation)',flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(out/'04e_report.json',report); marker.unlink(missing_ok=True); raise


if __name__=='__main__': main()
