#!/usr/bin/env python3
"""03f: 200-image validation of the exact artifacts built and tested by 03e.
Compares native TVM CUDA, SiLU LUT CUDA, and original TFLite CPU numerics.
Selects a graph by task quality and integer coverage; does not recompile.
"""
import argparse
import json
import shutil
from pathlib import Path
import importlib.util
import numpy as np
import tvm

spec=importlib.util.spec_from_file_location('silu03e',Path(__file__).with_name('03e_silu_lut.py'))
e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)


def choose(results,builds,bench):
    eligible=[v for v in ('baseline','silu_lut') if results[v]['task_status']=='WITHIN_TOLERANCE']
    if not eligible:
        return None,'TASK_REVIEW','Neither artifact meets task tolerance.'
    if 'silu_lut' in eligible:
        b=builds['silu_lut']; audit=b['device_audit']
        if not b['relay_fp32_ops'] and audit.get('graph_interface_status')=='INT8_INT32_GRAPH':
            strict=(audit['status']=='INTEGER_DEVICE_TIR' and audit.get('strict_width_status')=='NO_INT16_INT64_NODES_DETECTED')
            return 'silu_lut',('GRAPH_PILOT_VALIDATED_STRICT_TIR' if strict else 'GRAPH_PILOT_VALIDATED_KERNEL_REVIEW'), 'Prefer accuracy-accepted integer graph. Internal FP32/wide arithmetic is permitted provisionally and audited separately; strict hardware compliance is deferred.'
    v=min(eligible,key=lambda v:bench[v]['median_ms'])
    return v,'GRAPH_PILOT_VALIDATED_FALLBACK','Select accuracy-accepted fallback; integer graph requirement remains open.'


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.set_defaults(limit=200,benchmark_repeat=7)
    p.add_argument('--step03e-dir',required=True)
    p.add_argument('--expected-images',type=int,default=200)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    assert a.limit==200 and a.expected_images==200 and a.manifest,'03f uses the same 200-image manifest'
    assert a.expected_images>0 and a.threads>0
    out=Path(a.out_dir); src=Path(a.step03e_dir)
    assert out.resolve()!=src.resolve() and not out.resolve().is_relative_to(src.resolve()),'Use a separate final output directory'
    out.mkdir(parents=True,exist_ok=True)
    # Remove only the selection marker from an earlier run, never silently
    # leave a previous successful decision visible during a new validation.
    marker=out/'selection.json'
    if marker.exists(): marker.unlink()
    front,sha,inp,meta,target,dev=e.context(a)
    r=json.loads((src/'03e_report.json').read_text())
    assert r['status'] in ('LUT_PILOT_PASS','LUT_PILOT_REVIEW'),f'03e did not finish: {r["status"]}'
    assert r['sha256']==sha and r['tvm']==tvm.__version__ and r['target']==str(target) and r['gpu']==dev.device_name,'03e artifact provenance mismatch'
    assert all(r['config'][k]==getattr(a,k) for k in ('names','conf','nms_iou','max_det','max_map_drop','device_id','images','labels','seed','limit')),'Evaluation protocol differs from 03e'
    assert r['lut']['replaced']==57
    builds=r['builds']; models={v:e.load_artifact(src/v,dev,builds[v]['artifact_hashes']) for v in ('baseline','silu_lut')}
    report=dict(status='RUNNING',config=vars(a),sha256=sha,tvm=tvm.__version__,target=str(target),gpu=dev.device_name,
                source_03e_report_sha256=e.sha_file(src/'03e_report.json'),builds=builds)
    e.dump(out/'03f_report.json',report)
    x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
    for m in models.values(): e.run(m,x,dev,meta)
    bench=e.benchmark(models,x,dev,a); report['benchmark']=bench
    print('INTERLEAVED_BENCH',json.dumps(bench),flush=True)
    # 03e evaluated the reloaded binaries on these exact 200 images, including TFLite.
    # Do not duplicate expensive detection evaluation; verify artifact and evaluation files,
    # check the manifest and execute the reloaded selected copy again below.
    assert r['images']==200
    assert Path(a.manifest).read_text().splitlines()==(src/'image_manifest.txt').read_text().splitlines()
    for name,sha_expected in r['evaluation_hashes'].items():
        assert e.sha_file(src/name)==sha_expected, f'Evaluation changed: {name}'
    shutil.copy2(src/'image_manifest.txt',out/'image_manifest.txt')
    results,n=r['results'],r['images']
    report.update(results=results,images=n,workload=r['workload'],evaluation_hashes=r['evaluation_hashes'],evaluation_source='03e same saved binaries, same 200 images; 03f verifies hashes and reload smoke; no repeat mAP run')
    selected,status,reason=choose(results,builds,bench)
    report.update(status=status,selected=selected,selection_reason=reason,
                  lut_vs_native_fixed_speedup=bench['baseline']['median_ms']/bench['silu_lut']['median_ms'],
                  lut_vs_native_real_speedup=results['baseline']['run_median_ms']/results['silu_lut']['run_median_ms'])
    if selected:
        dest=out/'selected'
        # New folder per selected variant; prevent stale CUDA/TIR files from
        # a different choice from mixing with this export.
        dest.mkdir(exist_ok=True)
        dest=dest/selected
        if dest.exists(): shutil.rmtree(dest)
        dest.mkdir()
        origin=src/selected
        for name in ('input_relay.json','input_relay.params','input_relay.txt','input_relay.stats.json','model.so','model.params','graph.json','artifact_hashes.json','build_summary.json','device_dtype_audit.json','build_pass_trace.json'):
            shutil.copy2(origin/name,dest/name)
        shutil.copytree(origin/'lowered',dest/'lowered')
        # Verify the exported artifact again, and smoke-test the new copy.
        checked=e.load_artifact(dest,dev,builds[selected]['artifact_hashes'])
        for z in (x,np.zeros_like(x),np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8)):
            old,_=e.run(models[selected],z,dev,meta); new,_=e.run(checked,z,dev,meta)
            assert all(np.array_equal(u,v) for u,v in zip(old,new))
        selection=dict(selected=selected,status=status,reason=reason,artifact_dir=str(dest),sha256=sha,
                       target=str(target),relay_json=str(dest/'input_relay.json'),relay_params=str(dest/'input_relay.params'),
                       integer_status=builds[selected]['device_audit']['status'],
                       strict_width_status=builds[selected]['device_audit'].get('strict_width_status','UNKNOWN'),
                       graph_interface_status=builds[selected]['device_audit'].get('graph_interface_status','UNKNOWN'),
                       note='Use the selected pre-target Relay IR and params as input to later compiler experiments. Exported TIR is already lowered/scheduled by TVM; it is not an unscheduled TensorIR design.')
        e.dump(marker,selection)
        report['selection']=selection
    e.dump(out/'03f_report.json',report)
    print('FINAL_GRAPH',json.dumps(dict(status=status,selected=selected,reason=reason,images=n,
              fixed_speedup=report['lut_vs_native_fixed_speedup'],real_speedup=report['lut_vs_native_real_speedup'])),flush=True)
    if selected is None: raise SystemExit(2)


if __name__=='__main__': main()
