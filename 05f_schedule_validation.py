#!/usr/bin/env python3
"""05f: independent validation and packaging of the selected 05e binary.
No model rebuild, no new schedule search. Re-audit saved device TIR, rerun
200 images with TFLite, benchmark four GPU binaries, seal a portable evidence
bundle. Earlier experimental rejections remain documented, never relabeled.
"""
import argparse
from collections import Counter
import gc
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import traceback

import cv2
import numpy as np
import tvm
from tvm import relay, tir

v4 = importlib.import_module('04e_lowering_validation')
d4, c4, e = v4.d4, v4.c4, v4.e
read, require, verify_hashes, tree_hashes = v4.read, v4.require, v4.verify_hashes, v4.tree_hashes


def audit_device(folder, build, old):
    """Repeat static all-device audit without modifying hashed input files."""
    lower = read(folder / 'lowered/lowering_report.json')
    rows = [r for r in lower['tir_snapshots'] if r['pass_name'].split('.')[-1] == 'LowerIntrin']
    require(bool(rows), 'Missing LowerIntrin')
    path = (folder / 'lowered' / rows[-1]['file']).with_suffix('.json')
    module = tvm.ir.load_json(path.read_text())
    funcs, symbols = {}, []
    for g, f in module.functions.items():
        if not isinstance(f, tir.PrimFunc):
            continue
        attrs = f.attrs
        target = attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
        sym = str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
        if (target is not None and target.kind.name == 'cuda') or (target is None and '_kernel' in sym):
            funcs[g] = f
            symbols.append(sym)
    require(bool(funcs), 'Missing CUDA functions')
    audit = c4.inspect_device(tvm.IRModule(funcs))
    actual = read(folder / 'device_dtype_audit.json')
    summary = build['device_audit']
    require(sorted(symbols) == sorted(f['symbol'] for f in actual['functions']) == old['symbols'], 'Device symbol mismatch')
    require(len(symbols) == len(set(symbols)) == audit['primfuncs'] == summary['device_primfuncs'] == summary['cuda_kernel_definitions'], 'Device count mismatch')
    require(sum(z['global_kernel_definitions'] for z in lower['cuda_sources']) == len(symbols), 'CUDA source count mismatch')
    for k in ('expression_dtypes', 'buffer_dtype_mentions', 'unexpected_dtypes', 'primfuncs'):
        require(audit[k] == old[k], f'Independent TIR audit differs: {k}')
    require(not audit['unexpected_dtypes'], 'Unexpected device dtype')
    for k, value in [('status','INTEGER_DEVICE_TIR'), ('strict_width_status','NO_INT16_INT64_NODES_DETECTED'), ('graph_interface_status','INT8_INT32_GRAPH')]:
        require(actual[k] == summary[k] == value, f'Incorrect device audit {k}')
    graph = read(folder / 'graph.json')
    names = {n['attrs']['func_name'] for n in graph['nodes'] if n['op']=='tvm_op' and n['attrs']['func_name']!='__nop'}
    covered = {n for n in names if any(s==n or s.startswith(n+'_kernel') for s in symbols)}
    require(covered==names and len(names)==summary['expected_graph_functions']==summary['covered_graph_functions'], 'Graph/device mapping incomplete')
    require(all(any(s==n or s.startswith(n+'_kernel') for n in names) for s in symbols), 'Unmapped device symbol')
    require(dict(Counter(graph['attrs']['dltype'][1]))==summary['graph_tensor_dtypes'] and set(graph['attrs']['dltype'][1])=={'int8','int32'}, 'Graph dtype mismatch')
    require(set(graph['attrs']['device_index'][1])=={2}, 'Unexpected graph device')
    return dict(audit, symbols=sorted(symbols), covered_graph_functions=len(covered), snapshot_sha256=e.sha_file(path),
                scope='Static LowerIntrin audit; UINT32 bit words/bool/handles allowed; not machine-code proof')


def validate_selection(r, s, rows):
    require(r['status']=='SCHEDULE_SEARCH_PASS' and r['exact'] and r['strict_device_tir'] and r['images']==200, '05e not fully accepted')
    require(r['selection']==s and s['exact'] and s['images']==200, 'Selection differs from report')
    name=s['name']; info=r['variants'][name]
    require(s['folder']==info['folder'] and s['build']==info['build'] and s['extra_artifact_hashes']==info.get('extra_artifact_hashes',{}), 'Artifact identity mismatch')
    require(s['policy']==r['policies'][name] and set(s['policy'])=={str(i) for i in range(44)}, 'Policy mismatch')
    require(name=='mixed' and s['policy']==r['mixed_policy'], 'Expected selected mixed policy from this run')
    require(info['status']=='SMOKE_PASS' and info['coverage']['complete'], 'Missing selected build coverage')
    require(not r['build_rejections'] and not r['profile_errors'] and not r['final_parity_rejections'], 'Unexpected 05e rejection')
    require(len(rows)==44 and {str(x['geometry']):x['policy'] for x in rows}==s['policy'], 'Search policy rows mismatch')
    require(s['accuracy']==r['results'][name]['accuracy'], 'Accuracy mismatch')
    require(s['evaluation_hashes'][f'{name}_detections.json']==s['evaluation_hashes']['baseline_detections.json'], 'Prior detections differ')
    return info


def main():
    ap=argparse.ArgumentParser(description=__doc__); e.common_args(ap)
    ap.add_argument('--step05e-dir',required=True)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--skip-04b-benchmark',action='store_true',help='Skip only the old GPU reference timing, not validation')
    ap.set_defaults(warmup=10,benchmark_number=10,benchmark_repeat=7)
    a=ap.parse_args(); a.expected_images=200
    require(a.limit==200 and a.manifest and min(a.warmup,a.benchmark_number,a.benchmark_repeat)>0,'Use original 200-image protocol')
    src=Path(a.step05e_dir).resolve(); out=Path(a.out_dir).resolve()
    r=read(src/'05e_report.json'); s=read(src/'selection.json')
    cfg=r['config']; dirs={k:Path(cfg[f'step{k}_dir']).resolve() for k in ('04e','05c','05d1','05d2')}
    for p in [src,*dirs.values()]:
        require(not out.is_relative_to(p) and not p.is_relative_to(out),'Output must be separate from upstream')
    out.mkdir(parents=True,exist_ok=True); marker=out/'selection.json'; marker.unlink(missing_ok=True)
    rp=out/'05f_report.json'; report=dict(status='RUNNING',config=vars(a)); e.dump(rp,report)
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        require((r['sha256'],r['target'],r['gpu'],r['tvm'])==(sha,str(target),dev.device_name,tvm.__version__),'Model/device/TVM mismatch')
        for k in ('names','conf','nms_iou','max_det','max_map_drop','seed','limit','threads','device_id'):
            require(getattr(a,k)==cfg[k],f'Protocol mismatch {k}')
        require(e.sha_file(src/'selection.json')==r['selection_sha256'],'Selection hash mismatch')
        info=validate_selection(r,s,read(src/'geometry_policy_search.json'))
        upstream={k:read(p/f'{k}_report.json') for k,p in dirs.items()}
        for k,p in dirs.items():
            require(e.sha_file(p/f'{k}_report.json')==r[f'source_{k}_sha256'],f'{k} report hash mismatch')
            require(all(upstream[k][z]==r[z] for z in ('sha256','target','gpu','tvm')),f'{k} identity mismatch')
        b4e=upstream['04e']; rc=upstream['05c']; rd1=upstream['05d1']; rd2=upstream['05d2']
        require(b4e['status']=='LOWERING_FINAL_PASS' and b4e['exact'] and b4e['strict_device_tir'],'04e incomplete')
        require(rd2['status']=='FUSION_PILOT_PASS' and rd2['exact'] and rd2['strict_device_tir'],'05d2 incomplete')
        require(rc['candidate_coverage']['failed']==r['waived_05c_rejection'] and len(r['waived_05c_rejection'])==1,'05c exception mismatch')
        require(rd1['tensorize_api_pass']==0 and rd1['explicit_dp4a_pass']==28 and len(r['waived_05d1_rejections'])==11,'05d1 exception mismatch')
        adir=Path(rc['config']['step05a_dir']); bdir=Path(rc['config']['step05b_dir'])
        for k,p in [('05a',adir),('05b',bdir)]:
            require(e.sha_file(p/f'{k}_report.json')==rc[f'source_{k}_sha256'],f'{k} provenance mismatch')
        ra,rb=read(adir/'05a_report.json'),read(bdir/'05b_report.json')
        require(ra['status']=='SCHEDULE_AUDIT_PASS' and rb['status']=='LOOP_TRANSFORM_PASS' and rb['candidate_coverage']['complete'],'05a/05b incomplete')
        root=dirs['04e']/'selected'; bundle=read(dirs['04e']/'bundle_hashes.json')
        require(len(bundle)==b4e['bundle_file_count'] and e.sha_file(dirs['04e']/'bundle_hashes.json')==rc['bundle_manifest_sha256'],'04e bundle mismatch')
        verify_hashes(root,bundle)
        base=root/'integrated'; fusion=dirs['05d2']/'fused'; chosen=Path(s['folder']).resolve()
        require(chosen.is_relative_to(src),'Unexpected selected artifact location')
        for p, build, extra in [(base,b4e['build'],{}),(fusion,rd2['build'],rd2['extra_artifact_hashes']),(chosen,s['build'],s['extra_artifact_hashes'])]:
            verify_hashes(p,build['artifact_hashes']); verify_hashes(p,extra)
        verify_hashes(src,s['evaluation_hashes'])
        require(e.sha_file(a.manifest)==s['evaluation_hashes']['image_manifest.txt']==b4e['evaluation_hashes']['image_manifest.txt'],'Manifest changed')
        require(s['evaluation_hashes']['ground_truth.json']==b4e['evaluation_hashes']['ground_truth.json'],'Ground truth changed')
        paths=Path(a.manifest).read_text().splitlines(); require(len(paths)==len(set(paths))==200,'Invalid manifest')
        require(s['accuracy']==b4e['results']['integrated']['accuracy'],'Previous task parity mismatch')
        def load_ir(folder): return relay.transform.InferType()(tvm.ir.load_json((folder/'input_relay.json').read_text()))
        mod=load_ir(base); require(tvm.ir.structural_equal(mod,load_ir(chosen)) and tvm.ir.structural_equal(mod,load_ir(fusion)),'Relay/weights changed')
        require((base/'input_relay.params').read_bytes()==(chosen/'input_relay.params').read_bytes()==(fusion/'input_relay.params').read_bytes(),'Relay parameter bytes differ')
        inv=read(root/'scheduling_inputs/conv_inventory.json'); require(d4.json_value(d4.inventory_from(mod,target))==inv,'Conv inventory/weights changed')
        require(len(inv)==63 and sum(z['macs'] for z in inv)==3331532800,'Unexpected workload')
        c=read(root/'evidence/04c_report.json'); specs={str(k['geometry']):inv[k['sites'][0]] for k in c['kernels']}
        require(len(specs)==44,'Wrong geometry count')
        for gid,v in s['policy'].items():
            require(v['fuse'] and not v['dp4a'] and v['threads'] in (64,128) and v['lanes'] in (1,2,4) and specs[gid]['weight_shape'][3]%v['lanes']==0,f'Unexpected policy {gid}')
        records=read(chosen/'conv_strategy_records.json'); coverage=d4.json_value(d4.coverage(records,inv))
        require(coverage==info['coverage'] and coverage['complete'],'Recomputed coverage mismatch')
        require(all(z['applied_policy']==s['policy'][str(z['geometry'])] and z['fusion']=='LOCAL_CONV_EPILOGUE' for z in records['schedule']),'Applied policy mismatch')
        require(all(z['policy']==s['policy'][str(z['geometry'])] for z in records['compute']+records['dispatch']),'Compute policy mismatch')
        intrinsic=Counter(z['op']+':'+z['status'] for z in read(chosen/'intrinsic_lowering_records.json'))
        # Unrolling can duplicate intrinsic sites before LowerIntrin. Do not
        # require the 04b count of 63 after changing the schedule.
        require(set(intrinsic)=={'tir.q_multiply_shift:REPLACED','tir.q_multiply_shift_per_axis:REPLACED'} and all(v>0 for v in intrinsic.values()),'Requantization lowering not fully replaced')
        audit=audit_device(chosen,s['build'],info['all_device_audit']); require(audit['primfuncs']==120,'Expected 120 device functions')
        require(s['build']['relay_calls']==676 and s['build']['groups']==153 and s['build']['compiled_parameter_bytes']==1908388,'Graph invariant changed')
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_05e_sha256=e.sha_file(src/'05e_report.json'),source_selection_sha256=r['selection_sha256'],source_reports={k:e.sha_file(p/f'{k}_report.json') for k,p in {**dirs,'05a':adir,'05b':bdir}.items()},coverage=coverage,intrinsic_records_summary=dict(intrinsic),recomputed_device_audit=audit,waived_05c_rejection=r['waived_05c_rejection'],waived_05d1_rejections=r['waived_05d1_rejections'],conv_sites=63,geometries=44,conv_macs=3331532800,policy_counts={f'{t}threads_{l}lanes':n for (t,l),n in Counter((v['threads'],v['lanes']) for v in s['policy'].values()).items()},build=s['build'])
        print('PROVENANCE_AND_TIR_PASS',report['policy_counts'],flush=True)
        cv2.setNumThreads(1)
        real=[]
        for i in (0,99,199):
            im=cv2.imread(str(Path(a.images)/paths[i])); require(im is not None,f'Cannot read {paths[i]}'); x,_=e.prepare_x(im,inp); real.append((paths[i],x))
        zero=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8)
        tests=[('real_zero',zero),('integer_zero',np.zeros_like(zero)),('random_int8',np.random.default_rng(a.seed).integers(-128,128,size=zero.shape,dtype=np.int8))]+real
        require(b4e['benchmark']['image']==paths[0],'Fixed benchmark image changed')
        # Work in staging; only publish after all validation succeeds.
        with tempfile.TemporaryDirectory(prefix='.05f_',dir=out) as tmp:
            stage=Path(tmp)/'selected'; stage.mkdir(); dst=stage/'mixed'; shutil.copytree(chosen,dst)
            require(tree_hashes(dst)==tree_hashes(chosen),'Copy mismatch')
            verify_hashes(dst,s['build']['artifact_hashes']); verify_hashes(dst,s['extra_artifact_hashes'])
            require(audit_device(dst,s['build'],info['all_device_audit'])==audit,'Copied TIR changed')
            models={'baseline':e.load_artifact(base,dev,b4e['build']['artifact_hashes']),'fusion':e.load_artifact(fusion,dev,rd2['build']['artifact_hashes']),'mixed':e.load_artifact(dst,dev,s['build']['artifact_hashes'])}
            original=e.load_artifact(chosen,dev,s['build']['artifact_hashes'])
            report['reload_checks']=v4.compare({**models,'source_mixed':original},tests,dev,meta); del original; gc.collect()
            bench_models=dict(models)
            if not a.skip_04b_benchmark:
                bp=root/'evidence/04b_report.json'; old=read(bp)
                require(e.sha_file(bp)==b4e['source_reports']['04b'] and old['status']=='INTEGER_REQUANT_PASS' and old['exact'] and old['strict_device_tir'],'04b provenance mismatch')
                olddir=Path(old['config']['out_dir'])/'integer_requant'; verify_hashes(olddir,old['build']['artifact_hashes'])
                oldrt=e.load_artifact(olddir,dev,old['build']['artifact_hashes'])
                v4.compare({'baseline':models['baseline'],'04b':oldrt},tests,dev,meta)
                bench_models={'04b':oldrt,**models}
            bench=v4.benchmark_sync(bench_models,real[0][1],dev,a.warmup,a.benchmark_number,a.benchmark_repeat)
            speed={k:float(v['median_ms']/bench['mixed']['median_ms']) for k,v in bench.items() if k!='mixed'}
            report['benchmark']=dict(image=paths[0],results=bench,speedup_vs_mixed=speed,method='Fixed input, synchronized invocation, alternating order; excludes transfers/pre/postprocess')
            print('BENCHMARK_MEDIANS_MS',{k:v['median_ms'] for k,v in bench.items()},'speedup',speed,flush=True)
            del bench_models
            if not a.skip_04b_benchmark: del oldrt
            gc.collect()
            ev=stage/'evaluation'; ev.mkdir()
            results,count=e.evaluate(models,inp,meta,dev,a,ev,tflite=True)
            require(count==200,'Wrong evaluation count')
            require(e.sha_file(ev/'ground_truth.json')==s['evaluation_hashes']['ground_truth.json'] and e.sha_file(ev/'image_manifest.txt')==s['evaluation_hashes']['image_manifest.txt'],'Evaluation dataset changed')
            for k in ('baseline','fusion','mixed'):
                require(all(z['max_lsb']==0 and z['exact_pct']==100 for z in results[k]['tensor_vs_baseline']),f'Raw output mismatch {k}')
                require(results[k]['accuracy']==s['accuracy'] and results[k]['task_status']=='WITHIN_TOLERANCE',f'Task parity/tolerance failed {k}')
                require(e.sha_file(ev/f'{k}_detections.json')==s['evaluation_hashes']['baseline_detections.json'],f'Detection mismatch {k}')
            report.update(results=results,images=count,exact=True,strict_device_tir=True,evaluation_hashes=tree_hashes(ev))
            # Preserve prior reports and the tested selection; no claim these source
            # snapshots are cryptographic evidence of the historical source code.
            evidence=stage/'evidence'; evidence.mkdir()
            for k,p in {**dirs,'05a':adir,'05b':bdir,'05e':src}.items(): shutil.copy2(p/f'{k}_report.json',evidence)
            shutil.copy2(src/'selection.json',evidence/'05e_selection.json')
            for n in ('geometry_policy_search.json','geometry_policy_search.csv'): shutil.copy2(src/n,evidence/n)
            shutil.copy2(root/'scheduling_inputs/conv_inventory.json',evidence/'conv_inventory.json')
            shutil.copy2(root/'evidence/04b_report.json',evidence/'04b_report.json')
            shutil.copy2(Path(a.frontend_dir)/'02_import_report.json',evidence/'02_import_report.json')
            e.dump(stage/'schedule_policy.json',s['policy']); e.dump(evidence/'recomputed_device_audit.json',audit)
            sources=stage/'compiler_sources'; sources.mkdir()
            for n in ('02h_verify_real_images.py','03a_graph_passes.py','03d_operator_fusion.py','03e_silu_lut.py','04a_integer_resize_lowering.py','04b_integer_requant_lowering.py','04c_integer_conv_lowering.py','04d_lowering_integration.py','04e_lowering_validation.py','05a_schedule_audit.py','05b_loop_transform.py','05c_memory_optimization.py','05d1_tensorization.py','05d2_kernel_fusion.py','05e_schedule_search_integration.py','05f_schedule_validation.py'):
                shutil.copy2(Path(__file__).with_name(n),sources/n)
            final=out/'selected'
            if final.exists(): shutil.rmtree(final)
            shutil.move(str(stage),str(final)); final_model=e.load_artifact(final/'mixed',dev,s['build']['artifact_hashes'])
            report['final_location_check']=v4.compare({'baseline':models['baseline'],'final':final_model},[real[0]],dev,meta)
            hashes=tree_hashes(final); verify_hashes(final,hashes); e.dump(out/'bundle_hashes.json',hashes)
        selection=dict(status='SCHEDULE_FINAL_PASS',selected='mixed',artifact_dir=str(final/'mixed'),policy_json=str(final/'schedule_policy.json'),bundle_hashes=str(out/'bundle_hashes.json'),evidence=str(final/'evidence'),evaluation=str(final/'evaluation'),sha256=sha,target=str(target),build=s['build'],accuracy=results['mixed']['accuracy'],scope='Exact saved 05e binary; device TIR audit, not machine-code audit; no successful tensorize or MMA claim')
        report.update(status='SCHEDULE_FINAL_PASS',selection=selection,bundle_file_count=len(hashes),bundle_manifest_sha256=e.sha_file(out/'bundle_hashes.json'),next='06a code generation audit; 06b targeted instruction mapping and validation')
        e.dump(rp,report); e.dump(marker,selection)
        print('FINAL SCHEDULE_FINAL_PASS', 'exact=True strict=True images=200', 'files=',len(hashes),flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(rp,report); marker.unlink(missing_ok=True); raise


if __name__=='__main__':
    main()
