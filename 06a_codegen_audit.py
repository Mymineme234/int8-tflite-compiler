#!/usr/bin/env python3
"""06a: inspect the saved TVM CUDA payload, not a new model build.
Exact embedded cubin/PTX and offline reconstructions are kept separate.
Static instruction inventories are not dynamic profiles or semantic proofs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import traceback


def read(p): return json.loads(Path(p).read_text())
def dump(p, obj): Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def verify(root, hashes):
    root=Path(root).resolve()
    for n,h in hashes.items():
        p=(root/n).resolve()
        require(p.is_relative_to(root) and p.is_file() and sha(p)==h, f'Hash/path mismatch: {p}')
def tree(root): return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def tool(root, name):
    p=root/'bin'/name
    return str(p) if p.is_file() else shutil.which(name)


def run(cmd, log, timeout=300):
    cmd=[str(v) for v in cmd]; log=Path(log)
    try:
        p=subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        log.write_bytes(p.stdout); log.with_suffix(log.suffix+'.stderr').write_bytes(p.stderr)
        return dict(command=cmd,returncode=p.returncode,stdout=str(log),stderr=str(log.with_suffix(log.suffix+'.stderr')))
    except (OSError,subprocess.TimeoutExpired) as exc:
        log.write_text(str(exc)); return dict(command=cmd,returncode=None,error=str(exc))


def ptx_text(data):
    return bool(re.search(rb'(?m)^\s*\.version\s+\d',data) and re.search(rb'(?m)^\s*\.target\s+',data) and re.search(rb'\.entry\s+',data))


def ptx_inventory(text):
    # CUDA-generated PTX: strip comments, isolate each entry's braced body.
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
    rows={}
    for m in re.finditer(r'\.entry\s+([\w$\.]+)\s*\(',text):
        start=text.find('{',m.end()); require(start>=0,'PTX entry has no body')
        depth=1; end=start+1
        while end<len(text) and depth:
            depth+=(text[end]=='{')-(text[end]=='}'); end+=1
        require(depth==0,'Unbalanced PTX body')
        body=text[start+1:end-1]
        # Labels, braces, predicate guards and declarations are not instructions.
        ops=Counter(re.findall(r'(?m)^\s*(?:[\w$.]+:\s*)?(?:@!?%[\w$.]+\s+)?([A-Za-z][\w]*(?:\.[\w]+)*)\s*(?=[\s;])',body))
        # PTX directives start with a dot and are excluded by the regex.
        require(m[1] not in rows,'Duplicate PTX entry')
        rows[m[1]]=dict(ops)
    return rows


def sass_inventory(text):
    rows={}; current=None
    for line in text.splitlines():
        m=re.search(r'^\s*Function\s*:\s*(\S+)',line)
        if m:
            current=m[1]; require(current not in rows, f'Duplicate SASS symbol: {current}'); rows[current]=Counter(); continue
        m=re.match(r'^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?[\w]+\s+)?([A-Z][A-Z0-9_.]*)\s*(?=[\s;])',line)
        if m and current: rows[current][m[1]]+=1
    return {k:dict(v) for k,v in rows.items()}


def resources(text):
    rows={}; current=None
    for line in text.splitlines():
        m=re.match(r'\s*Function\s+([^:]+):\s*$',line)
        if m:
            current=m[1].strip(); require(current not in rows,'Duplicate resource symbol'); rows[current]={}; continue
        if re.match(r'\s*Common:',line): current=None
        if current:
            rows[current].update({k:int(v) for k,v in re.findall(r'([A-Z]+(?:\[\d+\])?):\s*(\d+)',line)})
    return rows


def ptx_flags(ops):
    # Only flag typed operations, not .reg declarations or untyped bit copies.
    result=Counter()
    for op,n in ops.items():
        parts=op.split('.'); base=parts[0]
        if base in ('dp4a','dp2a'): result['dot_integer']+=n
        if base in ('mma','wmma'):
            result['mma_any']+=n
            if 's8' in parts or 'u8' in parts: result['mma_int8']+=n
        if any(re.fullmatch(r'(?:f16x2|f16|f32|f64|bf16x2|bf16|tf32|e4m3|e5m2)',p) for p in parts) and base not in ('ld','st','mov','prefetch'):
            result['float_typed_operation']+=n
        if any(p in ('s64','u64','b64') for p in parts) or 'wide' in parts: result['wide_or_address_candidate']+=n
    return dict(result)


def sass_flags(ops):
    result=Counter()
    for op,n in ops.items():
        b=op.split('.')[0]
        if b.startswith('IDP'): result['integer_dot_candidate']+=n
        if b.startswith(('IMMA','BMMA')): result['integer_matrix_candidate']+=n
        if b.startswith(('HMMA','DMMA','FADD','FMUL','FFMA','FSET','FSEL','FMNMX','HADD','HMUL','HFMA','HSET','DADD','DMUL','DFMA','DSET','MUFU','F2F','F2I','I2F','F2FP','FRND','FLO')):
            # FLO is integer find-leading-one on NVIDIA; not floating point.
            if b!='FLO': result['float_opcode_candidate']+=n
        if '.WIDE' in op or '.64' in op or '.U64' in op or '.S64' in op: result['wide_or_address_candidate']+=n
        if b in ('LDL','STL'): result['local_load_store']+=n
        if b in ('LDG','STG'): result['global_load_store']+=n
        if b in ('LDS','STS','LDSM'): result['shared_load_store']+=n
        if b.startswith(('BAR','MEMBAR')): result['barrier_candidate']+=n
    return dict(result)


def write_csv(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def payload_format(data):
    # TVM's runtime format is a save selector, not a reliable byte format.
    if data.startswith(b'\x7fELF'):
        return 'cubin'
    if data.startswith(b'\x50\xed\x55\xba'):
        return 'fatbin'
    if data.startswith(b'\xb1\x43\x62\x46'):
        # Wrapper signature; keep the bytes intact and let cuobjdump validate.
        return 'fatbin_wrapper'
    if ptx_text(data):
        return 'ptx'
    return 'unknown'


def extract(mod, dest):
    # SaveToFile in TVM 0.19 requires the internal fmt_ label. The default
    # NVCC callback emits fatbin, but BuildCUDA can label it "cubin".
    # Never delete a successful extraction merely because it is not ELF.
    errors=[]
    for label in ('cubin','ptx','fatbin'):
        raw=dest/f'payload_saved_as_{label}.bin'
        try:
            mod.save(str(raw),label)
            data=raw.read_bytes()
            require(bool(data),'Empty saved payload')
        except Exception as exc:
            errors.append(dict(format=label,error=str(exc)[-1500:]))
            continue
        fmt=payload_format(data)
        suffix={'cubin':'cubin','fatbin':'fatbin','fatbin_wrapper':'bin','ptx':'ptx','unknown':'bin'}[fmt]
        p=dest/f'payload.{suffix}'
        # Rename only; never modify the bytes returned by TVM.
        raw.replace(p)
        meta=raw.with_suffix('.tvm_meta.json')
        if meta.is_file(): meta.replace(dest/'payload.tvm_meta.json')
        dump(dest/'extraction.json',dict(tvm_save_label=label,detected_format=fmt,
             header_hex=data[:32].hex(' '),bytes=len(data),sha256=sha(p),
             file=str(p),attempt_errors=errors,origin='EXACT_SAVED_CUDA_PAYLOAD'))
        print('EXTRACT',label,'->',fmt,'header=',data[:16].hex(' '),flush=True)
        # Unknown and wrapper bytes are preserved and passed to cuobjdump.
        # They earn no exact SASS credit unless architecture and symbols match.
        return p,fmt,errors
    try:
        text=mod.get_source('ptx'); data=text.encode()
        require(ptx_text(data),'get_source did not return PTX')
        p=dest/'payload.ptx'; p.write_bytes(data)
        dump(dest/'extraction.json',dict(tvm_save_label=None,detected_format='ptx',
             header_hex=data[:32].hex(' '),bytes=len(data),sha256=sha(p),
             file=str(p),attempt_errors=errors,origin='TVM_GET_SOURCE_PTX'))
        return p,'ptx',errors
    except Exception as exc:
        errors.append(dict(format='get_source_ptx',error=str(exc)[-1500:]))
    return None,None,errors


def inspect_binary(p, dest, tools, arch, origin):
    dest.mkdir(parents=True,exist_ok=True)
    info=dict(origin=origin,sha256=sha(p),file=str(p),commands=[])
    if payload_format(p.read_bytes())!='cubin':
        info['list_elf']=run([tools['cuobjdump'],'--list-elf',p],dest/'elf_list.txt')
    for opt,fn in [('--dump-sass','sass.txt'),('--dump-resource-usage','resources.txt'),('--dump-ptx','embedded_ptx.txt')]:
        # Select the actual architecture; do not combine images for different GPUs.
        info['commands'].append(run([tools['cuobjdump'],opt,'--gpu-architecture',arch,p],dest/fn))
    st=(dest/'sass.txt').read_text(errors='replace'); rt=(dest/'resources.txt').read_text(errors='replace')
    # With the project's single architecture, ambiguity is an error, not merged counts.
    archs=set(re.findall(r'(?:code for |arch\s*=\s*)(sm_\d+)',st))
    info['sass_architectures']=sorted(archs)
    info['parse_errors']=[]
    info['sass']={}; info['resources']={}; info['embedded_ptx']={}
    for i,key,parser,txt in [(0,'sass',sass_inventory,st),(1,'resources',resources,rt),(2,'embedded_ptx',ptx_inventory,(dest/'embedded_ptx.txt').read_text(errors='replace'))]:
        if info['commands'][i]['returncode']==0:
            try: info[key]=parser(txt)
            except Exception as exc: info['parse_errors'].append(dict(section=key,error=repr(exc)))
    info['architecture_match']=archs=={arch} and info['commands'][0]['returncode']==0 and bool(info['sass'])
    resource_archs=set(re.findall(r'(?:code for |arch\s*=\s*)(sm_\d+)',rt))
    info['resource_architectures']=sorted(resource_archs)
    if resource_archs and resource_archs!={arch}: info['resources']={}
    return info


def merge_unique(dest, src):
    require(not set(dest).intersection(src),'Duplicate function across payloads'); dest.update(src)


def audit_variant(name, folder, build, expected, dest, tools, arch, args, tvm):
    dest.mkdir(parents=True,exist_ok=True); verify(folder,build['artifact_hashes'])
    lib=tvm.runtime.load_module(str(folder/'model.so')); todo=[lib]; modules=[]; types=[]
    while todo:
        mod=todo.pop(); types.append(mod.type_key); todo.extend(mod.imported_modules)
        if mod.type_key=='cuda': modules.append(mod)
    info=dict(name=name,folder=str(folder),model_so_sha256=sha(folder/'model.so'),module_types=types,modules=[],expected_symbols=sorted(expected))
    exact_sass={}; exact_res={}; exact_ptx={}; offline_sass={}; offline_res={}; offline_ptx={}; errors=[]
    for i,mod in enumerate(modules):
        d=dest/f'module_{i:02d}'; d.mkdir(exist_ok=True)
        payload,fmt,attempts=extract(mod,d)
        rec=dict(format=fmt,extraction_attempt_errors=attempts); info['modules'].append(rec)
        if payload is None:
            errors.append(f'module {i}: no payload'); continue
        rec.update(payload=str(payload),sha256=sha(payload),bytes=payload.stat().st_size,extraction=read(d/'extraction.json'))
        print('PAYLOAD',name,i,fmt,payload.stat().st_size,flush=True)
        if fmt=='ptx':
            merge_unique(exact_ptx,ptx_inventory(payload.read_text()))
            # Offline ptxas, not the driver JIT image used by TVM.
            if tools['ptxas']:
                off=d/'offline_ptxas'; off.mkdir(exist_ok=True); cub=off/'reconstructed.cubin'
                rec['ptxas']=run([tools['ptxas'],'-arch='+arch,'-v',payload,'-o',cub],off/'ptxas.log')
                if rec['ptxas']['returncode']==0 and cub.exists():
                    b=inspect_binary(cub,off,tools,arch,'OFFLINE_FROM_EXACT_PTX'); rec['offline']=b
                    if b['architecture_match']: merge_unique(offline_sass,b['sass']); merge_unique(offline_res,b['resources'])
        else:
            b=inspect_binary(payload,d/'exact_binary',tools,arch,'EXACT_SAVED_CUDA_PAYLOAD'); rec['binary']=b
            if b['architecture_match']:
                merge_unique(exact_sass,b['sass']); merge_unique(exact_res,b['resources'])
            else: errors.append(f'module {i}: SASS/architecture not confirmed: {b["sass_architectures"]}; see command logs')
            if b['parse_errors']: errors.extend(f'module {i}: {x}' for x in b['parse_errors'])
            merge_unique(exact_ptx,b['embedded_ptx'])
    # CUDA C++ from build-time archive is never labeled embedded binary source.
    lower=read(folder/'lowered/lowering_report.json'); source_rows=[]
    for item in lower['cuda_sources']:
        if not item.get('cu'): continue
        p=(folder/'lowered'/item['cu']).resolve(); require(p.is_relative_to(folder.resolve()),'Invalid source path')
        if not p.is_file(): continue
        d=dest/f'archived_source_{item["index"]:02d}'; d.mkdir(exist_ok=True); cp=d/'source.cu'; shutil.copy2(p,cp)
        row=dict(file=str(cp),sha256=sha(cp),origin='ARCHIVED_BUILD_TIME_CUDA_SOURCE'); source_rows.append(row)
        if args.reconstruct_ptx and tools['nvcc'] and not exact_ptx:
            ptx=d/'reconstructed.ptx'
            row['nvcc']=run([tools['nvcc'],'--ptx','-arch='+arch,cp,'-o',ptx],d/'nvcc.log')
            if row['nvcc']['returncode']==0 and ptx.is_file() and ptx_text(ptx.read_bytes()): merge_unique(offline_ptx,ptx_inventory(ptx.read_text()))
    info['archived_sources']=source_rows
    # Only exact payload evidence can earn exact SASS coverage.
    rows=[]
    for sym in sorted(expected | set(exact_sass) | set(exact_ptx) | set(offline_sass) | set(offline_ptx)):
        sa=exact_sass.get(sym); pt=exact_ptx.get(sym); off=offline_sass.get(sym); op=offline_ptx.get(sym)
        rows.append(dict(symbol=sym,expected=sym in expected,exact_sass_static_count=sum(sa.values()) if sa is not None else None,exact_sass_flags=sass_flags(sa) if sa is not None else None,
                         exact_resources=exact_res.get(sym),exact_ptx_static_count=sum(pt.values()) if pt is not None else None,exact_ptx_flags=ptx_flags(pt) if pt is not None else None,
                         offline_sass_static_count=sum(off.values()) if off is not None else None,offline_sass_flags=sass_flags(off) if off is not None else None,offline_resources=offline_res.get(sym),
                         reconstructed_ptx_flags=ptx_flags(op) if op is not None else None))
    dump(dest/'instruction_histograms.json',dict(exact_sass=exact_sass,exact_ptx=exact_ptx,offline_sass=offline_sass,reconstructed_ptx=offline_ptx))
    dump(dest/'kernel_inventory.json',rows); write_csv(dest/'kernel_inventory.csv',rows)
    def coverage(d): return dict(count=len(d),missing=sorted(expected-set(d)),extra=sorted(set(d)-expected),complete=set(d)==expected)
    info['coverage']={k:coverage(v) for k,v in [('exact_sass',exact_sass),('exact_resources',exact_res),('exact_ptx',exact_ptx),('offline_sass',offline_sass),('offline_resources',offline_res),('reconstructed_ptx',offline_ptx)]}
    info['errors']=errors
    info['exact_sass_float_candidates']={s:sass_flags(v)['float_opcode_candidate'] for s,v in exact_sass.items() if sass_flags(v).get('float_opcode_candidate')}
    info['exact_ptx_float_candidates']={s:ptx_flags(v)['float_typed_operation'] for s,v in exact_ptx.items() if ptx_flags(v).get('float_typed_operation')}
    info['exact_instruction_evidence_complete']=not errors and all((s in exact_sass and sum(exact_sass[s].values())>0) or (s in exact_ptx and sum(exact_ptx[s].values())>0) for s in expected) and not ((set(exact_sass)|set(exact_ptx))-expected)
    info['exact_cubin_audit_complete']=not errors and info['coverage']['exact_sass']['complete'] and info['coverage']['exact_resources']['complete'] and all('REG' in r for r in exact_res.values()) and all(sum(v.values())>0 for v in exact_sass.values())
    info['float_opcode_status']='CANDIDATES_FOUND' if info['exact_sass_float_candidates'] or info['exact_ptx_float_candidates'] else ('NO_CANDIDATES_DETECTED' if info['exact_instruction_evidence_complete'] else 'INCOMPLETE_EVIDENCE')
    info['status']='EXACT_CUBIN_AUDIT' if info['exact_cubin_audit_complete'] else 'EXACT_PTX_OR_PARTIAL'
    # Histograms separately stored above; keep report compact.
    for rec in info['modules']:
        for k in ('binary','offline'):
            if k in rec:
                for field in ('sass','resources','embedded_ptx'): rec[k].pop(field,None)
    dump(dest/'audit.json',info)
    print('AUDIT',name,info['status'],{k:v['count'] for k,v in info['coverage'].items()},'float_candidates',len(info['exact_sass_float_candidates']),len(info['exact_ptx_float_candidates']),flush=True)
    return info,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True); ap.add_argument('--step05f-dir',required=True); ap.add_argument('--out-dir',required=True)
    ap.add_argument('--cuda-home',default='/usr/local/cuda-12.4'); ap.add_argument('--device-id',type=int,default=0)
    ap.add_argument('--reconstruct-ptx',action='store_true'); ap.add_argument('--include-04b',action='store_true')
    a=ap.parse_args(); src=Path(a.step05f_dir).resolve(); out=Path(a.out_dir).resolve()
    require(not out.is_relative_to(src) and not src.is_relative_to(out),'Separate output directory required')
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',revision='06a_v2_payload_format',config=vars(a)); rp=out/'06a_report.json'; dump(rp,report)
    try:
        import tvm
        v5=importlib.import_module('05f_schedule_validation'); v4=v5.v4
        r=read(src/'05f_report.json'); s=read(src/'selection.json'); root=src/'selected'; ev=root/'evidence'
        require(r['status']==s['status']=='SCHEDULE_FINAL_PASS' and r['selection']==s and r['exact'] and r['strict_device_tir'] and r['images']==200,'05f not validated')
        require(s['selected']=='mixed' and sha(a.model)==s['sha256']==r['sha256'],'Model identity mismatch')
        require(tvm.__version__==r['tvm'],'TVM version mismatch')
        dev=tvm.cuda(a.device_id); require(dev.exist and dev.device_name==r['gpu'],'GPU mismatch')
        arch=re.search(r'\bsm_\d+\b',r['target'])[0]; require(arch=='sm_'+dev.compute_version.replace('.',''),'GPU architecture mismatch')
        bundle=read(src/'bundle_hashes.json'); require(sha(src/'bundle_hashes.json')==r['bundle_manifest_sha256'] and len(bundle)==r['bundle_file_count'],'Bundle manifest mismatch')
        require(tree(root)==bundle,'05f bundle changed'); verify(root,bundle)
        for k,h in r['source_reports'].items(): require(sha(ev/f'{k}_report.json')==h,f'{k} evidence hash mismatch')
        require(sha(ev/'05e_report.json')==r['source_05e_sha256'] and sha(ev/'05e_selection.json')==r['source_selection_sha256'],'05e provenance mismatch')
        require(read(root/'schedule_policy.json')==read(ev/'05e_selection.json')['policy'],'Policy mismatch')
        mixed=root/'mixed'; verify(mixed,r['build']['artifact_hashes'])
        audit=v5.audit_device(mixed,r['build'],r['recomputed_device_audit']); require(audit==r['recomputed_device_audit'],'Independent TIR audit changed')
        old=read(ev/'04e_report.json'); fusion=read(ev/'05d2_report.json'); oldroot=Path(old['config']['out_dir']).resolve()/'selected'; fusiondir=Path(fusion['config']['out_dir']).resolve()/'fused'
        variants=[('04e',oldroot/'integrated',old['build'],old['recomputed_device_audit']['symbols']),('05d2',fusiondir,fusion['build'],fusion['all_device_audit']['symbols']),('mixed',mixed,r['build'],audit['symbols'])]
        if a.include_04b:
            b=read(ev/'04b_report.json'); require(sha(ev/'04b_report.json')==old['source_reports']['04b'],'04b provenance mismatch'); p=Path(b['config']['out_dir']).resolve()/'integer_requant'; verify(p,b['build']['artifact_hashes'])
            variants.insert(0,('04b',p,b['build'],[v['symbol'] for v in read(p/'device_dtype_audit.json')['functions']]))
        for _,p,_,_ in variants: require(not out.is_relative_to(p) and not p.is_relative_to(out),'Output overlaps artifact')
        tools={k:tool(Path(a.cuda_home),k) for k in ('cuobjdump','nvdisasm','ptxas','nvcc')}; require(tools['cuobjdump'],'cuobjdump not found')
        report.update(source_05f_sha256=sha(src/'05f_report.json'),source_selection_sha256=sha(src/'selection.json'),source_bundle_manifest_sha256=sha(src/'bundle_hashes.json'),sha256=r['sha256'],target=r['target'],gpu=r['gpu'],tvm=r['tvm'],arch=arch,tools=tools,variants={},strict_tir=True,benchmark_05f={k:v['median_ms'] for k,v in r['benchmark']['results'].items()},accuracy_05f=s['accuracy'])
        for k,p in tools.items():
            if p: run([p,'--version'],out/f'{k}_version.txt')
        # Confirm identity of archived sources for 04e (05f mixed already sealed).
        oldmanifest=Path(old['config']['out_dir'])/'bundle_hashes.json'
        require(sha(oldmanifest)==read(ev/'05c_report.json')['bundle_manifest_sha256'],'04e bundle manifest mismatch')
        require(tree(oldroot)==read(oldmanifest),'04e bundle changed'); verify(oldroot,read(oldmanifest))
        verify(fusiondir,fusion['extra_artifact_hashes'])
        allrows={}
        inventory=read(ev/'conv_inventory.json'); keys={}; site_gid={}
        for site in sorted(inventory,key=lambda x:x['index']):
            key=v5.c4.key(site); gid=keys.setdefault(key,len(keys)); site_gid[site['index']]=gid
        require(len(keys)==44 and len(site_gid)==63,'Invalid geometry inventory')
        p5=importlib.import_module('05a_schedule_audit')
        policy=read(root/'schedule_policy.json')
        print('PROVENANCE_PASS',arch,'variants',[x[0] for x in variants],flush=True)
        for name,p,build,symbols in variants:
            info,rows=audit_variant(name,p,build,set(symbols),out/name,tools,arch,a,tvm)
            # Map compiled weight hashes and actual input shapes, not kernel name suffixes.
            # Repeated graph invocations of one kernel are retained as distinct sites.
            try:
                _,nodes=p5.graph_inventory(p,[{'symbol':sym} for sym in symbols],inventory,site_gid)
                bysymbol=defaultdict(list)
                for node in nodes:
                    for sym in node['device_symbols']:
                        bysymbol[sym].append(node)
                mapped=[n['site'] for n in nodes if n['category']=='conv_group' and n['site'] is not None]
                info['geometry_mapping_complete']=sorted(mapped)==list(range(63))
                info['mapped_conv_sites']=len(mapped)
                for row in rows:
                    ns=bysymbol[row['symbol']]; row['graph_nodes']=[n['node_id'] for n in ns]
                    row['conv_sites']=sorted({n['site'] for n in ns if n['site'] is not None})
                    row['geometries']=sorted({n['geometry'] for n in ns if n['geometry'] is not None})
                    if name=='mixed': row['schedule_policies']={str(g):policy[str(g)] for g in row['geometries']}
                dump(out/name/'graph_mapping.json',nodes)
            except Exception as exc:
                info.update(geometry_mapping_complete=False,mapping_error=repr(exc))
            for row in rows:
                res=row['exact_resources'] or {}
                for field in ('REG','STACK','SHARED','LOCAL'): row[field.lower()]=res.get(field)
            regs=[x['reg'] for x in rows if x['reg'] is not None and x['expected']]
            info['register_summary']=dict(count=len(regs),min=min(regs),median=statistics.median(regs),max=max(regs)) if regs else None
            info['local_memory_kernels']=sum((x['local'] or 0)>0 for x in rows) if regs else None
            info['stack_kernels']=sum((x['stack'] or 0)>0 for x in rows) if regs else None
            info['static_sass_flag_counts']=dict(sum((Counter(x['exact_sass_flags'] or {}) for x in rows),Counter()))
            dump(out/name/'kernel_inventory.json',rows); write_csv(out/name/'kernel_inventory.csv',rows); dump(out/name/'audit.json',info)
            print('RESOURCES',name,info['register_summary'],'local=',info['local_memory_kernels'],'flags=',info['static_sass_flag_counts'],'mapped_sites=',info.get('mapped_conv_sites'),flush=True)
            report['variants'][name]=info; allrows[name]={x['symbol']:x for x in rows}; dump(rp,report)
        # Compare identical kernel symbols only. No guessed layer matching.
        comparisons=[]
        for name,rows in allrows.items():
            if name=='mixed': continue
            for sym in sorted(set(rows)&set(allrows['mixed'])):
                x=rows[sym]; y=allrows['mixed'][sym]; xr=x['exact_resources']; yr=y['exact_resources']
                comparisons.append(dict(reference=name,symbol=sym,reference_sites=x.get('conv_sites'),mixed_sites=y.get('conv_sites'),mixed_geometries=y.get('geometries'),mixed_policy=y.get('schedule_policies'),reference_reg=xr.get('REG') if xr else None,mixed_reg=yr.get('REG') if yr else None,reference_stack=xr.get('STACK') if xr else None,mixed_stack=yr.get('STACK') if yr else None,reference_local=xr.get('LOCAL') if xr else None,mixed_local=yr.get('LOCAL') if yr else None,reference_shared=xr.get('SHARED') if xr else None,mixed_shared=yr.get('SHARED') if yr else None,reference_sass_static_count=x['exact_sass_static_count'],mixed_sass_static_count=y['exact_sass_static_count']))
        write_csv(out/'kernel_comparison.csv',comparisons)
        report['comparison_note']='Matched kernel symbols only; inspect site columns before treating rows as the same Conv geometry. Unmatched split kernels remain in per-variant inventories.'
        # No performance/accuracy re-run; preserve the original artifact unchanged.
        require(tree(root)==bundle,'05f bundle changed during audit')
        for _,p,b,_ in variants: verify(p,b['artifact_hashes'])
        flags=any(v['exact_sass_float_candidates'] or v['exact_ptx_float_candidates'] for v in report['variants'].values())
        complete=all(v['exact_instruction_evidence_complete'] for v in report['variants'].values())
        native=all(v['exact_cubin_audit_complete'] for v in report['variants'].values())
        report.update(status='CODEGEN_AUDIT_PASS' if complete and native and not flags else 'CODEGEN_AUDIT_REVIEW',exact_instruction_coverage=complete,exact_cubin_coverage=native,float_opcode_review=flags,float_opcode_status=('CANDIDATES_FOUND' if flags else 'NO_CANDIDATES_DETECTED' if complete else 'INCOMPLETE_EVIDENCE'),artifact_unchanged=True,scope='Static audit only; exact cubin vs offline ptxas/nvcc separated; no dynamic counts or proof of all dataflow widths; address and host ABI excluded from model arithmetic claims',next='06b targeted instruction mapping, preserve 05f if no verified improvement')
        dump(rp,report); print('FINAL',report['status'],'exact_instruction_coverage=',complete,'exact_cubin_coverage=',native,'float_opcode_review=',flags,flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); dump(rp,report); raise


if __name__=='__main__': main()
