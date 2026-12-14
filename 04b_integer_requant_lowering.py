#!/usr/bin/env python3
"""04b: replace CUDA fixed-point intrinsic lowering with two 32-bit words.
No TVM source edits. Keep 04a resize strategy. Exact stock rounding, not TFLite rounding.
Unsigned 32-bit words are used only for bit manipulation, not graph tensor interfaces.
"""
import argparse
import collections
import importlib
import json
from pathlib import Path
import traceback
import numpy as np
import tvm
from tvm import te, tir, relay
from tvm.relay.backend import te_compiler

a4 = importlib.import_module('04a_integer_resize_lowering')
e = a4.e
MASK = (1 << 32) - 1


def oracle(x, m, l, r):
    # Python arbitrary precision, test-only. Same signed 64-bit domain as stock.
    assert 0 <= l < 64 and 1 <= r < 64
    p = int(x) * int(m) << l
    assert -(1 << 63) <= p < (1 << 63), 'Outside stock signed 64-bit product domain'
    v = p + (1 << (r-1))
    assert -(1 << 63) <= v < (1 << 63), 'Outside stock signed 64-bit domain'
    z = (v >> r) & MASK
    return z if z < (1 << 31) else z - (1 << 32)


def words_python(x, m, l, r):
    p = int(x)*int(m)
    lo, hi = p & MASK, (p >> 32) & MASK
    if l >= 32:
        hi, lo = (lo << (l-32)) & MASK, 0
    elif l:
        hi, lo = ((hi << l) | (lo >> (32-l))) & MASK, (lo << l) & MASK
    bit = 1 << ((r-1)&31)
    rl, rh = (bit,0) if r <= 32 else (0,bit)
    newlo = (lo+rl)&MASK
    hi = (hi+rh+int(newlo<lo))&MASK
    lo = newlo
    signed_hi = hi if hi < (1 << 31) else hi-(1 << 32)
    z = ((lo >> r) | (hi << (32-r)))&MASK if r < 32 else (signed_hi >> (r-32))&MASK
    return z if z < (1 << 31) else z-(1 << 32)


def c(n): return tir.const(n, 'int32')
def u(n): return tir.const(n, 'uint32')
def U(x): return tir.Cast('uint32',x)
def I(x): return tir.Cast('int32',x)
def band(x,y): return tir.bitwise_and(x,y)
def bor(x,y): return tir.bitwise_or(x,y)
def shl(x,s): return tir.shift_left(x,U(band(s,c(31))))
def shr(x,s): return tir.shift_right(x,U(band(s,c(31))))
def sel(cond,x,y): return tir.Select(cond,x,y)


def word_expr(x,m,l,r):
    """Represent (x*m*2**l + 2**(r-1)) >> r using 32-bit words.
    Domain: x,m signed int32, 0<=l<64, 1<=r<64, stock signed 64-bit intermediate valid.
    All physical shifts are masked to 0..31 even in unselected Select branches.
    CUDA signed high multiply is pure; no external library/runtime dependency.
    """
    bindings=[]
    def bind(name,expr):
        v=tir.Var(name,expr.dtype); bindings.append((v,expr)); return v
    # Multiplication modulo 2**64: high signed product, low unsigned product.
    lo=bind('prod_lo',U(x)*U(m))
    hi=bind('prod_hi',U(tir.call_pure_extern('int32','__mulhi',x,m)))
    l=bind('left_shift',l); r=bind('total_right_shift',r)
    # Shift the two-word product, not x in int32 (would lose bits).
    sl=bind('shift_lo',sel(l>=c(32),u(0),shl(lo,l)))
    sh=bind('shift_hi',sel(l>=c(32),shl(lo,l-c(32)),
                           sel(l==c(0),hi,bor(shl(hi,l),shr(lo,c(32)-l)))))
    bit=bind('round_bit',shl(u(1),r-c(1)))
    rl=bind('round_lo',sel(r<=c(32),bit,u(0)))
    rh=bind('round_hi',sel(r>c(32),bit,u(0)))
    al=bind('rounded_lo',sl+rl)
    ah=bind('rounded_hi',sh+rh+U(al<sl))
    low=bor(shr(al,r),shl(ah,c(32)-r))
    high=tir.shift_right(I(ah),band(r-c(32),c(31)))
    result=sel(r<c(32),I(low),high)
    for var,value in reversed(bindings): result=tir.Let(var,value,result)
    return result


def install_intrinsics():
    records=[]
    def lower(call):
        op=call.op.name; args=list(call.args)
        def fallback(reason):
            records.append(dict(op=op,status='STOCK_FALLBACK',reason=reason,dtype=str(call.dtype)))
            return call  # LowerIntrin proceeds to default.FLegalize
        if str(call.dtype)!='int32' or any(str(a.dtype)!='int32' for a in args[:2]):
            return fallback('scalar int32 only')
        if op=='tir.q_multiply_shift':
            x,m,q,s=args
            if not all(isinstance(v,tir.IntImm) for v in (m,q,s)):
                return fallback('scalar multiplier/shift not constant')
            if int(m.value)==1<<30:
                return fallback('stock power-of-two special case already int32')
            l,r=c(max(int(s.value),0)),c(int(q.value)+max(-int(s.value),0))
            if not (0<=int(l.value)<64 and 1<=int(r.value)<64): return fallback('shift out of domain')
        else:
            x,m,ls,rs,q,lf,rf=args
            if not isinstance(q,tir.IntImm) or int(q.value)!=31 or str(ls.dtype)!='int32' or str(rs.dtype)!='int32':
                return fallback('per-axis requires q=31 and scalar int32 shifts')
            # Stock ignores rf; lf controls whether left shift is applied.
            l=sel(lf!=tir.const(0,str(lf.dtype)),ls,c(0)); r=rs+q
        records.append(dict(op=op,status='REPLACED',q=str(q),left=str(l),right=str(r),multiplier=str(m)))
        return word_expr(x,m,l,r)
    for op in ('tir.q_multiply_shift','tir.q_multiply_shift_per_axis'):
        tvm.ir.register_intrin_lowering(op,target='cuda',f=lower,level=100)
    return records,lower


def python_tests(seed):
    rng=np.random.default_rng(seed); count=0
    edge=[-(1<<31),-(1<<31)+1,-65537,-3,-2,-1,0,1,2,3,65537,(1<<31)-1]
    for x in edge:
        for m in (1,1<<30,(1<<31)-1,1159113647,1740414593,-1,-(1<<31)):
            for l in (0,1,5,31,32,40):
                for r in (1,2,30,31,32,33,47,62,63):
                    try: expected=oracle(x,m,l,r)
                    except AssertionError: continue
                    assert words_python(x,m,l,r)==expected,(x,m,l,r)
                    count+=1
    for _ in range(100000):
        x=int(rng.integers(-(1<<31),1<<31,dtype=np.int64)); m=int(rng.integers(1,1<<31,dtype=np.int64))
        l=int(rng.integers(0,12)); r=int(rng.integers(31,64))
        try: expected=oracle(x,m,l,r)
        except AssertionError: continue
        assert words_python(x,m,l,r)==expected,(x,m,l,r)
        count+=1
    return count


def make_units(seed):
    rng=np.random.default_rng(seed); N=4096
    x=rng.integers(-1000000,1000001,size=N,dtype=np.int32)
    x[:12]=[-1000000,-65537,-256,-3,-2,-1,0,1,2,3,65537,1000000]
    cases=[]
    for m,s in [(1159113647,1),(1740414593,0),(2147483647,-1),(1234567890,-12),(1234567890,-31),(1<<30,-2)]:
        cases.append(dict(name=f'scalar_{m}_{s}',inputs=[x],m=m,s=s))
    # Per-axis: varying multiplier and shifts, including 31/32/33/62-bit total shift.
    m=rng.integers(1,1<<31,size=N,dtype=np.int32)
    ls=rng.integers(0,6,size=N,dtype=np.int32); rs=rng.integers(0,32,size=N,dtype=np.int32)
    ls[:5]=[0,1,2,0,0]; rs[:5]=[0,1,2,30,31]
    # Match stock domain: keep every signed product and rounding increment in int64.
    cases.append(dict(name='per_axis_dynamic',inputs=[x,m,ls,rs],lf=True))
    cases.append(dict(name='per_axis_no_left',inputs=[x,m,ls,rs],lf=False))
    return cases


def unit_compile(case,target,dev,folder,tag):
    inputs=[te.placeholder(v.shape,dtype='int32',name=f'input_{i}') for i,v in enumerate(case['inputs'])]
    n=len(case['inputs'][0]); x=inputs[0]
    if len(inputs)==1:
        y=te.compute((n,),lambda i:tir.q_multiply_shift(x[i],c(case['m']),c(31),c(case['s'])),name='result')
    else:
        m,l,r=inputs[1:]
        y=te.compute((n,),lambda i:tir.q_multiply_shift_per_axis(x[i],m[i],l[i],r[i],c(31),tir.const(case['lf'],'bool'),tir.const(True,'bool')),name='result')
    s=te.create_schedule(y.op); bx,tx=s[y].split(y.op.axis[0],factor=128)
    s[y].bind(bx,te.thread_axis('blockIdx.x')); s[y].bind(tx,te.thread_axis('threadIdx.x'))
    path=folder/f'{case["name"]}_{tag}.tir'
    path.write_text(tvm.lower(s,inputs+[y],name='unit').script())
    with tvm.transform.PassContext(opt_level=3): lib=tvm.build(s,inputs+[y],target=target,name='unit')
    out=tvm.nd.empty((n,),dtype='int32',device=dev)
    lib(*[tvm.nd.array(v,dev) for v in case['inputs']],out); dev.sync()
    for sub in lib.imported_modules:
        if sub.type_key=='cuda':
            try: (folder/f'{case["name"]}_{tag}.cu').write_text(sub.get_source())
            except Exception: pass
    return out.numpy()


def unit_expected(case):
    x=case['inputs'][0]
    if len(case['inputs'])==1:
        m,s=case['m'],case['s']
        if m==1<<30:
            exp=s-1
            return np.array([(int(v)<<exp) if exp>0 else (int(v)+(1<<(-exp-1)))>>(-exp) if exp<0 else int(v) for v in x],np.int32)
        return np.array([oracle(v,m,max(s,0),31+max(-s,0)) for v in x],np.int32)
    m,l,r=case['inputs'][1:]
    return np.array([oracle(v,w,int(a) if case['lf'] else 0,31+int(b)) for v,w,a,b in zip(x,m,l,r)],np.int32)


def main():
    p=argparse.ArgumentParser(description=__doc__); e.common_args(p)
    p.add_argument('--step04a-dir',required=True); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--unit-only',action='store_true'); a=p.parse_args(); a.expected_images=200
    out=Path(a.out_dir); src=Path(a.step04a_dir)
    assert a.limit==200 and a.manifest and out.resolve()!=src.resolve() and not out.resolve().is_relative_to(src.resolve())
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',config=vars(a))
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=json.loads((src/'04a_report.json').read_text()); assert r['status'] in ('INTEGER_RESIZE_PASS_WIDE_REVIEW','INTEGER_RESIZE_PASS')
        assert (r['sha256'],r['target'],r['tvm'],r['gpu'])==(sha,str(target),tvm.__version__,dev.device_name)
        assert all(r['config'][k]==getattr(a,k) for k in ('names','conf','nms_iou','max_det','max_map_drop','images','labels','seed','limit'))
        assert Path(a.manifest).read_text().splitlines()==(src/'image_manifest.txt').read_text().splitlines()
        base_dir=src/'integer_resize'; base=e.load_artifact(base_dir,dev,r['build']['artifact_hashes'])
        assert not relay.load_param_dict((base_dir/'input_relay.params').read_bytes())
        mod=relay.transform.InferType()(tvm.ir.load_json((base_dir/'input_relay.json').read_text())); calls=a4.find_resize(mod)
        audit0=json.loads((base_dir/'device_dtype_audit.json').read_text())
        old_types=collections.Counter()
        for f in audit0['functions']: old_types.update(f['wide_expr_types'])
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,source_04a_sha256=e.sha_file(src/'04a_report.json'),baseline_wide_types=dict(old_types),baseline_audit=r['build']['device_audit'])
        print('BASELINE_WIDE',dict(old_types),flush=True)
        count=python_tests(a.seed); report['python_exact_cases']=count; print('PYTHON_EXACT',count,flush=True)
        folder=out/'unit'; folder.mkdir(exist_ok=True)
        cases=make_units(a.seed); refs=[]
        # Stock compiled before registration. Unit data stays within the valid stock domain.
        for case in cases:
            expected=unit_expected(case); stock=unit_compile(case,target,dev,folder,'stock')
            assert np.array_equal(stock,expected),f'Stock mismatch with oracle: {case["name"]}'
            refs.append(stock)
        records,keep_intrin=install_intrinsics(); units=[]
        for case,stock in zip(cases,refs):
            before=len(records)
            z=unit_compile(case,target,dev,folder,'words32'); exact=bool(np.array_equal(z,stock))
            seen=records[before:]
            if case.get('m')!=1<<30:
                assert any(row['status']=='REPLACED' for row in seen), f'Unit rule not used: {case["name"]}'
            units.append(dict(name=case['name'],values=int(z.size),exact=exact,rule_records=seen,max_abs=int(np.max(np.abs(z.astype(np.int64)-stock.astype(np.int64))))))
            print('UNIT',units[-1],flush=True); assert exact,f'Unit failure: {case["name"]}'
        report['unit_tests']=units; report['unit_intrinsic_records']=list(records)
        assert any(x['status']=='REPLACED' for x in records),'CUDA lowering was not called'
        e.dump(out/'04b_report.json',report)
        if a.unit_only:
            report['status']='UNIT_PASS'; e.dump(out/'04b_report.json',report); return
        # Reinstall 04a process-local strategy before building same Relay graph.
        selected,keep_resize=a4.install_strategy(); te_compiler.get().clear(); records.clear()
        dest=out/'integer_requant'; b=e.build(mod,dest,target,dev)
        e.dump(out/'intrinsic_lowering_records.json',records)
        report['intrinsic_records_summary']=dict(collections.Counter(x['op']+':'+x['status'] for x in records)); print('INTRINSIC_RULES',report['intrinsic_records_summary'],flush=True)
        assert any(x['status']=='REPLACED' for x in records),'No model intrinsic replacement'
        expected={(a4.shape(c.args[0].checked_type),a4.shape(c.checked_type)) for c in calls}; assert expected<=set(selected),'04a resize strategy missing'
        candidate=e.load_artifact(dest,dev,b['artifact_hashes']); saved=relay.transform.InferType()(tvm.ir.load_json((dest/'input_relay.json').read_text())); assert tvm.ir.structural_equal(mod,saved)
        report.update(build=b,same_relay_ir=True,custom_resize_shapes=sorted(set(selected)))
        new=a4.inspect_snapshot(dest,out/'candidate_inspection'); report['candidate_tir']={k:new[k] for k in ('functions','float_nodes','wide_nodes','wide_functions','covered_graph_functions')}
        dtype=collections.Counter()
        for row in new['inventory']: dtype.update(row['dtypes'])
        report['device_expr_dtypes']=dict(dtype); print('DEVICE_EXPR_DTYPES',dict(dtype),flush=True)
        # Permit uint32 bit words, bool, handles, and vector lanes of 8/32 bits; no wide or float.
        allowed={'int8','int32','uint32','bool','handle'}
        bad={k:v for k,v in dtype.items() if k.split('x')[0] not in allowed}; report['unexpected_dtypes']=bad
        e.dump(out/'04b_report.json',report)
        x=np.full(tuple(inp['shape']),inp['zero_points'][0],dtype=np.int8); smoke=[]
        for z in (x,np.zeros_like(x),np.random.default_rng(a.seed).integers(-128,128,size=x.shape,dtype=np.int8)):
            old,_=e.run(base,z,dev,meta); fresh,_=e.run(candidate,z,dev,meta)
            smoke.append([int(np.abs(v.astype(np.int32)-w.astype(np.int32)).max()) for v,w in zip(old,fresh)])
        report['smoke_max_lsb']=smoke; print('SMOKE_MAX_LSB',smoke,flush=True)
        results,n=e.evaluate({'baseline':base,'integer_requant':candidate},inp,meta,dev,a,out,tflite=True)
        report.update(results=results,images=n)
        exact=all(t['exact_pct']==100.0 and t['max_lsb']==0 for t in results['integer_requant']['tensor_vs_baseline']) and all(max(s)==0 for s in smoke)
        audit=b['device_audit']; strict=(not bad and audit['status']=='INTEGER_DEVICE_TIR' and audit['strict_width_status']=='NO_INT16_INT64_NODES_DETECTED' and audit['graph_interface_status']=='INT8_INT32_GRAPH' and new['wide_nodes']==new['float_nodes']==0)
        ok=exact and strict and results['integer_requant']['task_status']=='WITHIN_TOLERANCE' and b['conv_dtype_layout_counts']=={'nn.conv2d NHWC / HWIO : int8 x int8 -> int32':63}
        report.update(status='INTEGER_REQUANT_PASS' if ok else 'INTEGER_REQUANT_REVIEW',exact=exact,strict_device_tir=strict,note='uint32 is a 32-bit bit word, not a graph tensor. TIR audit excludes host ABI and does not certify machine instruction widths.')
        e.dump(out/'04b_report.json',report); print('FINAL',report['status'],'exact=',exact,'strict=',strict,'wide=',new['wide_nodes'],flush=True)
        if not ok: raise SystemExit(2)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(out/'04b_report.json',report); raise


if __name__=='__main__': main()
