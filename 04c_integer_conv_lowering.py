#!/usr/bin/env python3
"""04c: define direct dense NHWC/HWIO INT8 convolution in TE, inspect block TIR,
and test every convolution site from the validated 04b graph in isolation.
No graph rewrite or global strategy override in this step; full-model integration is 04d.
The raw nn.conv2d contract is INT8 x INT8 -> INT32; QNN zero-point correction,
bias, requantization, and activation remain outside this compute definition.
"""
import argparse
from collections import Counter
import importlib
import json
import math
from pathlib import Path
import traceback

import numpy as np
import tvm
from tvm import relay, te, tir
from tvm.contrib import graph_executor

b4 = importlib.import_module('04b_integer_requant_lowering')
a4 = b4.a4
e = b4.e


def shape(t):
    return tuple(int(v) for v in t.shape)


def spec_from(attrs, inputs, output):
    """Fail closed: this is a dense, static, signed INT8 NHWC/HWIO compute."""
    assert len(inputs) == 2
    assert str(attrs.data_layout) == 'NHWC' and str(attrs.kernel_layout) == 'HWIO'
    assert str(attrs.out_layout) in ('', 'NHWC') and int(attrs.groups) == 1
    assert all(str(t.dtype) == 'int8' for t in inputs) and str(output.dtype) == 'int32'
    xs, ws, ys = shape(inputs[0]), shape(inputs[1]), shape(output)
    assert len(xs) == len(ws) == len(ys) == 4
    n, h, w, ci = xs; kh, kw, wi, co = ws
    sh, sw = map(int, attrs.strides); dh, dw = map(int, attrs.dilation)
    pads = tuple(map(int, attrs.padding))
    if len(pads) == 2: pads = pads + pads
    assert len(pads) == 4 and min(pads) >= 0
    pt, pl, pb, pr = pads
    assert min(*xs, *ws, *ys, sh, sw, dh, dw) > 0 and ci == wi
    oh = (h + pt + pb - (kh-1)*dh - 1)//sh + 1
    ow = (w + pl + pr - (kw-1)*dw - 1)//sw + 1
    assert ys == (n,oh,ow,co), (xs,ws,ys,oh,ow)
    # Every partial sum is bounded by the absolute sum of all products.
    k = kh*kw*ci
    assert k*16384 < 2**31, 'INT32 accumulation not proved safe'
    assert max(math.prod(xs), math.prod(ws), math.prod(ys), n*(h+pt+pb)*(w+pl+pr)*ci) < 2**31
    return dict(data_shape=xs, weight_shape=ws, output_shape=ys, strides=(sh,sw),
                dilation=(dh,dw), padding=pads, groups=1, reduction_extent=k,
                max_abs_accumulator_bound=k*16384, macs=math.prod(ys)*k)


def make_compute(x, weight, spec):
    """Only arithmetic/indices. Padding is the raw nn.conv2d zero-padding contract."""
    n,h,w,ci = spec['data_shape']; kh,kw,_,co = spec['weight_shape']
    sh,sw = spec['strides']; dh,dw = spec['dilation']; pt,pl,pb,pr = spec['padding']
    data = x
    if any(spec['padding']):
        data = te.compute((n,h+pt+pb,w+pl+pr,ci),
            lambda b,y,z,c: tir.if_then_else(tir.all(y>=pt,y<h+pt,z>=pl,z<w+pl),
                                               x[b,y-pt,z-pl,c],tir.const(0,'int8')),
            name='lab_conv_pad',tag='injective')
    ry=te.reduce_axis((0,kh),'ry'); rx=te.reduce_axis((0,kw),'rx'); rc=te.reduce_axis((0,ci),'rc')
    y=te.compute(spec['output_shape'],
        lambda b,i,j,o: te.sum(data[b,i*sh+ry*dh,j*sw+rx*dw,rc].astype('int32') *
                                weight[ry,rx,rc,o].astype('int32'), axis=[ry,rx,rc]),
        name='lab_direct_conv',tag='conv2d_nhwc')
    return y, data if data is not x else None


def conv_compute(attrs, inputs, out_type):
    """Reusable FTVMStrategy compute callback for 04d (no registration here)."""
    s=spec_from(attrs,inputs,out_type)
    return [make_compute(inputs[0],inputs[1],s)[0]]


def simple_schedule(y,pad,threads):
    # Correctness schedule only: one thread per output, serial reduction.
    # It intentionally has no shared-memory tiling or tensorization.
    sch=te.create_schedule(y.op)
    if pad is not None: sch[pad].compute_inline()
    fused=sch[y].fuse(*y.op.axis)
    bx,tx=sch[y].split(fused,factor=threads)
    sch[y].bind(bx,te.thread_axis('blockIdx.x'))
    sch[y].bind(tx,te.thread_axis('threadIdx.x'))
    return sch


@tvm.instrument.pass_instrument
class DeviceTrace:
    def __init__(self): self.device=None
    def run_after_pass(self,mod,info):
        if str(info.name).split('.')[-1] != 'LowerIntrin': return
        fs={}
        for g,f in mod.functions.items():
            if not isinstance(f,tir.PrimFunc): continue
            attrs=f.attrs
            target=attrs['target'] if attrs is not None and 'target' in attrs.keys() else None
            symbol=str(attrs['global_symbol']) if attrs is not None and 'global_symbol' in attrs.keys() else g.name_hint
            if (target is not None and target.kind.name=='cuda') or (target is None and '_kernel' in symbol):
                fs[g]=f
        if fs: self.device=tvm.IRModule(fs)


def inspect_device(mod):
    assert mod is not None, 'No actual device LowerIntrin snapshot captured'
    allowed={'int8','int32','uint32','bool','handle'}
    types=Counter(); buffers=Counter()
    for f in mod.functions.values():
        for buf in f.buffer_map.values(): buffers[str(buf.dtype)]+=1
        def visit(node):
            if isinstance(node,tvm.ir.PrimExpr): types[str(node.dtype)]+=1
            if isinstance(node,tir.Allocate): buffers[str(node.dtype)]+=1
            if isinstance(node,(tir.BufferLoad,tir.BufferStore)): buffers[str(node.buffer.dtype)]+=1
        tir.stmt_functor.post_order_visit(f.body,visit)
    bad={k:v for k,v in (types+buffers).items() if k.split('x')[0] not in allowed}
    assert not bad, f'Unexpected device dtypes: {bad}'
    return dict(expression_dtypes=dict(types),buffer_dtype_mentions=dict(buffers),unexpected_dtypes=bad,
                primfuncs=len(mod.functions))


def compile_custom(s,target,folder,threads):
    folder.mkdir(parents=True,exist_ok=True)
    x=te.placeholder(s['data_shape'],dtype='int8',name='X')
    w=te.placeholder(s['weight_shape'],dtype='int8',name='W')
    y,pad=make_compute(x,w,s)
    a4.dump_ir(folder/'unscheduled',tvm.IRModule({'main':te.create_prim_func([x,w,y])}))
    sch=simple_schedule(y,pad,threads)
    a4.dump_ir(folder/'scheduled',tvm.lower(sch,[x,w,y],name='lab_conv'))
    trace=DeviceTrace()
    with tvm.transform.PassContext(opt_level=3,instruments=[trace]):
        lib=tvm.build(sch,[x,w,y],target=target,name='lab_conv')
    audit=inspect_device(trace.device)
    a4.dump_ir(folder/'device_LowerIntrin',trace.device)
    for i,sub in enumerate(lib.imported_modules):
        if sub.type_key!='cuda': continue
        try:
            cu=sub.get_source('cu')
            if cu and '__global__' in cu: (folder/f'device_{i}.cu').write_text(cu)
        except Exception: pass
    e.dump(folder/'dtype_audit.json',audit)
    e.dump(folder/'spec.json',s)
    return lib,audit


def compile_stock(s,target,dev):
    # Independent stock Relay route for the raw Conv2D, not custom TE or QNN.
    x=relay.var('data',shape=s['data_shape'],dtype='int8')
    w=relay.var('weight',shape=s['weight_shape'],dtype='int8')
    y=relay.nn.conv2d(x,w,strides=s['strides'],padding=s['padding'],dilation=s['dilation'],groups=1,
                      channels=s['weight_shape'][3],kernel_size=s['weight_shape'][:2],
                      data_layout='NHWC',kernel_layout='HWIO',out_dtype='int32')
    mod=relay.transform.InferType()(tvm.IRModule.from_expr(relay.Function([x,w],y)))
    assert shape(mod['main'].body.checked_type)==s['output_shape']
    with tvm.transform.PassContext(opt_level=3): fac=relay.build(mod,target=target)
    return graph_executor.GraphModule(fac['default'](dev))


def run_custom(lib,x,w,s,dev):
    y=tvm.nd.empty(s['output_shape'],dtype='int32',device=dev)
    lib(tvm.nd.array(x,dev),tvm.nd.array(w,dev),y); dev.sync()
    return y.numpy()


def run_stock(rt,x,w,dev):
    rt.set_input('data',x); rt.set_input('weight',w); rt.run(); dev.sync()
    return rt.get_output(0).numpy()


def sample_oracle(x,w,s,y,rng,nsamples=32,all_points=False):
    # Independent host integer reference; host int64 is deliberate for validation.
    n,oh,ow,co=s['output_shape']; kh,kw,ci,_=s['weight_shape']
    sh,sw=s['strides']; dh,dw=s['dilation']; pt,pl,pb,pr=s['padding']
    xp=np.pad(x,((0,0),(pt,pb),(pl,pr),(0,0)),constant_values=0)
    if all_points: coords=list(np.ndindex(n,oh,ow,co))
    else:
        coords=[(0,0,0,0),(n-1,oh-1,ow-1,co-1),(0,0,ow-1,co-1),(0,oh-1,0,0)]
        coords += [tuple(int(rng.integers(0,m)) for m in (n,oh,ow,co)) for _ in range(nsamples)]
    for b,i,j,o in coords:
        patch=xp[b,i*sh:i*sh+(kh-1)*dh+1:dh,j*sw:j*sw+(kw-1)*dw+1:dw,:]
        ref=int(np.sum(patch.astype(np.int64)*w[:,:,:,o].astype(np.int64),dtype=np.int64))
        assert int(y[b,i,j,o])==ref, f'Oracle mismatch at {(b,i,j,o)}: {y[b,i,j,o]} != {ref}'
    return len(coords)


def key(s):
    return tuple(tuple(s[k]) for k in ('data_shape','weight_shape','output_shape','strides','dilation','padding'))


def collect(mod,op):
    rows=[]
    relay.analysis.post_order_visit(mod['main'].body,lambda c: rows.append(c) if e.op(c)==op else None)
    return rows


def canonicalize(mod,target):
    # Use the SAME target-specific QNN semantics as the stock build. No CPU legalization.
    with target,tvm.transform.PassContext(opt_level=3):
        mod=relay.transform.InferType()(mod)
        mod=relay.qnn.transform.Legalize()(mod)
        mod=relay.qnn.transform.CanonicalizeOps()(mod)
        mod=relay.transform.FoldConstant(fold_qnn=False)(mod)
        mod=relay.transform.InferType()(mod)
    return mod


def toy_test(target,dev,out,threads,seed):
    # Exercise nonzero asymmetric raw padding, stride and dilation independently
    # of whatever geometry happens to occur in the actual model.
    x=relay.var('data',shape=(1,5,6,3),dtype='int8')
    w=relay.var('weight',shape=(3,2,3,4),dtype='int8')
    y=relay.nn.conv2d(x,w,strides=(2,1),padding=(1,2,2,1),dilation=(1,2),
                      channels=4,kernel_size=(3,2),data_layout='NHWC',kernel_layout='HWIO',out_dtype='int32')
    m=relay.transform.InferType()(tvm.IRModule.from_expr(relay.Function([x,w],y)))
    y=m['main'].body
    s=spec_from(y.attrs,[v.checked_type for v in y.args],y.checked_type)
    lib,audit=compile_custom(s,target,out,threads)
    rng=np.random.default_rng(seed); cases=[]
    for name,xv,wv in [('random',rng.integers(-128,128,size=s['data_shape'],dtype=np.int8),rng.integers(-128,128,size=s['weight_shape'],dtype=np.int8)),
                       ('max_product',np.full(s['data_shape'],-128,np.int8),np.full(s['weight_shape'],-128,np.int8)),
                       ('negative_product',np.full(s['data_shape'],-128,np.int8),np.full(s['weight_shape'],127,np.int8))]:
        z=run_custom(lib,xv,wv,s,dev)
        count=sample_oracle(xv,wv,s,z,rng,all_points=True)
        cases.append(dict(case=name,oracle_values=count,exact=True))
    return dict(spec=s,cases=cases,audit=audit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--frontend-dir',required=True)
    p.add_argument('--step04b-dir',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--cuda-target',default='cuda -arch=sm_86'); p.add_argument('--device-id',type=int,default=0)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--block-threads',type=int,default=128)
    p.add_argument('--oracle-samples',type=int,default=32)
    a=p.parse_args(); assert a.block_threads in (64,128,256) and a.oracle_samples>=1
    src=Path(a.step04b_dir); out=Path(a.out_dir)
    assert out.resolve()!=src.resolve() and not out.resolve().is_relative_to(src.resolve())
    out.mkdir(parents=True,exist_ok=True); report=dict(status='RUNNING',config=vars(a))
    try:
        _,sha,inp,meta,target,dev=e.context(a)
        r=json.loads((src/'04b_report.json').read_text())
        assert r['status']=='INTEGER_REQUANT_PASS' and r['exact'] and r['strict_device_tir']
        assert (r['sha256'],r['target'],r['tvm'],r['gpu'])==(sha,str(target),tvm.__version__,dev.device_name)
        base=src/'integer_requant'; expected=r['build']['artifact_hashes']
        # Check provenance without rebuilding or loading the old model runtime.
        assert json.loads((base/'artifact_hashes.json').read_text())==expected
        for name,digest in expected.items(): assert e.sha_file(base/name)==digest, f'Artifact changed: {name}'
        assert not relay.load_param_dict((base/'input_relay.params').read_bytes())
        mod=relay.transform.InferType()(tvm.ir.load_json((base/'input_relay.json').read_text()))
        qcalls=collect(mod,'qnn.conv2d'); assert len(qcalls)==63
        assert all(np.all(c.args[3].data.numpy()==0) for c in qcalls if isinstance(c.args[3],relay.Constant))
        assert all(isinstance(c.args[3],relay.Constant) for c in qcalls), 'Unknown weight zero point'
        qm=e.workload(mod)
        lower=canonicalize(mod,target)
        calls=collect(lower,'nn.conv2d'); assert len(calls)==63, len(calls)
        assert not collect(lower,'qnn.conv2d')
        rows=[]; weights=[]
        for i,c in enumerate(calls):
            s=spec_from(c.attrs,[x.checked_type for x in c.args],c.checked_type)
            assert isinstance(c.args[1],relay.Constant),'Expected constant bound weight'
            w=c.args[1].data.numpy(); assert w.dtype==np.int8 and w.shape==s['weight_shape']
            rows.append(dict(index=i,**s,weight_sha256=__import__('hashlib').sha256(w.tobytes()).hexdigest()))
            weights.append(w)
        assert sum(s['macs'] for s in rows)==qm['conv_macs'], 'Unexpected convolution workload change'
        groups={}
        for s in rows: groups.setdefault(key(s),[]).append(s['index'])
        report.update(sha256=sha,target=str(target),gpu=dev.device_name,tvm=tvm.__version__,
                      source_04b_sha256=e.sha_file(src/'04b_report.json'),conv_sites=len(rows),
                      unique_geometries=len(groups),conv_macs=qm['conv_macs'],conv_ops=qm['conv_ops'],inventory=rows,
                      scope='Isolated raw nn.conv2d. QNN zero-point correction, bias, requantization and LUT remain outside. No full-model replacement or new mAP in 04c.')
        e.dump(out/'conv_inventory.json',rows)
        (out/'canonical_relay.json').write_text(tvm.ir.save_json(lower))
        (out/'canonical_relay.txt').write_text(lower.astext(show_meta_data=False))
        print('CONV_INVENTORY',len(rows),'geometries=',len(groups),'MACs=',qm['conv_macs'],flush=True)
        for s in rows: print('CONV_SITE',s['index'],s['data_shape'],s['weight_shape'],s['output_shape'],'stride=',s['strides'],'padding=',s['padding'],'MACs=',s['macs'],flush=True)
        report['toy_test']=toy_test(target,dev,out/'toy',a.block_threads,a.seed)
        print('TOY_PASS',report['toy_test']['cases'],flush=True)
        tests=[]; kernels=[]; total_values=0; oracle_values=0
        report.update(tests=tests,kernels=kernels); e.dump(out/'04c_report.json',report)
        for gid,indices in enumerate(groups.values()):
            s=rows[indices[0]]; folder=out/'kernels'/f'geometry_{gid:02d}'
            print('COMPILE_GEOMETRY',gid,'sites=',indices,flush=True)
            custom,audit=compile_custom(s,target,folder,a.block_threads)
            stock=compile_stock(s,target,dev)
            kernels.append(dict(geometry=gid,sites=indices,folder=str(folder),audit=audit))
            for i in indices:
                rng=np.random.default_rng(a.seed+i); w=weights[i]
                # Real weights, synthetic full-range input; not real intermediate activations.
                x=rng.integers(-128,128,size=s['data_shape'],dtype=np.int8)
                cases=[('random_full_int8',x)]
                # Stress boundaries for one site per geometry using real weights.
                if i==indices[0]: cases.extend([('all_min',np.full(s['data_shape'],-128,np.int8)),('all_max',np.full(s['data_shape'],127,np.int8))])
                for name,xv in cases:
                    ref=run_stock(stock,xv,w,dev); z=run_custom(custom,xv,w,s,dev)
                    assert z.dtype==ref.dtype==np.int32 and z.shape==ref.shape==s['output_shape']
                    err=np.abs(z.astype(np.int64)-ref.astype(np.int64)); exact=bool(np.array_equal(z,ref))
                    test=dict(index=i,geometry=gid,case=name,values=int(z.size),exact=exact,max_abs=int(err.max()),mae=float(err.mean()))
                    tests.append(test); print('CONV_UNIT',test,flush=True)
                    assert exact,f'Stock mismatch at convolution {i}/{name}'
                    count=sample_oracle(xv,w,s,z,rng,a.oracle_samples); test['oracle_values']=count
                    total_values+=z.size; oracle_values+=count
                e.dump(out/'04c_report.json',report)
            del stock,custom
        assert {t['index'] for t in tests}==set(range(63)) and len(kernels)==len(groups)
        report.update(status='INTEGER_CONV_UNIT_PASS',exact=True,compared_output_values=int(total_values),
                      independent_oracle_values=oracle_values,verified_sites=63,verified_geometries=len(groups),
                      next='04d: integrate custom compute with a fusion-compatible CUDA strategy, reinstall 04a/04b, verify 200 real images and full device dtype audit.')
        e.dump(out/'04c_report.json',report)
        print('FINAL',report['status'],'sites=',63,'geometries=',len(groups),'output_values=',total_values,'oracle=',oracle_values,flush=True)
    except Exception:
        report.update(status='FAILED',error=traceback.format_exc()); e.dump(out/'04c_report.json',report); raise


if __name__=='__main__': main()
