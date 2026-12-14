#!/usr/bin/env python3
"""Paired real-image validation for the raw INT8 YOLOv8n heads in this lab."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np

SIZE = 640
STRIDES = (8, 16, 32)


def letterbox(image):
    import cv2
    h, w = image.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w*r), round(h*r)
    dw, dh = (SIZE-nw)/2, (SIZE-nh)/2
    left, top = round(dw-0.1), round(dh-0.1)
    right, bottom = SIZE-nw-left, SIZE-nh-top
    im = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,)*3)
    return np.ascontiguousarray(im[:, :, ::-1]), (r,left,top,h,w)


def anchors():
    grids, strides = [], []
    for s in STRIDES:
        y,x = np.meshgrid(np.arange(SIZE//s, dtype=np.float32),np.arange(SIZE//s,dtype=np.float32),indexing='ij')
        grids.append(np.stack([x.ravel()+.5,y.ravel()+.5],axis=1))
        strides.append(np.full(x.size,s,dtype=np.float32))
    return np.concatenate(grids), np.concatenate(strides)


GRID, STEP = anchors()


def nms(boxes, scores, iou):
    order=np.argsort(-scores,kind='stable'); keep=[]
    area=np.maximum(0,boxes[:,2]-boxes[:,0])*np.maximum(0,boxes[:,3]-boxes[:,1])
    while order.size:
        j=order[0]; keep.append(j); rest=order[1:]
        lo=np.maximum(boxes[j,:2],boxes[rest,:2]); hi=np.minimum(boxes[j,2:],boxes[rest,2:])
        wh=np.maximum(0,hi-lo); inter=wh[:,0]*wh[:,1]
        overlap=inter/np.maximum(area[j]+area[rest]-inter,1e-9)
        order=rest[overlap<=iou]
    return np.asarray(keep,dtype=np.int64)


def decode(raw, metadata, geom, conf, iou, max_det):
    arrays={}
    for x,m in zip(raw,metadata):
        assert x.dtype==np.int8 and list(x.shape)==m['shape'], (x.shape,x.dtype,m)
        arrays[x.shape[1]]=(x.astype(np.float32)-m['zero_points'][0])*m['scales'][0]
    logits=arrays[2][0].T
    scores=1/(1+np.exp(-np.clip(logits,-80,80)))
    d=arrays[64][0].reshape(4,16,8400).transpose(2,0,1)
    p=np.exp(d-d.max(axis=2,keepdims=True)); p/=p.sum(axis=2,keepdims=True)
    dist=(p*np.arange(16,dtype=np.float32)).sum(axis=2)
    boxes=np.concatenate((GRID-dist[:,:2],GRID+dist[:,2:]),axis=1)*STEP[:,None]
    # Class-aware multi-label NMS, deterministic stable tie order for quantized scores.
    picks=[]
    for c in range(2):
        ids=np.flatnonzero(scores[:,c]>=conf)
        keep=ids[nms(boxes[ids],scores[ids,c],iou)]
        picks.extend((int(j),c,float(scores[j,c])) for j in keep)
    picks.sort(key=lambda v:-v[2]); picks=picks[:max_det]
    if not picks: return []
    r,left,top,h,w=geom
    result=[]
    for j,c,score in picks:
        b=boxes[j].copy(); b[[0,2]]=(b[[0,2]]-left)/r; b[[1,3]]=(b[[1,3]]-top)/r
        b[[0,2]]=np.clip(b[[0,2]],0,w); b[[1,3]]=np.clip(b[[1,3]],0,h)
        if b[2]>b[0] and b[3]>b[1]:
            result.append(dict(category_id=c+1,score=score,bbox=[float(b[0]),float(b[1]),float(b[2]-b[0]),float(b[3]-b[1])]))
    return result


def read_labels(path,w,h):
    out=[]
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        fields=line.split(); assert len(fields)==5, (path,line)
        cls,cx,cy,bw,bh=map(float,fields)
        assert cls in (0,1) and np.isfinite([cx,cy,bw,bh]).all() and bw>0 and bh>0, (path,line)
        x1,x2=np.clip([(cx-bw/2)*w,(cx+bw/2)*w],0,w)
        y1,y2=np.clip([(cy-bh/2)*h,(cy+bh/2)*h],0,h)
        assert x2>x1 and y2>y1,(path,line)
        out.append(dict(category_id=int(cls)+1,bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],area=float((x2-x1)*(y2-y1)),iscrowd=0))
    return out


def eval_coco(gt, detections, max_det, names):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    c=COCO(); c.dataset=gt; c.createIndex()
    if not detections:
        d=COCO(); d.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[]); d.createIndex()
    else: d=c.loadRes(detections)
    ev=COCOeval(c,d,'bbox'); ev.params.maxDets=[1,min(10,max_det),max_det]
    ev.evaluate(); ev.accumulate()
    p=ev.eval['precision'][:,:,:,0,-1]
    def avg(a):
        a=a[a>=0]; return float(a.mean()*100) if a.size else None
    return dict(mAP50=avg(p[0]),mAP50_95=avg(p),AP75=avg(p[5]),
                per_class={name:dict(AP50=avg(p[0,:,i]),AP50_95=avg(p[:,:,i])) for i,name in enumerate(names)})


def main():
    import cv2
    import tvm
    from tvm import relay
    from tvm.contrib import graph_executor
    from tflite_runtime.interpreter import Interpreter, OpResolverType
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--frontend-dir',default='runs/yolov8n_int8/02_frontend')
    p.add_argument('--custom-root',default='runs/yolov8n_int8/02_custom')
    p.add_argument('--variants',nargs='+',choices=['tflite','tvm','mul_double','both_double'],default=['tflite','tvm','mul_double','both_double'])
    p.add_argument('--images',required=True); p.add_argument('--labels',required=True); p.add_argument('--names',nargs=2,required=True,help='Class names in original data.yaml order')
    p.add_argument('--out-dir',required=True); p.add_argument('--limit',type=int,default=200,help='0 means all images')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--conf',type=float,default=.001); p.add_argument('--nms-iou',type=float,default=.7); p.add_argument('--max-det',type=int,default=300)
    p.add_argument('--max-map-drop',type=float,default=.5,help='Percentage points, provisional task-level criterion')
    a=p.parse_args(); assert a.limit>=0 and a.max_det>=10 and a.threads>=1 and 0<a.conf<1 and 0<a.nms_iou<1
    variants=list(dict.fromkeys(['tflite']+a.variants)); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    front=Path(a.frontend_dir); info=json.loads((front/'02_import_report.json').read_text())
    sha=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(); assert sha==info['sha256'] and info['status']=='IMPORT_PASS'
    inp=info['inputs'][0]; meta=info['outputs']; assert inp['shape']==[1,640,640,3] and inp['dtype']=='int8'
    assert sorted(m['shape'][1] for m in meta)==[2,64]
    root=Path(a.images); lr=Path(a.labels)
    images=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    assert images, 'No images found'; rng=np.random.default_rng(a.seed)
    if a.limit and a.limit<len(images): images=[images[i] for i in sorted(rng.choice(len(images),a.limit,replace=False))]
    paths=[(x,lr/x.relative_to(root).with_suffix('.txt')) for x in images]
    missing=[str(l) for x,l in paths if not l.is_file()]; assert not missing,f'Missing labels: {missing[:10]}'
    (out/'image_manifest.txt').write_text('\n'.join(str(x.relative_to(root)) for x in images)+'\n')
    print(f'Images: {len(paths)} | variants: {variants} | classes: {a.names}',flush=True)
    ref=Interpreter(model_path=a.model,num_threads=a.threads,experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    ref.allocate_tensors(); ri=ref.get_input_details()[0]; ro={int(d['index']):d for d in ref.get_output_details()}
    assert tuple(ri['shape'])==tuple(inp['shape']) and ri['dtype']==np.int8 and set(ro)=={m['index'] for m in meta}
    def infer_ref(x):
        ref.set_tensor(ri['index'],x); ref.invoke(); return [ref.get_tensor(m['index']) for m in meta]
    models={'tflite':infer_ref}; build={}
    for v in variants[1:]:
        d=front if v=='tvm' else Path(a.custom_root)/v
        prefix='02_relay_typed' if v=='tvm' else '02f_relay'
        param='02_relay.params' if v=='tvm' else '02f_relay.params'
        if v!='tvm':
            report=json.loads((d/'02f_parity_report.json').read_text()); assert report['sha256']==sha and report['config']['variant']==v.split('_')[0] and report['config']['arithmetic']=='double'
        mod=tvm.ir.load_json((d/(prefix+'.json')).read_text()); params=relay.load_param_dict((d/param).read_bytes())
        t=time.perf_counter(); print('Compiling',v,flush=True)
        with tvm.transform.PassContext(opt_level=3): factory=relay.build(mod,target='llvm',params=params)
        rt=graph_executor.GraphModule(factory['default'](tvm.cpu(0)))
        g=json.loads(factory.get_graph_json()); names=[g['nodes'][i]['name'] for i in g['arg_nodes'] if g['nodes'][i]['name'] not in factory.get_params()]
        assert len(names)==1 and rt.get_num_outputs()==2
        def infer(x,rt=rt,name=names[0],factory=factory):
            rt.set_input(name,x); rt.run(); return [rt.get_output(i).numpy() for i in range(2)]
        models[v]=infer; build[v]=time.perf_counter()-t
    gt=dict(info={},licenses=[],images=[],annotations=[],categories=[dict(id=i+1,name=n) for i,n in enumerate(a.names)])
    detections={v:[] for v in variants}; sums={v:[dict(n=0,abs=0,exact=0,within1=0,max=0) for _ in meta] for v in variants}
    cv2.setNumThreads(1)
    for i,(path,label) in enumerate(paths,1):
        image=cv2.imread(str(path)); assert image is not None,path
        h,w=image.shape[:2]; gt['images'].append(dict(id=i,file_name=str(path.relative_to(root)),height=h,width=w))
        for ann in read_labels(label,w,h): gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=i,**ann))
        rgb,geom=letterbox(image)
        x=np.clip(np.rint((rgb.astype(np.float32)/255)/inp['scales'][0])+inp['zero_points'][0],-128,127).astype(np.int8)[None]
        base=models['tflite'](x)
        for v in variants:
            raw=base if v=='tflite' else models[v](x)
            for j,(r,z) in enumerate(zip(base,raw)):
                assert z.shape==r.shape and z.dtype==r.dtype==np.int8
                e=np.abs(z.astype(np.int32)-r.astype(np.int32)); st=sums[v][j]
                st['n']+=e.size; st['abs']+=int(e.sum()); st['exact']+=int((e==0).sum()); st['within1']+=int((e<=1).sum()); st['max']=max(st['max'],int(e.max()))
            detections[v].extend(dict(image_id=i,**d) for d in decode(raw,meta,geom,a.conf,a.nms_iou,a.max_det))
        if i==1 or i%10==0 or i==len(paths): print(f'{i}/{len(paths)} images | detections: '+str({v:len(detections[v]) for v in variants}),flush=True)
    assert {ann['category_id'] for ann in gt['annotations']}=={1,2}, 'Both classes must have GT'
    (out/'ground_truth.json').write_text(json.dumps(gt))
    results={}
    for v in variants:
        (out/f'{v}_detections.json').write_text(json.dumps(detections[v]))
        met=eval_coco(gt,detections[v],a.max_det,a.names); met['detections']=len(detections[v]); met['tensor_metrics']=[dict(shape=m['shape'],mae_lsb=s['abs']/s['n'],exact_pct=100*s['exact']/s['n'],within1_pct=100*s['within1']/s['n'],max_lsb=s['max']) for m,s in zip(meta,sums[v])]; results[v]=met
    base=results['tflite']['mAP50_95']; assert base is not None
    print('\nREAL IMAGE RESULTS (percentage units, delta in percentage points)')
    for v,m in results.items():
        m['delta_mAP50_95_pp']=m['mAP50_95']-base; m['delta_mAP50_pp']=m['mAP50']-results['tflite']['mAP50']; m['task_status']='REFERENCE' if v=='tflite' else ('PILOT_WITHIN_TOLERANCE' if a.limit else 'WITHIN_TOLERANCE') if min(m['delta_mAP50_95_pp'],m['delta_mAP50_pp'])>=-a.max_map_drop else 'TASK_REVIEW'
        print(f"{v:14s} AP50={m['mAP50']:.3f} AP50-95={m['mAP50_95']:.3f} delta={m['delta_mAP50_95_pp']:+.3f} {m['task_status']}")
        print('  per class:',m['per_class'],'| tensors:',m['tensor_metrics'])
    (out/'02h_report.json').write_text(json.dumps(dict(config=vars(a),sha256=sha,images=len(paths),gt_count=len(gt['annotations']),target='llvm',build_seconds=build,results=results),indent=2))
    with (out/'02h_comparison.csv').open('w',newline='') as f:
        fields=['variant','mAP50','mAP50_95','AP75','delta_mAP50_pp','delta_mAP50_95_pp','detections','task_status']; wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(dict(variant=v,**{k:m[k] for k in fields[1:]}) for v,m in results.items())
    print('REAL_IMAGE_EVALUATION_COMPLETE')

if __name__=='__main__': main()
