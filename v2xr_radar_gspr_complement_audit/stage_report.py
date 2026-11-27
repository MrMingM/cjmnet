"""Controlled-capacity linear probes and paired spatial case figures."""
import argparse
from collections import defaultdict
import numpy as np

from v2xr_radar_gspr_complement_audit.common import WEATHERS,a,bind,cache_path,committed,read,root,sha
from v2xr_radar_gspr_complement_audit.collect import decode,payload
from v2xr_radar_gspr_complement_audit.evidence import blobs,group_masks
from v2xr_radar_gspr_complement_audit.hooks import STAGES
from v2xr_radar_gspr_complement_audit.statistics import comparison,metrics,train_probe


def arrays(out,split):
    wanted=read(out/'STAGE_PLAN.json')
    cap=set(wanted['probe_indices'])
    condition=WEATHERS if split=='validate' else ('clean','fog')
    out_data=[]
    examples=defaultdict(list)
    inventory=[]
    for w in condition:
        for i in read(out/f'D3_{split}_{w}.json')['indices']:
            path=cache_path(out,'stage_'+split,w,i)
            if not committed(path):
                raise ValueError('Stage entry is not committed')
            f=payload(path)
            m=decode(f['meta'])
            obs,meta=blobs(out,split,w,i)
            clean,_=blobs(out,split,'clean',i)
            if meta['key']!=m['key'] or sha(cache_path(out,split,w,i))!=m['observation_sha']:
                raise ValueError('Stage versus input identity differs')
            inventory.append(dict(split=split,weather=w,index=i,key=m['key'],shape=m['shape'],hash=sha(path)))
            if m['case']:
                examples[i].append((w,f,m))
            if split=='validate' and i not in cap:
                continue
            n=len(meta['fixed'])
            ids=np.column_stack([obs['owner'],n+np.arange(len(obs['owner']))]).reshape(-1)
            if not len(ids):
                continue
            x=np.stack([f[key][ids] for key in STAGES],1)
            q=obs['regions'][ids]
            c=clean['regions'][ids]
            out_data.append((x,q,c,ids<n,np.repeat(meta['key'][0],len(ids)),np.repeat(i,len(ids)),np.repeat(w,len(ids))))
    return tuple(np.concatenate(v) for v in zip(*out_data)),examples,inventory


def plot_cases(out,examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    for index,rows in examples.items():
        if len(rows)!=3:
            continue
        fig,axs=plt.subplots(3,4,figsize=(12,9),layout='constrained')
        for row,(w,ff,m) in enumerate(rows):
            s=m['clouds'][0]
            cx,cy=s['box'][:2]
            extent=[cx-7,cx+7,cy-7,cy+7]
            def scatter(ax,pts,**kw):
                p=np.asarray(pts)
                if len(p):
                    ax.scatter(p[:,0],p[:,1],**kw)
            scatter(axs[row,0],s['lidar'],s=2,color='#667987')
            scatter(axs[row,1],s['gspr'],s=3,c=s['r'],cmap='viridis',vmin=0,vmax=1)
            scatter(axs[row,2],s['radar'],s=9,color='#d35223')
            h,width,l,yaw=s['box'][3:]
            corners=np.array([[-l/2,-width/2],[l/2,-width/2],[l/2,width/2],[-l/2,width/2],[-l/2,-width/2]])
            rot=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
            corners=corners@rot+[cx,cy]
            axs[row,3].plot(corners[:,0],corners[:,1],color='black',ls='--',label='Fixed GT')
            for mode,color in [('R0','#467289'),('R1','#d96b27'),('R2','#8f60a9')]:
                boxes=m['predictions'][mode]['boxes']
                p=[b[:4] for b in boxes if np.max(np.abs(np.asarray(b)[:,:2].mean(0)-[cx,cy]))<8]
                paths=[np.asarray([*b,b[0]])[:,:2] for b in p]
                if paths:
                    axs[row,3].add_collection(LineCollection(paths,label=mode,colors=color,linewidths=1))
            axs[row,3].legend(fontsize=7)
            for ax,title in zip(axs[row],('LiDAR','GSPR reliability','Radar','Detections')):
                ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal',title=f'{w} {title}')
        fig.suptitle(f'{rows[0][2]["case"]["kind"]} | frame {index:04d}')
        fig.savefig(folder/f'{index:04d}_points.png',dpi=130)
        plt.close(fig)
        fig,axs=plt.subplots(3,4,figsize=(9,6),layout='constrained')
        for row,(w,ff,m) in enumerate(rows):
            obs,_=blobs(out,'validate',w,index)
            meta=decode(obs['meta'])
            j=next(j for j,g in enumerate(meta['fixed']) if str(g['object_id'])==m['case']['object_id'])
            for ax,key in zip(axs[row],('S2_joint','S3_0','S4_after_0','S5_cls')):
                scale=max(1e-8,max(float(np.max(v[key+'_rms'][j])) for _,v,_ in rows))
                ax.imshow(ff[key+'_rms'][j].reshape(3,3),origin='lower',vmin=0,vmax=scale,cmap='magma')
                ax.set_title(f'{w} {key}',fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.savefig(folder/f'{index:04d}_stages.png',dpi=130)
        plt.close(fig)
    return {p.name:sha(p) for p in sorted(folder.glob('*.png'))}


def summarize(out,smoke):
    (tx,_,_,ty,ts,ti,tw),_,it=arrays(out,'train')
    (vx,l,c,vy,vs,vi,vw),examples,iv=arrays(out,'validate')
    split=a()['split']
    fit=np.isin(ts,split['fit'])
    select=np.isin(ts,split['select']+split['calibrate'])
    cut=read(out/'GSPR_THRESHOLD.json')['threshold']
    groups=group_masks(l[:,0],l[:,3],l[:,16],c[:,0],cut,l[:,9],vw,vi,vs)
    groups['degraded_radar_observed']=groups['degraded']&groups['radar_on']
    groups['reliable_radar_observed']=groups['high_reliability']&groups['radar_on']
    groups['zero_lidar_radar_observed']=groups['no_lidar']&groups['radar_on']
    prob={}
    table={}
    for j,name in enumerate(STAGES):
        p,thr=train_probe(tx[fit,j,:],ty[fit],tx[select,j,:],ty[select],vx[:,j,:])
        prob[name]=p
        table[name]=metrics(vy,p,thr,groups)
    pairs=[(STAGES[0],STAGES[2]),(STAGES[1],STAGES[2]),(STAGES[2],'S3_0'),('S4_head_input','S5_cls')]
    pairs += [(f'S4_before_{j}',f'S4_after_{j}') for j in range(3)]
    changes={f'{b}_minus_{x}':comparison(vy,prob,groups,vs,vi,x,b,smoke) for x,b in pairs}
    figures=plot_cases(out,examples)
    bind(out/'NETWORK_STAGES.json',dict(
        data=dict(train=int(fit.sum()),dev=int(select.sum()),test=len(vy),stages=STAGES),
        metrics=table,contrasts=changes,tensor_inventory=it+iv,figures=figures,
        coordinates='Common ego XY centers with 3x3 box-relative meter offsets. Mean pooling over vehicle slots before attention.',
        probe='12 fixed random projections per stage plus constant missing indicators; same linear classifier at every stage'))
    lines=['# D3 冻结 F0 的阶段探针','',
           'S0/S1 是点柱编码后的鸟瞰图，S2 是 128 通道拼接，S3 和 S4 测量三尺度主干及注意力前后，S5 记录原检测头。'
           '所有位置来自同一目标或匹配背景框，并按训练场景拟合同容量线性探针。'
           '主干后的通道已经混合。阶段上的可读性仅为该探针在该特征采样下的结果。','',
           '| 阶段 | 样本 | ROC-AUC | PR-AUC |','|---|---:|---:|---:|']
    for k,v in table.items():
        z=v.get('all')
        if z and z['auc'] is not None:
            lines.append(f'| {k} | {z["n"]} | {z["auc"]:.4f} | {z["pr"]:.4f} |')
    lines+=['','网络张量尺寸、各场景和稀疏分组对比见 NETWORK_STAGES.json。图中包括前三种模态干预的预测框，以及相同位置三天气的点云和阶段特征幅度。']
    (out/'D3_FUSION_STAGES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('COMPLETE D3',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    q=p.parse_args()
    summarize(root(q.smoke),q.smoke)
