"""Reproduce all Assignment 5 measured fields, diagnostics and report plots."""
from pathlib import Path
import csv, hashlib, json, platform, time
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from optical_flow import load_gray, gradients, lucas_kanade, horn_schunck, warp_image, read_pcm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; FIG=ROOT/'site/images'
WINDOWS=[5,9,15,21,31]
LAMBDAS=[.01,.1,1,10,150]
PAIRS={'synth':('synth/synth_000.pgm','synth/synth_001.pgm'),
       'sphere':('sphere/sphere.0.ppm','sphere/sphere.1.ppm'),
       'corridor':('corridor/bt.000.pgm','corridor/bt.001.pgm')}
REQUIRED={'synth':[9,15],'sphere':[15,21],'corridor':[15,21]}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'figure.facecolor':'white','savefig.facecolor':'white'})
MAGNIFICATION=4


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def stats(a,b,ix,iy,it,flow,mask):
    u,v=flow['u'],flow['v']; warped,wvalid=warp_image(b,u,v)
    m=mask&wvalid&np.isfinite(u)&np.isfinite(v)
    if not m.any(): return dict(count=0,baseline_mae=None,warp_mae=None,warp_rmse=None,linear_rms=None,warp_reduction_percent=None)
    baseline=float(np.mean(np.abs(b[m]-a[m]))); diff=warped[m]-a[m]
    mae=float(np.mean(abs(diff)))
    return dict(count=int(m.sum()),baseline_mae=baseline,warp_mae=mae,warp_rmse=float(np.sqrt(np.mean(diff*diff))),linear_rms=float(np.sqrt(np.mean((ix[m]*u[m]+iy[m]*v[m]+it[m])**2))),warp_reduction_percent=100*(1-mae/baseline) if baseline else None)


def epe_stats(flow,ru,rv,mask):
    e=np.hypot(flow['u']-ru,flow['v']-rv)
    m=mask&np.isfinite(e)
    return dict(count=int(m.sum()),epe_mean=float(np.mean(e[m])) if m.any() else None,epe_median=float(np.median(e[m])) if m.any() else None)


def smooth_rms(flow):
    total=0;count=0
    for axis in [0,1]:
        good=np.diff(flow['valid'].astype(int),axis=axis)==0
        lo=[slice(None),slice(None)];lo[axis]=slice(None,-1)
        good &= flow['valid'][tuple(lo)]
        for key in ['u','v']:
            d=np.diff(flow[key],axis=axis)
            total+=np.sum(d[good]**2);count+=good.sum()
    return float(np.sqrt(total/count)) if count else None


def quiver(ax,a,flow,title,step=None):
    h,w=a.shape;step=step or (8 if w<=200 else 10)
    ax.imshow(a,cmap='gray',vmin=0,vmax=1,origin='upper',interpolation='nearest')
    yy,xx=np.mgrid[step//2:h:step,step//2:w:step]
    u,v=flow['u'][yy,xx],flow['v'][yy,xx]
    good=np.isfinite(u)&np.isfinite(v)
    q=ax.quiver(xx[good],yy[good],u[good],v[good],color='#20cbe8',angles='xy',scale_units='xy',scale=1/MAGNIFICATION,width=.0045,headwidth=3.5,headlength=4)
    ax.quiverkey(q,.82,1.045,1,'1 px/frame',coordinates='axes',labelpos='E',fontproperties={'size':8},color='#007e9e')
    ax.set_title(title,pad=29)
    ax.set_xlim(-.5,w-.5);ax.set_ylim(h-.5,-.5)
    ax.set_xlabel('x (pixels)');ax.set_ylabel('y (pixels)')


def save(fig,name):
    fig.savefig(FIG/name,dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'flows').mkdir(exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    records=[];fields={};inputs={};datasets={};common_support={};required_support={};hs_support={}
    refu,refv,refmax=read_pcm(ROOT/'data/sphere/sphere.1.pcm')
    for scene,(p1,p2) in PAIRS.items():
        a,b=load_gray(ROOT/'data'/p1),load_gray(ROOT/'data'/p2);inputs[scene]=(a,b)
        ix,iy,it=gradients(a,b)
        datasets[scene]=dict(shape=list(a.shape),input_files=[p1,p2],sha256=[hashlib.sha256((ROOT/'data'/p).read_bytes()).hexdigest() for p in [p1,p2]],intensity_range=[[float(i.min()),float(i.max())] for i in [a,b]],declared_maxval=65535 if scene=='corridor' else 255)
        for method,params in [('LK',WINDOWS),('HS',LAMBDAS)]:
            for param in params:
                name=f'{scene}-lk-w{param}' if method=='LK' else f'{scene}-hs-l{param:g}'
                start=time.perf_counter()
                flow=lucas_kanade(a,b,(param,param),.01) if method=='LK' else horn_schunck(a,b,param)
                runtime=time.perf_counter()-start
                fields[name]=flow
                m=flow['valid'];mag=np.hypot(flow['u'],flow['v'])
                record=dict(id=name,dataset=scene,method=method,valid_count=int(m.sum()),coverage_percent=float(100*m.mean()),interior_coverage_percent=float(100*m.sum()/flow['interior'].sum()) if method=='LK' else 100.,median_u=float(np.nanmedian(flow['u'])),median_v=float(np.nanmedian(flow['v'])),median_magnitude=float(np.nanmedian(mag)),p95_magnitude=float(np.nanpercentile(mag,95)),max_magnitude=float(np.nanmax(mag)),smoothness_rms=smooth_rms(flow),runtime_seconds=runtime,own_support=stats(a,b,ix,iy,it,flow,m),array_file=f'flows/{name}.npz')
                if method=='LK': record.update(window_size=[param,param],threshold=.01,median_condition=float(np.median(flow['condition'][m])))
                else: record.update({'lambda':param,'solver':flow['diagnostics']})
                if scene=='sphere':
                    record['reference']=dict(valid=epe_stats(flow,refu,refv,m),moving=epe_stats(flow,refu,refv,m&(np.hypot(refu,refv)>.05)))
                records.append(record)
                payload={k:v for k,v in flow.items() if isinstance(v,np.ndarray)}
                np.savez_compressed(OUT/record['array_file'],**payload)
                print(name,record['coverage_percent'],record['own_support']['warp_mae'],flush=True)
        # All ten variants share an identical diagnostic domain, excluding 16
        # boundary pixels and any unsupported or out-of-view estimate.
        common=np.zeros(a.shape,bool);common[16:-16,16:-16]=True
        for rec in records:
            if rec['dataset']!=scene:continue
            flow=fields[rec['id']];_,wv=warp_image(b,flow['u'],flow['v']);common &= flow['valid']&wv
        common_support[scene]=dict(count=int(common.sum()),fraction_of_image_percent=float(100*common.mean()),border_exclusion=16,definition='Intersection of valid and in-bounds forward-warp pixels across all 5 LK and 5 HS runs, inside a fixed 16-pixel border.')
        np.savez_compressed(OUT/f'{scene}-common-support.npz',mask=common)
        required=np.zeros(a.shape,bool); margin=max(REQUIRED[scene])//2+1
        required[margin:-margin,margin:-margin]=True
        hs_common=np.zeros(a.shape,bool);hs_common[16:-16,16:-16]=True
        for rec in records:
            if rec['dataset']!=scene:continue
            flow=fields[rec['id']];_,wv=warp_image(b,flow['u'],flow['v'])
            if rec['method']=='HS' or rec.get('window_size',[0])[0] in REQUIRED[scene]:
                required &= flow['valid']&wv
            if rec['method']=='HS': hs_common &= wv
        required_support[scene]=dict(count=int(required.sum()),fraction_of_image_percent=float(100*required.mean()),border_exclusion=margin,definition='Intersection of the two required LK windows and all five HS runs, including in-bounds warp support and a fixed maximum-window-radius-plus-one border.')
        hs_support[scene]=dict(count=int(hs_common.sum()),fraction_of_image_percent=float(100*hs_common.mean()),border_exclusion=16,definition='Intersection of in-bounds warp support across all five dense HS runs, inside a fixed 16-pixel border.')
        np.savez_compressed(OUT/f'{scene}-required-support.npz',mask=required)
        np.savez_compressed(OUT/f'{scene}-hs-support.npz',mask=hs_common)
        for rec in records:
            if rec['dataset']!=scene:continue
            flow=fields[rec['id']];rec['common_support']=stats(a,b,ix,iy,it,flow,common)
            if rec['method']=='HS' or rec.get('window_size',[0])[0] in REQUIRED[scene]:
                rec['required_support']=stats(a,b,ix,iy,it,flow,required)
                if scene=='sphere':
                    rec['reference'].update(required=epe_stats(flow,refu,refv,required),required_moving=epe_stats(flow,refu,refv,required&(np.hypot(refu,refv)>.05)))
            if rec['method']=='HS': rec['hs_support']=stats(a,b,ix,iy,it,flow,hs_common)
            if scene=='sphere':
                rec['reference'].update(common=epe_stats(flow,refu,refv,common),common_moving=epe_stats(flow,refu,refv,common&(np.hypot(refu,refv)>.05)))
    meta=dict(title='SYDE 671 Assignment 5: Optical flow',author='Moksh Trehan',report_date='2026-12-06',coordinate_convention='Forward displacement from first to second frame; arrays[y,x], u right, v down; pixels/frame.',normalization='PNM declared maxval (synth/sphere 255, corridor 65535); RGB luma 0.299R+0.587G+0.114B, no gamma linearization; no contrast stretch.',derivatives='Ix,Iy = central differences of the mean of the two images with unit pixel spacing (numpy.gradient edge_order=2: second-order one-sided image-boundary differences). It=I2-I1. No pre-smoothing.',lk='Single linearized solve of unnormalized box-summed normal equations; minimum eigenvalue >= 0.01; full-window support only. Rejected pixels are NaN. window_size is [width,height].',hs='Exact handout energy: sum (Ix*u+Iy*v+It)^2 + lambda*sum existing right/down edge differences squared for both components. Natural graph boundaries. lambda is not squared. Zero initialization, matrix-free conjugate gradients with DCT block preconditioner, relative residual tolerance 1e-8, cap5000.',quiver='All arrows use image-coordinate directions and lengths multiplied by 4 only for display. No per-panel normalization; key 1 pixel/frame is 4 image pixels. Invalid LK estimates are omitted.',limitations='No image pyramids, no iterative warping, no post-hoc flow clipping or smoothing. Photometric and linear residuals are consistency diagnostics, not ground-truth accuracy.',sphere_reference='Supplied sphere.1.pcm: PC header, 200x200, max magnitude2.570415; little-endian row-major interleaved u,v float32, no scaling. All 19 PCM files are byte-identical. Format and direction checked using image warp, but original coordinate/temporal metadata unavailable; label as supplied PCM reference, not unqualified ground truth.',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,windows=WINDOWS,lambdas=LAMBDAS)
    result=dict(metadata=meta,datasets=datasets,runs=records,common_support=common_support,required_support=required_support,hs_support=hs_support,sphere_reference=dict(file='data/sphere/sphere.1.pcm',sha256=hashlib.sha256((ROOT/'data/sphere/sphere.1.pcm').read_bytes()).hexdigest(),header_maximum=refmax,decoded_maximum=float(np.max(np.hypot(refu,refv))),moving_threshold=.05,moving_pixel_count=int((np.hypot(refu,refv)>.05).sum())))
    write_json(OUT/'measurements.json',result)
    write_csv(records)
    make_plots(inputs,fields,records,refu,refv)


def write_csv(records):
    """Flatten every diagnostic domain with explicit names and denominators."""
    base=['id','dataset','method','window','lambda','threshold','valid_count','coverage_percent','interior_coverage_percent','median_u','median_v','median_magnitude','p95_magnitude','max_magnitude','smoothness_rms','runtime_seconds']
    metric_keys=['count','baseline_mae','warp_mae','warp_rmse','linear_rms','warp_reduction_percent']
    domains=['own_support','common_support','required_support','hs_support']
    reference_domains=['valid','moving','common','common_moving','required','required_moving']
    solver_keys=['iterations','relative_residual','converged','data_energy','smoothness_energy','total_energy']
    keys=base+[d+'_'+k for d in domains for k in metric_keys]+['solver_'+k for k in solver_keys]+['reference_'+d+'_'+k for d in reference_domains for k in ['count','epe_mean','epe_median']]
    with (OUT/'measurements.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in records:
            row={k:r.get(k) for k in base};row['window']=r.get('window_size',[None])[0]
            for domain in domains:
                row.update({domain+'_'+k:r.get(domain,{}).get(k) for k in metric_keys})
            row.update({'solver_'+k:r.get('solver',{}).get(k) for k in solver_keys})
            for domain in reference_domains:
                row.update({'reference_'+domain+'_'+k:r.get('reference',{}).get(domain,{}).get(k) for k in ['count','epe_mean','epe_median']})
            writer.writerow(row)


def make_plots(inputs,fields,records,refu,refv):
    lookup={r['id']:r for r in records}
    fig,axs=plt.subplots(3,3,figsize=(12,11))
    for row,(scene,(a,b)) in enumerate(inputs.items()):
        for col,im in enumerate([a,b,np.abs(b-a)]):
            ax=axs[row,col];h=ax.imshow(im,cmap='gray' if col<2 else 'magma',vmin=0,vmax=1 if col<2 else .15)
            ax.set_title(f'{scene.upper()} · '+['First frame','Second frame','Absolute difference'][col]);ax.axis('off')
            if col==2:fig.colorbar(h,ax=ax,fraction=.046,pad=.04,label='Normalized intensity')
    fig.suptitle('Supplied image pairs · original resolution · grayscale [0,1]',fontsize=15);fig.tight_layout();save(fig,'sources.png')
    for scene,windows in REQUIRED.items():
        a,_=inputs[scene]
        for w in windows:
            fig,ax=plt.subplots(figsize=(6.7,6.7));name=f'{scene}-lk-w{w}';r=lookup[name]
            quiver(ax,a,fields[name],f'{scene.upper()} · Lucas–Kanade {w}×{w}\nτ = 0.01 · {r["coverage_percent"]:.1f}% of image accepted')
            fig.text(.5,.01,'Arrows enlarged ×4; cyan arrows show computed flow. Blank grid locations are rejected.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.025,1,1));save(fig,f'lk-{scene}-w{w}.png')
    fig,axs=plt.subplots(1,3,figsize=(15,5.6))
    for ax,(scene,(a,b)) in zip(axs,inputs.items()):quiver(ax,a,fields[f'{scene}-hs-l150'],f'{scene.upper()} · Horn–Schunck λ = 150')
    fig.suptitle('Suggested Horn–Schunck baseline · same ×4 arrow magnification',fontsize=15,y=1.01);fig.tight_layout();save(fig,'hs-baseline.png')
    fig,axs=plt.subplots(2,3,figsize=(14,9.7))
    for col,(scene,(a,b)) in enumerate(inputs.items()):
        quiver(axs[0,col],a,fields[f'{scene}-lk-w15'],f'{scene.upper()} · LK 15×15')
        quiver(axs[1,col],a,fields[f'{scene}-hs-l150'],f'{scene.upper()} · HS λ = 150')
    fig.suptitle('Local evidence and global smoothness · display arrows ×4',fontsize=16,y=1.01);fig.tight_layout(h_pad=4);save(fig,'overview.png')
    for scene,(a,b) in inputs.items():
        fig,axs=plt.subplots(2,3,figsize=(13.5,9.5))
        axs[0,0].imshow(a,cmap='gray',vmin=0,vmax=1);axs[0,0].set_title(f'{scene.upper()} · First frame');axs[0,0].axis('off')
        for ax,lam in zip(axs.ravel()[1:],LAMBDAS):
            name=f'{scene}-hs-l{lam:g}';r=lookup[name];quiver(ax,a,fields[name],f'λ = {lam:g} · median |flow| {r["median_magnitude"]:.2f}\nHS-support warp MAE {r["hs_support"]["warp_mae"]:.4f}')
        fig.suptitle(f'{scene.upper()} · Horn–Schunck parameter sweep · arrows ×4',fontsize=15,y=1.01);fig.tight_layout(h_pad=4);save(fig,f'hs-{scene}-lambda.png')
        lk=fields[f'{scene}-lk-w15']; hs=fields[f'{scene}-hs-l150'];common=np.load(OUT/f'{scene}-required-support.npz')['mask']
        fig,axs=plt.subplots(1,4,figsize=(16,4.7))
        maps=[np.abs(b-a),np.abs(warp_image(b,lk['u'],lk['v'])[0]-a),np.abs(warp_image(b,hs['u'],hs['v'])[0]-a),common]
        for ax,im,title in zip(axs,maps,['Before warp','After LK 15×15','After HS λ=150','Required comparison mask']):
            if title.startswith('Required'):ax.imshow(im,cmap='gray',vmin=0,vmax=1)
            else:
                cm=plt.colormaps['magma'].copy();cm.set_bad('#cbd3de');h=ax.imshow(im,cmap=cm,vmin=0,vmax=.15)
            ax.set_title(title);ax.axis('off')
        fig.colorbar(h,ax=axs[:3],shrink=.7,pad=.02,label='Absolute intensity difference [0,1]');fig.suptitle(f'{scene.upper()} · photometric diagnostics (gray = unsupported)',fontsize=14);save(fig,f'residual-{scene}.png')
    fig,axs=plt.subplots(1,3,figsize=(15,4.5))
    colors={'synth':'#195bb0','sphere':'#e38132','corridor':'#56814e'}
    for scene in inputs:
        rs=[lookup[f'{scene}-lk-w{w}'] for w in WINDOWS]
        for ax,key,title in zip(axs,['coverage_percent','warp_mae','median_magnitude'],['Accepted image pixels (%)','Common-support warp MAE','Median flow magnitude (px/frame)']):
            vals=[r['common_support'][key] if key=='warp_mae' else r[key] for r in rs]
            ax.plot(WINDOWS,vals,'o-',label=scene.upper(),color=colors[scene]);ax.set_title(title);ax.set_xlabel('Window side (pixels)');ax.set_xticks(WINDOWS);ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Lucas–Kanade window sweep · fixed eigenvalue threshold 0.01',fontsize=15);fig.tight_layout();save(fig,'window-sweep.png')
    fig,axs=plt.subplots(1,3,figsize=(15,4.5))
    for scene in inputs:
        rs=[lookup[f'{scene}-hs-l{lam:g}'] for lam in LAMBDAS]
        for ax,key,title in zip(axs,['warp_mae','smoothness_rms','median_magnitude'],['HS-support warp MAE','Flow-difference RMS (px/frame)','Median flow magnitude (px/frame)']):
            vals=[r['hs_support'][key] if key=='warp_mae' else r[key] for r in rs]
            ax.semilogx(LAMBDAS,vals,'o-',label=scene.upper(),color=colors[scene]);ax.set_title(title);ax.set_xlabel('λ (coefficient in the handout)');ax.grid(alpha=.2)
    axs[0].legend();fig.suptitle('Horn–Schunck sweep · same derivative and intensity conventions',fontsize=15);fig.tight_layout();save(fig,'hs-sweep.png')
    fig,axs=plt.subplots(2,3,figsize=(13,8))
    for col,(scene,(a,b)) in enumerate(inputs.items()):
        flow=fields[f'{scene}-lk-w15'];lmin=flow['lambda_min'];im=axs[0,col].imshow(np.log10(np.maximum(lmin,1e-6)),cmap='viridis',vmin=-4,vmax=0);axs[0,col].set_title(f'{scene.upper()}\nlog₁₀ minimum eigenvalue');axs[1,col].imshow(flow['valid'],cmap='gray');axs[1,col].set_title('Accepted 15×15 centers (white)',fontsize=10);axs[0,col].axis('off');axs[1,col].axis('off')
    fig.colorbar(im,ax=axs[0,:],shrink=.6,label='log₁₀ λmin(AᵀA) · threshold at −2');fig.suptitle('Local conditioning · unnormalized window sums',fontsize=15);save(fig,'conditioning.png')
    fig,axs=plt.subplots(1,3,figsize=(14,5.3));a,_=inputs['sphere'];ref={'u':refu,'v':refv}
    for ax,flow,title in zip(axs,[ref,fields['sphere-lk-w21'],fields['sphere-hs-l150']],['Supplied PCM reference','LK 21×21','HS λ = 150']):quiver(ax,a,flow,title)
    fig.suptitle('Sphere · supplied PCM reference comparison · arrows ×4',fontsize=15,y=1.01);fig.tight_layout();save(fig,'sphere-reference.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    for scene in inputs:
        r=lookup[f'{scene}-hs-l150'];h=r['solver']['history'];axs[0].semilogy([x['iteration'] for x in h],np.maximum([x['relative_residual'] for x in h],1e-14),'o-',label=scene.upper());axs[1].plot([x['iteration'] for x in h],[x['total_energy']/h[0]['total_energy'] for x in h],'o-',label=scene.upper())
    axs[0].axhline(1e-8,color='gray',ls='--',label='Stopping tolerance');axs[0].set_title('Relative normal-equation residual');axs[1].set_title('Energy / initial energy')
    for ax in axs:ax.set_xlabel('Preconditioned conjugate-gradient iterations');ax.grid(alpha=.2)
    axs[0].legend(fontsize=8);fig.suptitle('Convergence of λ = 150 baselines',fontsize=15);fig.tight_layout();save(fig,'convergence.png')

if __name__=='__main__':main()
