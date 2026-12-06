"""Read-only CSAW-S dataset audit, aggregated outputs only. No model/GPU use."""
import csv
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree

BASE = Path(r'C:/Users/phamq/Downloads/CSAW-S-prepared')
OUT = Path(__file__).resolve().parent
cv2.setNumThreads(2)
CLASSES = ('cancer','gland','muscle','vessels','skin','nodes','object','nipple','tissue','text','unclassified')
CLASS_FILENAMES = {'gland':'mammary_gland','muscle':'pectoral_muscle','vessels':'thick_vessels','nodes':'axillary_lymph_nodes','object':'foreign_object','tissue':'non-mammary_tissue'}

def read(p):
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def scalar(x):
    return float(x) if np.isfinite(x) else None

def describe(v):
    a=np.asarray(v,dtype=float); a=a[np.isfinite(a)]
    if len(a)==0:return {'n':0}
    q=np.quantile(a,[0,.05,.1,.25,.5,.75,.9,.95,.99,1])
    return {'n':len(a), 'mean':float(a.mean()),'sd':float(a.std(ddof=1)) if len(a)>1 else 0,
            'min':q[0], 'p05':q[1],'p10':q[2],'q25':q[3],'median':q[4],'q75':q[5],
            'p90':q[6],'p95':q[7],'p99':q[8],'max':q[9],
            'skew':scalar(stats.skew(a,bias=False)) if len(a)>2 and np.ptp(a)>0 else None}

def shapiro(v):
    a=np.asarray(v,dtype=float);a=a[np.isfinite(a)]
    r=stats.shapiro(a)
    return {'n':len(a),'W':float(r.statistic),'p':float(r.pvalue)}

def share(v, k):
    a=np.sort(np.asarray(v,dtype=float))
    return float(a[-k:].sum()/a.sum()) if a.sum()>0 else None

def gini(v):
    a=np.sort(np.asarray(v,dtype=float));n=len(a)
    return float((2*np.dot(np.arange(1,n+1),a)/(n*a.sum()))-(n+1)/n) if a.sum()>0 else None

def hist_quantile(h,p):
    c=np.cumsum(h); return int(np.searchsorted(c,c[-1]*p,side='left'))

def mask_stats(m,im):
    ys,xs=np.nonzero(m)
    if not len(ys):return [],ys,xs,0
    y0,y1=int(ys.min()),int(ys.max())+1; x0,x1=int(xs.min()),int(xs.max())+1
    n,lab,st,ctr=cv2.connectedComponentsWithStats(np.ascontiguousarray(m[y0:y1,x0:x1]),connectivity=8)
    _,n4=ndimage.label(m[y0:y1,x0:x1])
    coords=ctr[1:]+[x0,y0]
    nearest=cKDTree(coords).query(coords,k=2)[0][:,1] if len(coords)>1 else np.full(len(coords),np.nan)
    out=[]
    for i,(x,y,w,h,area) in enumerate(st[1:],1):
        x,y,w,h,area=map(int,(x,y,w,h,area)); mm=lab[y:y+h,x:x+w]==i
        v=im[y+y0:y+y0+h,x+x0:x+x0+w][mm]
        ya,yb=max(y+y0-5,0),min(y+y0+h+5,im.shape[0]); xa,xb=max(x+x0-5,0),min(x+x0+w+5,im.shape[1])
        blob=np.zeros((yb-ya,xb-xa),np.uint8)
        blob[y+y0-ya:y+y0-ya+h,x+x0-xa:x+x0-xa+w]=mm
        ring=cv2.dilate(blob,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0
        bg=im[ya:yb,xa:xb][ring & (m[ya:yb,xa:xb]==0)]
        contours,_=cv2.findContours(np.ascontiguousarray(mm,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        per=sum(cv2.arcLength(c,True) for c in contours)
        out.append({'area':area,'width':w,'height':h,'aspect':max(w,h)/min(w,h),
                    'extent':area/(w*h),'equiv_diameter':math.sqrt(4*area/math.pi),
                    'nearest':scalar(nearest[i-1]),'mean_intensity':float(v.mean()),
                    'contrast':float(v.mean()-np.median(bg)) if len(bg) else None,
                    'zero_fraction':float(np.mean(v==0)), 'boundary':bool(x+x0==0 or y+y0==0 or x+x0+w==im.shape[1] or y+y0+h==im.shape[0]),
                    'normalized_x':float(coords[i-1,0]/im.shape[1]), 'normalized_y':float(coords[i-1,1]/im.shape[0]),
                    'bbox_max_side':max(w,h),'perimeter_contour':float(per)})
    assert sum(c['area'] for c in out)==len(ys)
    return out,ys,xs,n4

def decode(z,path):
    a=cv2.imdecode(np.frombuffer(z.read(path),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    if a is None:raise ValueError(path)
    return a

def run():
    start=time.time()
    inventory=read(BASE/'inventory.csv');image_index={(r['cohort'],r['case_id']):r for r in inventory if r['kind']=='image'}
    dev=read(BASE/'registered_splits/development.csv'); registered={r['image_id']:r['group_id'] for r in dev}
    roles={};folds={}
    for k in range(1,6):
        t=read(BASE/f'registered_splits/fold_{k}/train.csv'); v=read(BASE/f'registered_splits/fold_{k}/validation.csv')
        a={r['image_id']:r['group_id'] for r in t};b={r['image_id']:r['group_id'] for r in v}
        assert a.keys().isdisjoint(b) and set(a.values()).isdisjoint(b.values()) and a|b==registered
        assert len(set(b.values()))==23
        for i,g in b.items():assert i not in roles;roles[i]=k
        folds[k]=(a,b)
    assert roles.keys()==registered.keys()
    assert len({image_index['development',i]['pixel_sha256'] for i in registered})==len(registered)
    baseline={(r['cohort'],r['case_id'],r['annotator']):r for r in read(BASE/'verification/audit_per_reference.csv')}
    data=[]; components=[]; agreements=[]
    with zipfile.ZipFile(BASE.parent/'CSAW-S.zip') as z:
        names=set(z.namelist())
        pairs=[r for r in inventory if r['cohort']=='development' and r['kind']=='mask']
        for ni,r in enumerate(pairs,1):
            id_=r['case_id']; ir=image_index['development',id_]; fold=roles.get(id_,0)
            im=np.load(BASE/ir['relative_path'],mmap_mode='r',allow_pickle=False)
            m=np.load(BASE/r['relative_path'],mmap_mode='r',allow_pickle=False)
            assert m.shape==im.shape and m.dtype==im.dtype==np.uint8
            cc,ys,xs,n4=mask_stats(m,im)
            fg=len(ys); source=baseline['development',id_,r['annotator']]
            assert int(source['components'])==len(cc) and int(source['fg_pixels'])==fg
            for c in cc:components.append({'case':id_,'group':ir['source_group_id'],'fold':fold,'eligibility':r['benchmark_eligibility'],**c})
            H,W=im.shape; hist=sum((cv2.calcHist([im[i:i+512]],[0],None,[256],[0,256]).ravel().astype(np.int64) for i in range(0,H,512)),start=np.zeros(256,dtype=np.int64))
            assert hist.sum()==H*W
            positive=hist.copy();positive[0]=0
            tiles=int(math.ceil(H/256)*math.ceil(W/256)); positive_tiles=len(set(zip(ys//256,xs//256)))
            row={'case':id_,'group':ir['source_group_id'],'fold':fold,'eligibility':r['benchmark_eligibility'],
                 'h':H,'w':W,'pixels':H*W,'fg':fg,'count':len(cc),'n4':n4,'tiny':sum(c['area']<11 for c in cc),
                 'maxarea':max((c['area'] for c in cc),default=0),'medarea':float(np.median([c['area'] for c in cc])) if cc else None,
                 'nonzero':int(positive.sum()),'zero_frac':hist[0]/(H*W),'sat_frac':hist[255]/(H*W),
                 'nonzero_median':hist_quantile(positive,0.5),'nonzero_p95':hist_quantile(positive,0.95),
                 'tiles':tiles,'pos_tiles':positive_tiles,'local_contrast':float(np.median([c['contrast'] for c in cc if c['contrast'] is not None])) if cc and any(c['contrast'] is not None for c in cc) else None,
                 'img_hash':ir['pixel_sha256']}
            # Raw source masks are independent; no merged classes, no cancer-as-MC relabeling.
            gland=None
            for cls in CLASSES:
                path=r['source_archive_path'].replace('_calcifications.png',f'_{CLASS_FILENAMES.get(cls,cls)}.png')
                assert path in names
                a=decode(z,path);assert a.shape==im.shape
                row[cls+'_area']=int(cv2.countNonZero(a));row[cls+'_overlap']=int(np.count_nonzero(a[ys,xs]))
                if cls=='gland':gland=(a>0)
                if cls=='muscle':
                    breast=gland | (a>0)
                    row['gland_muscle_area']=int(np.count_nonzero(breast));row['gland_muscle_overlap']=int(np.count_nonzero(breast[ys,xs]));del breast,gland
            data.append(row)
            if ni%25==0:print(f'Development masks/images + auxiliary classes: {ni}/{len(pairs)} ({time.time()-start:.0f}s)',flush=True)
        # Separate expert-only agreement audit, using source masks, before any historical correction.
        epairs=defaultdict(dict)
        for r in inventory:
            if r['cohort']=='expert' and r['kind']=='mask':epairs[r['case_id']][r['annotator']]=r
        for id_,ann in epairs.items():
            a=np.load(BASE/ann['annotator_1']['relative_path'],mmap_mode='r');b=np.load(BASE/ann['annotator_2']['relative_path'],mmap_mode='r')
            ap=int(cv2.countNonZero(a));bp=int(cv2.countNonZero(b));inter=int(cv2.countNonZero(cv2.bitwise_and(a,b))); union=ap+bp-inter
            agreements.append({'a':ap,'b':bp,'inter':inter,'union':union,'iou':inter/union if union else None,
                               'dice':2*inter/(ap+bp) if union else None, 'a_cc':int(baseline['expert',id_,'annotator_1']['components']), 'b_cc':int(baseline['expert',id_,'annotator_2']['components'])})
    # Save only aggregate data; private image/group keys remain in memory.
    def cohort(rows,comps):
        pos=[r for r in rows if r['fg']>0]; gs=defaultdict(list)
        for r in rows:gs[r['group']].append(r)
        iv=[r['count'] for r in rows];fv=[r['fg'] for r in rows];av=[c['area'] for c in comps]
        gp=[sum(r['count'] for r in a) for a in gs.values()];gfg=[sum(r['fg'] for r in a) for a in gs.values()]
        def sump(key):return sum(r[key] for r in rows)
        return {'n':len(rows),'groups':len(gs),'positive_images':len(pos),'positive_groups':sum(x>0 for x in gp),
                'all_empty_groups':sum(x==0 for x in gp),'group_image_counts':dict(Counter(len(a) for a in gs.values())),
                'mixed_label_groups':sum(any(r['fg']>0 for r in a) and any(r['fg']==0 for r in a) for a in gs.values()),
                'total_pixels':sump('pixels'),'foreground_pixels':sump('fg'),'foreground_pct':100*sump('fg')/sump('pixels'),
                'nonzero_pixels':sump('nonzero'),'foreground_pct_nonzero':100*sump('fg')/sump('nonzero'),
                'components':len(comps),'components_4_connectivity':sump('n4'),'tiny_lt11':sum(c['area']<11 for c in comps),
                'raw_tiles':sump('tiles'),'positive_tiles':sump('pos_tiles'),'tile_positive_pct':100*sump('pos_tiles')/sump('tiles'),
                'geometry':dict(Counter(f"{r['h']} x {r['w']}" for r in rows)),
                'count_all':describe(iv),'count_positive':describe([r['count'] for r in pos]),'fg_all':describe(fv),'fg_positive':describe([r['fg'] for r in pos]),
                'group_counts':describe(gp),'group_fg':describe(gfg),'components_area':describe(av),
                'component_size_bins':{label:sum(lo<=a<=hi for a in av) for label,lo,hi in [('1',1,1),('2-5',2,5),('6-10',6,10),('11-25',11,25),('26-50',26,50),('51-100',51,100),('101-250',101,250),('251-500',251,500),('501-1000',501,1000),('>1000',1001,float('inf'))]},
                'component_pixel_bins':{label:sum(a for a in av if lo<=a<=hi) for label,lo,hi in [('1',1,1),('2-5',2,5),('6-10',6,10),('11-25',11,25),('26-50',26,50),('51-100',51,100),('101-250',101,250),('251-500',251,500),('501-1000',501,1000),('>1000',1001,float('inf'))]},
                'area_diameter':describe([c['equiv_diameter'] for c in comps]),'aspect':describe([c['aspect'] for c in comps]), 'extent':describe([c['extent'] for c in comps]),
                'nearest':describe([c['nearest'] for c in comps if c['nearest'] is not None]),'nearest_le_50':sum(c['nearest'] is not None and c['nearest']<=50 for c in comps),
                'component_local_contrast':describe([c['contrast'] for c in comps if c['contrast'] is not None]),'contrast_nonpositive':sum(c['contrast'] is not None and c['contrast']<=0 for c in comps),
                'component_intensity':describe([c['mean_intensity'] for c in comps]),'component_any_zero':sum(c['zero_fraction']>0 for c in comps),'component_boundary':sum(c['boundary'] for c in comps),
                'component_bbox_gt256':sum(c['bbox_max_side']>256 for c in comps),
                'component_bbox_gt64':sum(c['bbox_max_side']>64 for c in comps),
                'image_zero_frac':describe([r['zero_frac'] for r in rows]), 'image_nonzero_median':describe([r['nonzero_median'] for r in rows]),'image_nonzero_p95':describe([r['nonzero_p95'] for r in rows]),
                'image_positive_mask_fraction':describe([100*r['fg']/r['pixels'] for r in pos]),'fg_gini':gini(fv),'count_gini':gini(iv),
                'top10_images_count_share':share(iv,10),'top10_images_fg_share':share(fv,10),'top10pct_groups_count_share':share(gp,max(1,math.ceil(.1*len(gs)))),
                'top10pct_groups_fg_share':share(gfg,max(1,math.ceil(.1*len(gs)))), 'top5_components_fg_share':share(av,5),
                'count_overdispersion':float(np.var(iv,ddof=1)/np.mean(iv)),'shapiro_count_groups':shapiro(gp),'shapiro_fg_groups':shapiro(gfg),
                'shapiro_log1p_count_groups':shapiro(np.log1p(gp)), 'shapiro_log1p_fg_groups':shapiro(np.log1p(gfg)),
                'label_classes':{c:{'nonempty_images':sum(r[c+'_area']>0 for r in rows),'pixels':sump(c+'_area'),'calcification_overlap_pixels':sump(c+'_overlap'),
                                   'positive_images_with_mc_overlap':sum(r[c+'_overlap']>0 for r in rows)} for c in CLASSES+('gland_muscle',)},
                'correlation_fg_count':float(stats.spearmanr(fv,iv).statistic),
                'correlation_fg_count_positive_only':float(stats.spearmanr([r['fg'] for r in pos],[r['count'] for r in pos]).statistic)}
    def subset(key, pred):
        a=[r for r in data if pred(r)];i={r['case'] for r in a};cc=[c for c in components if c['case'] in i];return cohort(a,cc)
    reg=[r for r in data if r['fold']];regcomp=[c for c in components if c['fold']]
    cohorts={k:subset(k,p) for k,p in [('registered',lambda r:r['fold']>0),('source_full',lambda r:True),('outside60',lambda r:r['eligibility']=='outside_registered_development'),('excluded15',lambda r:r['eligibility']=='excluded_expert_linked'),('excluded75',lambda r:r['fold']==0)]}
    per_fold=[{'fold':k,'dev':subset(k,lambda r:r['fold']==k),'train':subset(k,lambda r:r['fold']>0 and r['fold']!=k)} for k in range(1,6)]
    involved={r['group'] for r in reg}; outside={r['group'] for r in data if not r['fold']}
    gs=defaultdict(list)
    for r in reg:gs[r['group']].append(r)
    # Group-level randomization diagnostic: equal group counts, not changing registered splits.
    group_matrix=np.array([[len(a),sum(r['fg']>0 for r in a),sum(r['count'] for r in a),sum(r['fg'] for r in a)] for a in gs.values()])
    actual=np.array([group_matrix[[i for i,a in enumerate(gs.values()) if a[0]['fold']==k]].sum(0) for k in range(1,6)])
    rng=np.random.default_rng(20261024);sims=np.array([group_matrix[rng.permutation(len(gs))].reshape(5,23,4).sum(axis=1) for _ in range(10000)])
    obs_range=np.ptp(actual,axis=0);sim_ranges=np.ptp(sims,axis=1)
    randomization={key:{'actual_range':int(obs_range[i]),'random_median_range':float(np.median(sim_ranges[:,i])), 'fraction_random_range_ge_actual':float(np.mean(sim_ranges[:,i]>=obs_range[i]))} for i,key in enumerate(['images','positive_images','components','foreground_pixels'])}
    exp={'images':len(agreements),'both_empty':sum(a['union']==0 for a in agreements),'both_positive':sum(a['a']>0 and a['b']>0 for a in agreements),'one_positive_only':sum((a['a']>0)!=(a['b']>0) for a in agreements),
         'annotator1_positive':sum(a['a']>0 for a in agreements),'annotator2_positive':sum(a['b']>0 for a in agreements),
         'annotator1_components':sum(a['a_cc'] for a in agreements),'annotator2_components':sum(a['b_cc'] for a in agreements),
         'mean_iou_union_positive':describe([a['iou'] for a in agreements if a['iou'] is not None]),'mean_iou_both_positive':describe([a['iou'] for a in agreements if a['a']>0 and a['b']>0]),
         'pooled_iou':sum(a['inter'] for a in agreements)/sum(a['union'] for a in agreements),'note':'Raw source expert masks, not the corrected historical annotator B; descriptive independent test cohort.'}
    result={'cohorts':cohorts,'folds':per_fold,'source_group_overlap_registered_excluded':len(involved&outside),'randomization':randomization,'expert_source_agreement':exp,'seconds':time.time()-start}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    # Only anonymous distributions in figures (no image/group IDs, no medical images).
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'figure.dpi':140,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,3,figsize=(14,8.3),layout='constrained')
    a=ax.ravel();counts=np.array([r['count'] for r in reg]); fg=np.array([r['fg'] for r in reg]);areas=np.array([c['area'] for c in regcomp]);pos=counts>0
    a[0].hist(counts,bins=[-.5,.5,1.5,3.5,5.5,10.5,20.5,40.5,80.5,160.5,320.5],color='#4477aa');a[0].set_xscale('symlog',linthresh=1);a[0].set(title='A. Annotated component count per image',xlabel='8-connected components (symlog)',ylabel='Images')
    a[1].hist(areas,bins=np.geomspace(1,areas.max()+1,28),color='#228833');a[1].set_xscale('log');a[1].set(title='B. Component area (native pixel grid)',xlabel='Area (pixels; log)',ylabel='Components')
    a[2].hist(fg[pos],bins=np.geomspace(max(1,fg[pos].min()),fg.max()+1,24),color='#aa3377');a[2].set_xscale('log');a[2].set(title='C. Foreground area in positive images',xlabel='Foreground pixels (log)',ylabel='Images')
    for v,c,label in [(counts,'#4477aa','Components'),(fg,'#aa3377','Foreground pixels')]:
        y=np.r_[0,np.cumsum(np.sort(v))/v.sum()];a[3].plot(np.linspace(0,1,len(y)),y,label=label,color=c,lw=2)
    a[3].plot([0,1],[0,1],'--',color='gray');a[3].legend();a[3].set(title='D. Concentration across images (Lorenz)',xlabel='Fraction of images (ascending)',ylabel='Fraction of target mass')
    sizes=np.arange(1,6);positive_n=[f['dev']['positive_images'] for f in per_fold];empty=[f['dev']['n']-f['dev']['positive_images'] for f in per_fold]
    a[4].bar(sizes,positive_n,label='Annotated positive',color='#4477aa');a[4].bar(sizes,empty,bottom=positive_n,label='Empty reference',color='#bbbbbb');a[4].set(title='E. Validation images per fold',xlabel='Fold',ylabel='Images',xticks=sizes);a[4].legend(fontsize=9)
    a[5].bar(sizes,[f['dev']['components'] for f in per_fold],color='#228833');a[5].set(title='F. Fold target load',xlabel='Fold',ylabel='Components',xticks=sizes)
    t=a[5].twinx();t.plot(sizes,[f['dev']['foreground_pixels'] for f in per_fold],color='#aa3377',marker='o',lw=2);t.set_ylabel('Foreground pixels',color='#aa3377')
    fig.suptitle('CSAW-S benchmark pool | 237 mammograms, 115 registered groups',fontsize=17,fontweight='bold')
    fig.savefig(OUT/'distribution.png',bbox_inches='tight',dpi=190);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained');a=axes
    labels=['Registered\n237','Other\n60','Expert-linked\n15'];keys=['registered','outside60','excluded15'];xx=np.arange(3)
    a[0].bar(xx,[100*cohorts[k]['positive_images']/cohorts[k]['n'] for k in keys],color=['#4477aa','#bbbbbb','#cc6677']);a[0].set(title='A. Label-positive image rate',ylabel='Percent',xticks=xx,xticklabels=labels,ylim=(0,100))
    a[1].bar(xx,[cohorts[k]['components']/cohorts[k]['n'] for k in keys],color=['#4477aa','#bbbbbb','#cc6677']);a[1].set(title='B. Components per image (mean)',ylabel='8CC',xticks=xx,xticklabels=labels)
    for key,color in zip(keys,['#4477aa','#999999','#cc6677']):
        aa=np.sort([c['area'] for c in components if c['eligibility']=={'registered':'registered_development','outside60':'outside_registered_development','excluded15':'excluded_expert_linked'}[key]])
        a[2].step(aa,np.arange(1,len(aa)+1)/len(aa),label=key,color=color,where='post')
    a[2].set_xscale('log');a[2].set(title='C. Component-area distribution',xlabel='Pixels (log)',ylabel='Empirical CDF');a[2].legend(fontsize=9)
    fig.suptitle('Selection effects: registered vs excluded source development images',fontsize=15,fontweight='bold');fig.savefig(OUT/'selection.png',dpi=190,bbox_inches='tight');plt.close(fig)
    print(f'Complete in {time.time()-start:.1f}s; wrote aggregate JSON and figures.',flush=True)

if __name__=='__main__':run()
