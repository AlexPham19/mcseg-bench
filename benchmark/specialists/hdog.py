"""Multiscale HDoG blob proposal and breast-tissue delineation utilities (Marasinou et al., 2023)."""
import ast,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy import ndimage

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)

def official():
    from skimage import filters
    from skimage.morphology import remove_small_objects,remove_small_holes,binary_erosion,disk
    from skimage.feature import peak_local_max
    from skimage.feature.blob import _prune_blobs
    from skimage.measure import regionprops
    from skimage.util import img_as_float
    import cv2
    if not hasattr(np,'float'):np.float=float
    scope=dict(np=np,ndimage=ndimage,filters=filters,remove_small_objects=remove_small_objects,
        remove_small_holes=remove_small_holes,binary_erosion=binary_erosion,disk=disk,
        peak_local_max=peak_local_max,_prune_blobs=_prune_blobs,regionprops=regionprops,
        img_as_float=img_as_float,cv2=cv2,log=math.log)
    names={'delineate_breast','blob_detector_hdog','hessian_criterion','hessian_negative_definite',
           'hessian','hybrid_approach','overlap_based_combining'}
    path=Path(__file__).with_name('official_image.py')
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==names
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope

def proposals(image):
    import cv2
    f=official()
    blob=f['blob_detector_hdog'](image,min_sigma=1.18,max_sigma=3.1,sigma_ratio=1.6,threshold=.006,overlap=1.,hessian_thr=1.4)
    no_peaks=blob.shape==(0,3)
    if no_peaks:blob=np.zeros_like(image,bool)
    assert blob.shape==image.shape
    breast=f['delineate_breast'](image)
    eroded=cv2.erode(breast.astype(float),cv2.getStructuringElement(cv2.MORPH_RECT,(45,45)))>0
    return blob.astype(bool),breast,blob.astype(bool)&eroded,no_peaks

def candidate_fractions(candidate,prob,taus):
    # Upstream hybrid uses scipy default4-connectivity for candidate identity.
    labels,n=ndimage.label(candidate)
    flat=np.flatnonzero(labels);groups=labels.ravel()[flat];scores=prob.ravel()[flat]
    sizes=np.bincount(groups,minlength=n+1)
    frac=[]
    for tau in taus:
        overlap=np.bincount(groups,weights=(scores>=tau).astype(np.int64),minlength=n+1)
        values=np.divide(overlap,sizes,out=np.zeros(n+1,float),where=sizes>0);values[0]=0
        frac.append(values)
    return labels,np.asarray(frac),sizes

def gate_from_keep(labels,keep):
    keep=keep.copy();keep[0]=False
    return ndimage.binary_fill_holes(keep[labels])

def unpack(z,key,shape):return np.unpackbits(z[key],count=int(np.prod(shape))).reshape(shape).astype(bool)
