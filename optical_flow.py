"""Single-scale Lucas-Kanade and the handout's discrete Horn-Schunck model.

Coordinates: arrays [y,x]; u is rightward and v downward, in pixels/frame.
No optical-flow library, pyramid, smoothing or iterative image warping is used.
"""
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, map_coordinates
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import LinearOperator, cg


def _pnm_header(path):
    """Read PNM magic, dimensions and declared maximum, including comments."""
    tokens = []
    with open(path, 'rb') as f:
        while len(tokens) < 4:
            line = f.readline()
            if not line:
                raise ValueError('Incomplete PNM header')
            tokens.extend(line.split(b'#', 1)[0].split())
    return tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])


def load_gray(path):
    """Decode original precision and divide by PNM maxval; RGB Rec.601 luma.

    In particular corridor PGM samples are 16-bit and divided by 65535.
    No per-image min/max stretch or RGB gamma linearization is applied.
    """
    with open(path, 'rb') as f:
        def token():
            value = bytearray()
            while True:
                c = f.read(1)
                if not c:
                    raise ValueError('Incomplete PNM header')
                if c == b'#':
                    f.readline()
                elif not c.isspace():
                    value.extend(c)
                    break
            while True:
                c = f.read(1)
                if not c or c.isspace():
                    if c == b'\r':
                        pos = f.tell()
                        if f.read(1) != b'\n': f.seek(pos)
                    return bytes(value)
                value.extend(c)
        magic, width, height, maxval = token(), int(token()), int(token()), int(token())
        if magic not in (b'P5', b'P6') or not 0 < maxval <= 65535:
            raise ValueError('Expected binary P5/P6 image with maxval <= 65535')
        channels = 3 if magic == b'P6' else 1
        raw = f.read()
        dtype = np.dtype('>u2' if maxval > 255 else 'u1')
        if len(raw) != width*height*channels*dtype.itemsize:
            raise ValueError('PNM payload size disagrees with header')
        a = np.frombuffer(raw, dtype=dtype).astype(np.float64)
        a = a.reshape(height, width, channels) if channels == 3 else a.reshape(height, width)
    if a.ndim == 3:
        a = a @ np.array([0.299, 0.587, 0.114])
    return a / maxval


def _inputs(I1, I2):
    a, b = np.asarray(I1, dtype=float), np.asarray(I2, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 3:
        raise ValueError('Images must be equal-size 2D arrays, at least 3x3')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Images must be finite')
    return a, b


def gradients(I1, I2):
    """Central spatial derivative of (I1+I2)/2; temporal difference I2-I1.

    Unit pixel/frame spacings. Second-order one-sided derivatives at the
    outermost image boundary (numpy.gradient edge_order=2).
    """
    a, b = _inputs(I1, I2)
    Iy, Ix = np.gradient((a+b)*0.5, edge_order=2)
    return Ix, Iy, b-a


def lucas_kanade(I1, I2, window_size=(15, 15), threshold=0.01):
    """Local constant-flow least squares; unnormalized A.T @ A eigen test.

    window_size=(width,height), odd positive sizes. Only full windows are
    accepted. Rejected/border u,v are NaN, never silently zero motion.
    """
    Ix, Iy, It = gradients(I1, I2)
    width, height = map(int, window_size)
    if width < 1 or height < 1 or width % 2 != 1 or height % 2 != 1:
        raise ValueError('Window dimensions must be positive and odd')
    if width > Ix.shape[1] or height > Ix.shape[0] or threshold < 0:
        raise ValueError('Invalid window or threshold')
    def box(a):
        return uniform_filter(a, size=(height,width), mode='constant')*(height*width)
    xx, xy, yy = box(Ix*Ix), box(Ix*Iy), box(Iy*Iy)
    xt, yt = box(Ix*It), box(Iy*It)
    discriminant = np.hypot(xx-yy, 2*xy)
    lmin = np.maximum(0, (xx+yy-discriminant)*0.5)
    lmax = np.maximum(0, (xx+yy+discriminant)*0.5)
    det = xx*yy-xy*xy
    interior = np.zeros(Ix.shape, dtype=bool)
    ry, rx = height//2, width//2
    interior[ry:Ix.shape[0]-ry, rx:Ix.shape[1]-rx] = True
    valid = interior & (lmin >= threshold) & (det > np.finfo(float).eps*lmax*lmax)
    u, v = np.full(Ix.shape,np.nan), np.full(Ix.shape,np.nan)
    u[valid] = (xy[valid]*yt[valid]-yy[valid]*xt[valid])/det[valid]
    v[valid] = (xy[valid]*xt[valid]-xx[valid]*yt[valid])/det[valid]
    cond = np.full(Ix.shape,np.inf)
    np.divide(lmax,lmin,out=cond,where=lmin>0)
    return dict(u=u,v=v,valid=valid,lambda_min=lmin,condition=cond,interior=interior)


def optical_flow(I1, I2, windowSize, threshold=0.01):
    """Assignment-compatible interface; windowSize stores width then height."""
    r = lucas_kanade(I1, I2, windowSize, threshold)
    return r['u'], r['v']


def graph_laplacian(a):
    """D.T D for existing right/down edges, with natural image boundaries."""
    out = np.zeros_like(a)
    dx = a[..., :, 1:] - a[..., :, :-1]
    dy = a[..., 1:, :] - a[..., :-1, :]
    out[..., :, :-1] -= dx
    out[..., :, 1:] += dx
    out[..., :-1, :] -= dy
    out[..., 1:, :] += dy
    return out


def hs_energy(Ix,Iy,It,u,v,lam):
    data = float(np.sum((Ix*u+Iy*v+It)**2))
    smooth = float(sum(np.sum(np.diff(a,axis=k)**2) for a in (u,v) for k in (0,1)))
    return dict(data_energy=data,smoothness_energy=smooth,total_energy=data+lam*smooth)


def horn_schunck(I1,I2,lam=150,tol=1e-8,maxiter=5000):
    """Minimize sum residual^2 + lam * sum existing-neighbor differences^2.

    Uses our matrix-free normal operator and a DCT block preconditioner with
    SciPy's generic conjugate-gradient solver. lam is the coefficient printed
    in the handout, not its square. The preconditioner changes convergence,
    not the objective. Both components start at zero.
    """
    if lam <= 0 or tol <= 0 or maxiter < 1:
        raise ValueError('lam, tol and maxiter must be positive')
    started = time.perf_counter()
    Ix,Iy,It = gradients(I1,I2)
    h,w = Ix.shape
    def matvec(z):
        q=z.reshape(2,h,w)
        r=Ix*q[0]+Iy*q[1]
        return (np.stack((Ix*r,Iy*r))+lam*graph_laplacian(q)).ravel()
    rhs = -np.stack((Ix*It,Iy*It)).ravel()
    frequencies = (2-2*np.cos(np.pi*np.arange(h)/h))[:,None]+(2-2*np.cos(np.pi*np.arange(w)/w))[None,:]
    xx,xy,yy = float(np.mean(Ix*Ix)),float(np.mean(Ix*Iy)),float(np.mean(Iy*Iy))
    ridge = max((xx+yy)*1e-10, 1e-12)
    a,c = xx+ridge+lam*frequencies, yy+ridge+lam*frequencies
    det = a*c-xy*xy
    # The tiny diagonal regularization and determinant floor act only in the
    # preconditioner, including globally rank-deficient diagnostic inputs.
    # The normal operator/objective has no added ridge.
    det = np.maximum(det, np.finfo(float).eps*np.maximum(a*c,1e-16))
    def precondition(z):
        f=dctn(z.reshape(2,h,w),axes=(-2,-1),norm='ortho')
        q=np.stack(((c*f[0]-xy*f[1])/det,(a*f[1]-xy*f[0])/det))
        return idctn(q,axes=(-2,-1),norm='ortho').ravel()
    A=LinearOperator((2*h*w,2*h*w),matvec=matvec,dtype=float)
    M=LinearOperator(A.shape,matvec=precondition,dtype=float)
    bnorm=np.linalg.norm(rhs)
    history=[dict(iteration=0,relative_residual=1.0 if bnorm else 0.0,**hs_energy(Ix,Iy,It,np.zeros_like(Ix),np.zeros_like(Ix),lam))]
    iterations=0
    def callback(z):
        nonlocal iterations
        iterations+=1
        if iterations == 1 or iterations%10==0:
            u,v=z.reshape(2,h,w)
            history.append(dict(iteration=iterations,relative_residual=float(np.linalg.norm(matvec(z)-rhs)/bnorm),**hs_energy(Ix,Iy,It,u,v,lam)))
    z,info=cg(A,rhs,M=M,rtol=tol,atol=0,maxiter=maxiter,callback=callback)
    u,v=z.reshape(2,h,w)
    relres=float(np.linalg.norm(matvec(z)-rhs)/bnorm) if bnorm else 0.0
    final=dict(iteration=iterations,relative_residual=relres,**hs_energy(Ix,Iy,It,u,v,lam))
    if history[-1]['iteration'] != iterations: history.append(final)
    else: history[-1]=final
    diagnostics=dict(iterations=iterations,info=int(info),converged=bool(info==0 and relres <= max(2*tol,1e-12)),relative_residual=relres,tolerance=tol,maxiter=maxiter,runtime_seconds=time.perf_counter()-started,history=history,**hs_energy(Ix,Iy,It,u,v,lam))
    return dict(u=u,v=v,valid=np.ones((h,w),dtype=bool),diagnostics=diagnostics)


def warp_image(I2,u,v):
    """Backward sampling for forward flow: I2(y+v,x+u), bilinear."""
    y,x=np.indices(I2.shape,dtype=float)
    valid=np.isfinite(u)&np.isfinite(v)&(x+u>=0)&(x+u<=I2.shape[1]-1)&(y+v>=0)&(y+v<=I2.shape[0]-1)
    warped=map_coordinates(I2,[np.where(valid,y+v,0),np.where(valid,x+u,0)],order=1,mode='nearest',prefilter=False)
    warped[~valid]=np.nan
    return warped,valid


def read_pcm(path):
    """Read supplied PC float-pair file; max-magnitude header is not a scale.

    For this supplied sphere archive: little-endian interleaved float32 u,v
    in row order. Direction/row orientation were checked by image warping;
    original dataset coordinate documentation was not available.
    """
    with open(path,'rb') as f:
        if f.readline().strip()!=b'PC': raise ValueError('Expected PC file')
        w,h=map(int,f.readline().split())
        maximum=float(f.readline())
        raw=f.read()
    if len(raw)!=h*w*8: raise ValueError('Unexpected PCM payload size')
    flow=np.frombuffer(raw,dtype='<f4').reshape(h,w,2).astype(float)
    return flow[...,0],flow[...,1],maximum
