import os, math, csv
from pathlib import Path
import numpy as np
from scipy.fftpack import dct, idct
from scipy.sparse.linalg import cg, LinearOperator
from imageio.v2 import imread, imwrite
import matplotlib.pyplot as plt
from PIL import Image


SIZE = 256
EPS = 1e-6
SNR_DB = 30.0
ADD_NOISE = True
RATES = (0.2,0.3,0.5)
PS = (0.3,0.4,0.5)
LAMBDAS = (1e-4,1e-3,1e-2,1e-1,1.0)
TOL_MM = 1e-4
TOL_CG = 1e-6
MAX_MM = 60
MAX_CG = 300
DET_R = 0.3
DET_P = 0.4
SEED = 0
OUT_ROOT = "outputs"

def dct2(x): return dct(dct(x,axis=0,norm="ortho"),axis=1,norm="ortho")
def idct2(c): return idct(idct(c,axis=0,norm="ortho"),axis=1,norm="ortho")

def gray01(im):
    if im.ndim==3:
        im = im[...,:3].astype(np.float64)
        im = 0.2989*im[...,0] + 0.5870*im[...,1] + 0.1140*im[...,2]
    else:
        im = im.astype(np.float64)
    if im.max()>1.5: im/=255.0
    im = np.clip(im,0,1)
    return im

def resize_to(im,size):
    if im.shape[0]==size and im.shape[1]==size:
        return im
    try:
        q = Image.fromarray((im*255).astype(np.uint8))
        q = q.resize((size,size),Image.BICUBIC)
        out = np.asarray(q).astype(np.float64)/255.0
        return out
    except Exception:
        h = im.shape[0]; w = im.shape[1]; s = min(h,w,size)
        c = im[(h-s)//2:(h+s)//2,(w-s)//2:(w+s)//2]
        if c.shape!=(size,size):
            out = np.zeros((size,size),dtype=np.float64)
            out[:c.shape[0],:c.shape[1]] = c
            return out
        else:
            return c

def load_img(p):
    raw = imread(p)
    g = gray01(raw)
    res = resize_to(g,SIZE)
    return res

def save_img(p,arr):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    arr2 = np.clip(arr,0,1)
    imwrite(Path(p).as_posix(),(arr2*255).astype(np.uint8))

def rand_mask(shape,r,rng):
    n = shape[0]*shape[1]
    k = int(round(r*n))
    idx = rng.permutation(n)
    m = np.zeros(n,dtype=np.float64)
    m[idx[:k]] = 1.0
    m2 = m.reshape(shape)
    return m2

def add_noise(meas,mask,snr_db,rng):
    sig = mask*meas
    nrm = np.linalg.norm(sig)
    if nrm<1e-12:
        return meas
    target = nrm/(10.0**(snr_db/20.0))
    noise = rng.standard_normal(meas.shape)*mask
    n2 = np.linalg.norm(noise)+1e-12
    noise = noise*(target/n2)
    noisy = meas+noise
    return noisy

def psnr(xh,xt):
    n = xt.size
    peak = float(np.max(xt))
    rmse = np.linalg.norm(xt-xh)/math.sqrt(n)
    return 20.0*math.log10(peak/(rmse+1e-12))

def relerr(xh,xt):
    return float(np.linalg.norm(xh-xt)/(np.linalg.norm(xt)+1e-12))

def obj(x,m_obs,mask,lam,p,eps):
    d = np.sum((mask*x-m_obs)**2)
    y = dct2(x)
    pr = np.sum((eps+y*y)**p)
    return float(d+lam*pr)

def mmcg(m_obs,mask,lam,p,eps,tol_mm,tol_cg,max_mm,max_cg,x0=None):
    M = mask.astype(np.float64)
    x = m_obs.copy() if x0 is None else x0.copy()
    shp = x.shape; b = m_obs.ravel()
    J_vals=[]; rels=[]; cg_steps=[]
    for _ in range(max_mm):
        yk = dct2(x)
        wk = p*(eps+yk*yk)**(p-1.0)
        def mv(zf):
            z = zf.reshape(shp)
            return (M*z + lam*idct2(wk*dct2(z))).ravel()
        A = LinearOperator((x.size,x.size),matvec=mv,dtype=np.float64)
        counter={"n":0}
        def cb(_): counter["n"]+=1
        x_new_flat,_ = cg(A,b,x0=x.ravel(),rtol=tol_cg,atol=0.0,maxiter=max_cg,callback=cb)
        x_new = x_new_flat.reshape(shp)
        rel = np.linalg.norm(x_new-x)/(np.linalg.norm(x)+1e-12)
        J_vals.append(obj(x_new,m_obs,M,lam,p,eps))
        rels.append(float(rel))
        cg_steps.append(counter["n"])
        x = x_new
        if rel<tol_mm: break
    return x,{"J":J_vals,"rel":rels,"cg_iters":cg_steps}

def hist_plot(pth,x0,xh,bins=100):
    Path(pth).parent.mkdir(parents=True,exist_ok=True)
    y0 = np.abs(dct2(x0)).ravel(); y1 = np.abs(dct2(xh)).ravel()
    plt.figure(); plt.hist(y0,bins=bins,alpha=0.55,label="zero-filled |DCT|")
    plt.hist(y1,bins=bins,alpha=0.55,label="recon |DCT|")
    plt.yscale("log"); plt.xlabel("|DCT coefficient|"); plt.ylabel("count (log)")
    plt.legend(); plt.tight_layout(); plt.savefig(Path(pth).as_posix(),dpi=200); plt.close()

def psnr_plot(pth,lams,vals):
    Path(pth).parent.mkdir(parents=True,exist_ok=True)
    plt.figure(); plt.semilogx(lams,vals,marker="o")
    plt.xlabel(r"$\lambda$"); plt.ylabel("PSNR (dB)")
    plt.grid(True,which="both"); plt.tight_layout()
    plt.savefig(Path(pth).as_posix(),dpi=200); plt.close()

def conv_plot(pth,logs):
    Path(pth).parent.mkdir(parents=True,exist_ok=True)
    it = np.arange(1,len(logs["J"])+1)
    plt.figure(); plt.plot(it,logs["J"],marker="o"); plt.xlabel("MM iter"); plt.ylabel(r"$J$")
    plt.grid(True); plt.tight_layout(); plt.savefig(Path(pth).as_posix(),dpi=200); plt.close()
    plt.figure(); plt.semilogy(it,logs["rel"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("rel change")
    plt.grid(True,which="both"); plt.tight_layout()
    plt.savefig((Path(pth).parent/(Path(pth).stem+"_rel.png")).as_posix(),dpi=200); plt.close()
    plt.figure(); plt.plot(it,logs["cg_iters"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("CG iters")
    plt.grid(True); plt.tight_layout()
    plt.savefig((Path(pth).parent/(Path(pth).stem+"_cg.png")).as_posix(),dpi=200); plt.close()

def run_one(name,x_true,cfg,rng):
    out = Path(cfg["root"])/name
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in cfg["rates"]:
        print("rate",r)
        msk = rand_mask(x_true.shape,r,rng)
        save_img(out/f"mask_r{r}.png",msk)
        m_obs = msk*x_true
        if cfg["noise"]:
            m_obs = add_noise(m_obs,msk,cfg["snr"],rng)
        x0 = m_obs.copy()
        for pval in cfg["ps"]:
            print("  p",pval)
            ps_list=[]
            best_ps=-np.inf; best_lam=None; best_x=None; best_logs=None; best_rel=None
            xin = x0
            for lam in cfg["lams"]:
                print("    lam",lam)
                xh,logs = mmcg(m_obs,msk,lam,pval,EPS,TOL_MM,TOL_CG,MAX_MM,MAX_CG,x0=xin)
                xin = xh
                pscore = psnr(xh,x_true)
                rel = relerr(xh,x_true)
                ps_list.append(pscore)
                save_img(out/f"rec_r{r}_p{pval}_lam{lam:.2e}.png",xh)
                save_img(out/f"residual_r{r}_p{pval}_lam{lam:.2e}.png",np.abs(x_true-xh))
                if pscore>best_ps:
                    best_ps = pscore; best_lam = lam; best_x = xh; best_logs = logs; best_rel = rel
            lam_star = best_lam; x_star = best_x
            save_img(out/f"rec_r{r}_p{pval}_bestlam{lam_star:.2e}.png",x_star)
            save_img(out/f"residual_r{r}_p{pval}.png",np.abs(x_true-x_star))
            hist_plot(out/f"dct_hist_r{r}_p{pval}.png",x0,x_star)
            if abs(r-DET_R)<1e-12 and abs(pval-DET_P)<1e-12:
                psnr_plot(out/f"psnr_vs_lambda_r{r}_p{pval}.png",list(cfg["lams"]),ps_list)
                conv_plot(out/f"convergence_r{r}_p{pval}.png",best_logs)
            rows.append((name,r,pval,lam_star,best_ps,best_rel))
            print(f"[{name}] r={r}, p={pval} -> best λ={lam_star:.2e}, PSNR={best_ps:.2f}")
    return rows

def main():
    rng = np.random.default_rng(SEED)
    Path(OUT_ROOT).mkdir(parents=True,exist_ok=True)
    cfg={"rates":RATES,"ps":PS,"lams":LAMBDAS,"noise":ADD_NOISE,"snr":SNR_DB,"root":OUT_ROOT}
    imgs=[("cameraman","cameraman.tif"),("barbara","barbara.tif")]
    all_rows=[]
    for nm,pth in imgs:
        if not Path(pth).exists(): raise FileNotFoundError(pth)
        xt = load_img(pth)
        all_rows.extend(run_one(nm,xt,cfg,rng))
    summary = Path(OUT_ROOT)/"summary.csv"
    with open(summary,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["image","r","p","best_lambda","best_psnr_db","rel_l2"]); w.writerows(all_rows)
    print("Saved summary to",summary.as_posix())

if __name__=="__main__":
    main()

