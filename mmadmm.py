import csv, math
from pathlib import Path
import numpy as np
from scipy.fftpack import dct, idct
from imageio.v2 import imread, imwrite
from PIL import Image
import matplotlib.pyplot as plt

# fixed knobs (proj2)
SIZE = 256
EPS = 1e-6
SNR_DB = 30.0
ADD_NOISE = True
RATES = (0.2,0.3,0.5)
PS = (0.5,0.7,0.9)   # doubled from proj1
LAMBDAS = (1e-4,1e-3,1e-2,1e-1,1.0)
TOL_MM = 1e-3
MAX_MM = 40
RHO = 1.0
TOL_ADMM = 1e-4
MAX_ADMM = 400
DET_R = 0.3
DET_P = 0.7
SEED = 0
OUT_ROOT = "outputs_admm"

def dct2(x):
    return dct(dct(x,axis=0,norm="ortho"),axis=1,norm="ortho")
def idct2(c):
    return idct(idct(c,axis=0,norm="ortho"),axis=1,norm="ortho")

def to_gray(im):
    if im.ndim==3:
        im = im[...,:3].astype(np.float64)
        im = 0.2989*im[...,0] + 0.5870*im[...,1] + 0.1140*im[...,2]
    else:
        im = im.astype(np.float64)
    if im.max()>1.5: im/=255.0
    return np.clip(im,0,1)

def resize_to(im,size):
    if im.shape[0]==size and im.shape[1]==size: return im
    try:
        q = Image.fromarray((im*255).astype(np.uint8))
        q = q.resize((size,size),Image.BICUBIC)
        return np.asarray(q).astype(np.float64)/255.0
    except Exception:
        h,w = im.shape; s = min(h,w,size)
        c = im[(h-s)//2:(h+s)//2,(w-s)//2:(w+s)//2]
        if c.shape!=(size,size):
            out = np.zeros((size,size),dtype=np.float64)
            out[:c.shape[0],:c.shape[1]] = c
            return out
        return c

def load_img(p):
    return resize_to(to_gray(imread(p)),SIZE)

def save_img(p,arr):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    imwrite(Path(p).as_posix(),(np.clip(arr,0,1)*255).astype(np.uint8))

def mask_exact(shape,r,rng):
    n = shape[0]*shape[1]; k=int(round(r*n))
    idx = rng.permutation(n)
    m = np.zeros(n,dtype=np.float64); m[idx[:k]]=1.0
    return m.reshape(shape)

def add_noise(meas,mask,snr_db,rng):
    sig = mask*meas
    nrm = np.linalg.norm(sig)
    if nrm<1e-12: return meas
    target = nrm/(10.0**(snr_db/20.0))
    noise = rng.standard_normal(meas.shape)*mask
    noise = noise*(target/(np.linalg.norm(noise)+1e-12))
    return meas+noise

def psnr(xh,xt):
    n = xt.size; peak = float(np.max(xt))
    rmse = np.linalg.norm(xt-xh)/math.sqrt(n)
    return 20.0*math.log10(peak/(rmse+1e-12))

def relerr(xh,xt):
    return float(np.linalg.norm(xh-xt)/(np.linalg.norm(xt)+1e-12))

def objective_full(x,m_obs,mask,lam,p,eps):
    dt = np.sum((mask*x-m_obs)**2)
    v = dct2(x)
    pr = np.sum((eps+np.abs(v))**p)
    return float(dt + lam*pr)

def soft(z,th):
    return np.sign(z)*np.maximum(np.abs(z)-th,0.0)

def mm_admm(m_obs,mask,lam,p,eps,rho,tol_mm,tol_admm,max_mm,max_admm,x0=None):
    M = mask.astype(np.float64)
    x = m_obs.copy() if x0 is None else x0.copy()
    y = dct2(x)
    logs_J=[]; logs_rel=[]; logs_pr=[]; logs_du=[]
    for k in range(max_mm):
        w = p*(eps+np.abs(y))**(p-1.0)
        v = y.copy(); u = np.zeros_like(v)
        x_old = x.copy()
        for t in range(max_admm):
            s = idct2(v - u)
            x = np.where(M>0, (m_obs + rho*s)/(1+rho), s)
            z = dct2(x) + u
            v_new = soft(z, (lam/rho)*w)
            u = u + dct2(x) - v_new
            r_pri = np.linalg.norm(dct2(x)-v_new)
            r_du = rho*np.linalg.norm(v_new - v)
            v = v_new
            if max(r_pri,r_du) <= tol_admm*max(1.0, np.linalg.norm(z)):
                break
        y = v.copy()
        rel = np.linalg.norm(x - x_old)/max(1.0,np.linalg.norm(x_old))
        logs_J.append(objective_full(x,m_obs,M,lam,p,eps))
        logs_rel.append(rel)
        logs_pr.append(r_pri)
        logs_du.append(r_du)
        if rel<tol_mm:
            break
    return x,{"J":logs_J,"rel":logs_rel,"r":logs_pr,"s":logs_du}

def hist_plot(pth,x0,xh,bins=100):
    Path(pth).parent.mkdir(parents=True,exist_ok=True)
    y0 = np.abs(dct2(x0)).ravel(); y1 = np.abs(dct2(xh)).ravel()
    plt.figure()
    plt.hist(y0,bins=bins,alpha=0.55,label="zero-filled |DCT|")
    plt.hist(y1,bins=bins,alpha=0.55,label="recon |DCT|")
    plt.yscale("log"); plt.xlabel("|DCT|"); plt.ylabel("count (log)")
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
    plt.figure(); plt.plot(it,logs["J"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("J"); plt.grid(True)
    plt.tight_layout(); plt.savefig(Path(pth).as_posix(),dpi=200); plt.close()
    plt.figure(); plt.semilogy(it,logs["rel"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("rel change"); plt.grid(True,which="both")
    plt.tight_layout(); plt.savefig((Path(pth).parent/(Path(pth).stem+"_rel.png")).as_posix(),dpi=200); plt.close()
    plt.figure(); plt.semilogy(it,logs["r"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("primal res"); plt.grid(True,which="both")
    plt.tight_layout(); plt.savefig((Path(pth).parent/(Path(pth).stem+"_r.png")).as_posix(),dpi=200); plt.close()
    plt.figure(); plt.semilogy(it,logs["s"],marker="o"); plt.xlabel("MM iter"); plt.ylabel("dual res"); plt.grid(True,which="both")
    plt.tight_layout(); plt.savefig((Path(pth).parent/(Path(pth).stem+"_s.png")).as_posix(),dpi=200); plt.close()

def run_one(name,x_true,cfg,rng):
    out = Path(cfg["root"])/name
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in cfg["rates"]:
        print("rate",r)
        msk = mask_exact(x_true.shape,r,rng)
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
                xh,logs = mm_admm(m_obs,msk,lam,pval,EPS,RHO,TOL_MM,TOL_ADMM,MAX_MM,MAX_ADMM,x0=xin)
                xin = xh
                score = psnr(xh,x_true); rel = relerr(xh,x_true)
                ps_list.append(score)
                save_img(out/f"rec_r{r}_p{pval}_lam{lam:.2e}.png",xh)
                save_img(out/f"residual_r{r}_p{pval}_lam{lam:.2e}.png",np.abs(x_true-xh))
                if score>best_ps:
                    best_ps = score; best_lam = lam; best_x = xh; best_logs = logs; best_rel = rel
            save_img(out/f"rec_r{r}_p{pval}_bestlam{best_lam:.2e}.png",best_x)
            save_img(out/f"residual_r{r}_p{pval}.png",np.abs(x_true-best_x))
            hist_plot(out/f"dct_hist_r{r}_p{pval}.png",x0,best_x)
            if abs(r-DET_R)<1e-12 and abs(pval-DET_P)<1e-12:
                psnr_plot(out/f"psnr_vs_lambda_r{r}_p{pval}.png",list(cfg["lams"]),ps_list)
                conv_plot(out/f"convergence_r{r}_p{pval}.png",best_logs)
            rows.append((name,r,pval,best_lam,best_ps,best_rel))
            print(f"[{name}] r={r}, p={pval} -> best λ={best_lam:.2e}, PSNR={best_ps:.2f}")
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

