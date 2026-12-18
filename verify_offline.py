"""Input photometry and barycentric epochs. No online ephemeris required."""
import numpy as np,pandas as pd,erfa
from pathlib import Path
from scipy.optimize import least_squares, minimize
DSEC=86400.
J0=2459000.
PREF=1230.36
RA0=81.54340332045
DE0=59.57925152292
AU=149597870700.
CL=299792458.
def direction(ra,dec):
 a=np.radians(ra);b=np.radians(dec)
 return np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
def bary(mjd,ra=RA0,dec=DE0,loc=(-116.85978,33.35715,1706.)):
 # Input is the UTC midpoint. UTC -> TAI -> TT -> TDB.
 # Approximate UT1 by UTC only for terrestrial rotation. Its effect on the light time is below 2 microseconds.
 jd1=2400000.5
 a,b=erfa.utctai(jd1,mjd)
 a,b=erfa.taitt(a,b)
 lon,lat=np.radians(loc[:2])
 site=erfa.gd2gc(1,lon,lat,loc[2])
 dt=erfa.dtdb(a,b,mjd%1.,lon,np.hypot(*site[:2])/1.e3,site[2]/1.e3)
 u,t=erfa.tttdb(a,b,dt)
 hp,bp=erfa.epv00(u,t)
 rot=erfa.c2t06a(a,b,jd1,mjd,0.,0.)
 pos=np.einsum('nji,j->ni',rot,site)
 lt=(bp['p']*AU+pos)@direction(ra,dec)/CL
 return (u-J0)+t+lt/DSEC
def gaia_time(tc):
 u,t=erfa.tcbtdb(2455197.5,np.asarray(tc))
 return (u-J0)+t
def observations(path,mid=True):
 # Keep flux as a relative scale. Fit a separate intercept for each ZTF reference object.
 g=pd.read_csv(path/'gaia.csv',dtype={'solution_id':str,'source_id':str,'transit_id':str})
 g=g[g.g_flux.gt(0)&g.g_flux_error.gt(0)&g.g_n_obs.ge(5)&g.g_obs_time.notna()].copy()
 norm=g.g_flux.median()
 gd=pd.DataFrame(dict(t=gaia_time(g.g_obs_time.values),y=(g.g_flux/norm-1.)*1000.,e=np.hypot(g.g_flux_error/norm*1000.,4.),band='G',base='G',exposure=43.7,obs=g.transit_id.astype(str)))
 z=pd.read_csv(path/'ztf.csv',dtype={'oid':str,'expid':str})
 z=z[(z.catflags==0)&z.magerr.between(.001,.08)&z.mag.between(16.,19.)&z.filtercode.isin(['zg','zr'])&(z.chi<3.)&z.sharp.abs().lt(.5)].sort_values('magerr').drop_duplicates('expid')
 s=10**(-.4*(z.mag-z.groupby('oid').mag.transform('median')))
 # The IRSA response stores UTC *start* in mjd. The separate HJD clock and an original
 # exposure header are checked in clock_audit(). Do not apply a second heliocentric correction.
 epoch=z.mjd.values+(.5*z.exptime.values/DSEC if mid else 0.)
 zd=pd.DataFrame(dict(t=bary(epoch),y=(s-1.)*1000.,e=np.hypot(z.magerr*1000*np.log(10)/2.5,8.),band=z.filtercode,base=z.oid,exposure=z.exptime,obs=z.expid))
 d=pd.concat([gd,zd],ignore_index=True).sort_values('t').reset_index(drop=True)
 d['night']=np.floor(d.t).astype(int)
 return d
def phase(t,delta,pdot):
 # delta is the orbital frequency correction in cycles per 1.e8 s.
 # pdot is in 1.e-12 s per s. The expansion is first order in pdot.
 x=np.array(t)*DSEC/1.e8
 inv=1./PREF+delta*1.e-8
 return x*(1.e8*inv)-.5e4*pdot*inv**2*x**2
def period(delta):return 1./(1./PREF+delta*1.e-8)
def dfr(p):return (1./p-1./PREF)*1.e8
def basic_scan(d):
 t=d.t.to_numpy()
 e=d.e.to_numpy();w=1/e**2
 x=t*DSEC/1.e8
 y=d.y.to_numpy().copy()
 for a in d.base.unique():
  m=d.base.values==a
  y[m]-=np.average(y[m],weights=w[m])
 grid=np.linspace(dfr(PREF+.06),dfr(PREF-.06),401)
 pdot=np.linspace(-20,20,41)
 # Matched filter at twice the orbital frequency. The exact final fit includes normalization and other harmonics.
 spec=(y*w*np.exp(-4j*np.pi*t*DSEC/PREF))[None,:]*np.exp(-4j*np.pi*grid[:,None]*x)
 scores=2*np.abs(spec@np.exp(2j*np.pi*1.e4*pdot[None,:]*(x[:,None]/PREF)**2))**2/w.sum()
 return grid,pdot,scores
def startpoints(d,n=6):
 x,y,s=basic_scan(d)
 out=[]
 for k in range(n):
  i,j=np.unravel_index(np.argmax(s),s.shape)
  out.append([float(x[i]),float(y[j]),float(s[i,j])])
  s[abs(x-x[i])<.13,:]=-np.inf
 return out
class Fit:
 def __init__(self,d,harm=(1,2,3,4),coord=False,trend=False):
  self.d=d.reset_index(drop=True)
  self.t=d.t.values;self.y=d.y.values;self.e=d.e.values
  self.bands=sorted(set(d.band))
  self.m=[(d.band.values==b) for b in self.bands]
  self.h=harm
  self.coord=coord
  self.bases=sorted(set(d.base))
  self.basex=np.column_stack([(d.base.values==b).astype(float) for b in self.bases])
  if trend:self.basex=np.column_stack([self.basex]+[np.where(m,self.t/1000.,0.) for m in self.m])
  self.eff={k:np.sinc(k*d.exposure.values/PREF) for k in harm}
 def delay(self,a):return 0.
 def design(self,a):
  X=[self.basex];p=(phase(self.t,a[0],a[1])-self.delay(a)/period(a[0]))*2*np.pi
  for m in self.m:
   for k in self.h:
    u=self.eff[k]*m
    if self.coord and k==2:X.append(u*np.cos(k*p+a[2]))
    else:X.extend([u*np.cos(k*p),u*np.sin(k*p)])
  return np.column_stack(X)
 def solve(self,a):
  X=self.design(a);z=X/self.e[:,None]
  b=np.linalg.lstsq(z,self.y/self.e,rcond=None)[0]
  return X,b
 def res(self,a):
  X,b=self.solve(a)
  return (self.y-X@b)/self.e
 def linphase(self,delta,pdot):
  arg=4*np.pi*phase(self.t,delta,pdot)
  y=self.y-np.median(self.y)
  return np.angle(np.sum(y/self.e**2*np.exp(-1j*arg)))
 def fit(self,guess,fix=None,window=None):
  arg=[guess[0],guess[1]]
  if fix is not None:arg[1]=fix
  if self.coord:arg.append(self.linphase(*arg))
  if fix is not None:
   def fun(p):return self.res(np.insert(p,1,fix))
   x=np.delete(arg,1)
  else:fun=self.res;x=arg
  # The numerical phase is evaluated over a long span. Difference steps are fixed well above roundoff.
  def jac(v):
   h=np.array([2.e-6,1.e-4,2.e-5]) if fix is None else np.array([2.e-6,2.e-5])
   return np.column_stack([(fun(v+u)-fun(v-u))/(2*h[j]) for j,u in enumerate(np.diag(h[:len(v)]))])
  bounds=np.array([[dfr(PREF+.06),-20.,-np.inf],[dfr(PREF-.06),20.,np.inf]])
  if not self.coord:bounds=bounds[:,:2]
  if fix is not None:bounds=np.delete(bounds,1,axis=1)
  if window is not None:
   bounds[0,0]=max(bounds[0,0],guess[0]-window)
   bounds[1,0]=min(bounds[1,0],guess[0]+window)
  sol=least_squares(fun,x,jac=jac,ftol=1.e-9,xtol=1.e-9,gtol=1.e-8,max_nfev=70,x_scale='jac',bounds=bounds)
  a=sol.x if fix is None else np.insert(sol.x,1,fix)
  X,b=self.solve(a);r=self.res(a)
  n=len(r)-len(b)-len(sol.x)
  cov=np.linalg.pinv(sol.jac.T@sol.jac)
  # Sandwich covariance over complete observing nights, with all filters of a night together.
  groups=np.unique(self.d.night.values,return_inverse=True)[1]
  clusters=np.zeros((np.max(groups)+1,len(sol.x)))
  np.add.at(clusters,groups,r[:,None]*sol.jac)
  robust=cov@(clusters.T@clusters)@cov*len(r)/n
  return dict(a=a,b=b,chi2=float(r@r),dof=n,ep=np.sqrt(np.diag(cov)),er=np.sqrt(np.diag(robust)),pred=X@b,res=r,cov=robust)
def stats(z):
 return [round(period(z['a'][0]),9),round(z['a'][1],4),round(z['er'][1],4) if len(z['er'])>1 else None,round(z['chi2'],2),z['dof']]

"""Reduce public TESSCut stacks and retain independent band diagnostics."""
from astropy.wcs import WCS
from astropy.io import fits
import io,zipfile
def reduce_cube(path,dest,ra,dec):
 with zipfile.ZipFile(path) as z, fits.open(io.BytesIO(z.read(z.namelist()[0])),memmap=False) as ff:
  d=ff[1].data
  t=d['TIME'].astype(float);ct=d['TIMECORR'].astype(float)
  flux=d['FLUX'].astype(np.float32)
  flags=d['QUALITY']
  valid=(flags==0)&np.isfinite(t+ct)&np.all(np.isfinite(flux),axis=(1,2))
  x,y=WCS(ff[2].header).all_world2pix([[ra,dec]],0)[0]
  sec=int(ff[0].header['SECTOR'])
  cadence=ff[1].header['TIMEDEL']*DSEC
  np.savez_compressed(dest,t=t[valid],ct=ct[valid],flux=flux[valid],position=np.array([ra,dec,x,y]),exposure=cadence,sector=sec)
def extract_pix(p):
 with np.load(p) as a:
  w=a['t']-a['ct']
  ra,dec,x,y=a['position']
  _,b=erfa.epv00(2457000.,w)
  tc=w+b['p']@direction(ra,dec)*AU/CL/DSEC-2000.
  f=a['flux'].astype(float)
  level=np.median(f,axis=0)
  yy,xx=np.indices(level.shape)
  r=np.hypot(xx-x,yy-y)
  sky=np.median((f-level)[:,r>3.],axis=1)
  diff=f-sky[:,None,None]-level
  # Linear high pass by projecting out 0.30 d block means in individual pixels.
  # Each block contains about 42 cycles at the adopted double-wave frequency.
  t=tc-tc.min()
  groups=np.floor(t/.30).astype(int)
  v=diff.reshape(len(t),-1)
  for tag in np.unique(groups):
   m=groups==tag
   v[m]-=np.median(v[m],axis=0)
  # Fixed target-weighted aperture. The flux cancels in the measured phase.
  psf=np.exp(-.5*r**2/.78**2)
  co=psf/(psf*psf).sum()
  l=v@co.ravel()
  s=1.4826*np.median(np.abs(l-np.median(l)))
  good=np.abs(l-np.median(l))<5*s
  return tc[good],l[good],s,v[good],level,psf,x,y,float(a['exposure'])
def pixfit(p,solution):
 t,l,s,v,level,psf,x,y,ex=extract_pix(p)
 ang=4*np.pi*phase(t,*solution[:2])+solution[2]
 X=np.column_stack([np.ones(len(t)),np.cos(ang),np.sin(ang)])
 b=np.linalg.lstsq(X,l,rcond=None)[0]
 w=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.mean((l-X@b)**2))
 pixel=np.linalg.lstsq(X,v,rcond=None)[0][1].reshape(psf.shape)
 peak=np.unravel_index(np.argmax(pixel),psf.shape)[::-1]
 return dict(n=len(t),x=x,y=y,amp=b[1],quad=b[2],err=w[1],sn=b[1]/w[1],px=peak[0],py=peak[1],dt=np.arctan2(b[2],b[1])*PREF/(4*np.pi),terr=np.mean(w[1:])*PREF/(4*np.pi*np.hypot(*b[1:])),smear=np.sinc(2*ex/PREF)),pixel

def solver(d):
 # Same coarse grid and variable projection for real, constant-period controls and the injection.
 candidates=startpoints(d,1)
 obj=Fit(d,coord=True)
 z=obj.fit(candidates[0])
 lin=obj.fit(candidates[0],0.)
 return obj,z,lin
def evidence(z,lin):
 delta=lin['chi2']-z['chi2']
 x,y=z['a'][:2]
 return dict(period_s=period(x),period_err_s=period(x)**2*1.e-8*z['er'][0],pdot12=y,err12=z['er'][1],formal12=z['ep'][1],delta_chi2=delta,chi2=z['chi2'],dof=z['dof'],N=len(z['res']),linear_period_s=period(lin['a'][0]))
def controls(d,obj,z,number=199):
 # One paired empirical residual control, at the actual sampling. A Rademacher multiplier is shared by
 # every exposure in each time block. The fitted full-amplitude signal is held fixed and only its clock changes.
 # UT-day grouping is represented by BJD noon-to-noon so that ZTF sequences stay together.
 rng=np.random.default_rng(95263)
 groups=np.unique(d.night.values,return_inverse=True)[1]
 out=[]
 for i in range(number+1):
  inject=(i==number)
  synthetic=z['a'].copy();synthetic[1]=7.5 if inject else 0.
  signal=obj.design(synthetic)@z['b']
  signs=rng.choice(np.array([-1.,1.]),size=groups.max()+1)[groups]
  dd=d.copy()
  dd['y']=signal+signs*(d.y.values-z['pred'])
  _,m,l=solver(dd)
  out.append(dict(trial=i,truth=synthetic[1],**evidence(m,l)))
 return pd.DataFrame(out)
def alias_table(d):
 seeds=startpoints(d,12)
 obj=Fit(d,coord=True)
 out=[]
 for a,b,h in seeds:
  m=obj.fit([a,b],window=.062)
  out.append(dict(start_period=period(a),start_pdot=b,score=h,period=period(m['a'][0]),pdot=m['a'][1],chi2=m['chi2']))
 return pd.DataFrame(out).sort_values('chi2')
def ccdset(path,d,esa=False,reject=False):
 import zipfile
 with zipfile.ZipFile(path/'ccd.zip') as archive:
  p=next(k for k in archive.namelist() if k.endswith('.csv'))
  with archive.open(p) as fh:q=pd.read_csv(fh,dtype={'solution_id':str,'source_id':str,'transit_id':str})
 rows=[]
 for t in q.itertuples():
  def array(v):
   return np.array([float(w) if w.strip().lower() not in ('','null','nan','none') else np.nan for w in v.strip('()').split(',')])
  tt=array(t.af_obs_time);flux=array(t.af_flux);err=array(t.af_flux_error)
  ok=np.isfinite(tt+flux+err)&(flux>0)&(err>0)
  if reject:
   flags=array(t.phot_ccd_proc_flags)[1:10]
   ok&=(np.nan_to_num(flags,nan=128).astype(int)&128)==0
  if esa:err=np.hypot(err,esa_term(path,array(t.af_mag),True))
  for j in np.flatnonzero(ok):rows.append((tt[j],flux[j],err[j],t.transit_id,int(j)))
 f=pd.DataFrame(rows,columns=['tb','f','err','obs','j'])
 norm=f.f.median()
 gd=pd.DataFrame(dict(t=gaia_time(f.tb.values),y=(f.f/norm-1.)*1000.,e=np.hypot(f.err/norm*1000.,0. if esa else 12.),band='G',base='G',exposure=4.42,obs=f.obs))
 a=pd.concat([gd,d[d.band!='G']],ignore_index=True).sort_values('t').reset_index(drop=True)
 a['night']=np.floor(a.t).astype(int)
 return a
def sensitivity(path,d,z):
 rows=[]
 def add(label,s,coord=False,harm=(1,2,3,4),trend=False):
  o=Fit(s,harm=harm,coord=coord,trend=trend)
  trial=o.fit(z['a'])
  lin=o.fit(z['a'],0.)
  rows.append(dict(test=label,**evidence(trial,lin)))
 add('common phase',d,True)
 add('free phases',d)
 add('uncorrected ZTF start (wrong)',observations(path,mid=False),True)
 add('second harmonic only',d,True,(2,))
 add('through harmonic six',d,True,(1,2,3,4,5,6))
 add('per-reference trend',d,True,trend=True)
 add('no 4 sigma residuals',d[abs(z['res'])<4],True)
 add('ZTF 30 s only plus G',d[(d.band=='G')|(d.exposure==30)],True)
 add('Gaia CCD in place of FoV',ccdset(path,d),True)
 e=esavisits(path,d)
 add('ESA G visit errors',e,True)
 add('ESA G visits minus 2 flagged transits',e[~e.obs.isin(['75474154878452492','96268153894266653'])],True)
 add('Gaia CCD except bit 7',ccdset(path,d,reject=True),True)
 add('ESA G CCD errors except bit 7',ccdset(path,d,esa=True,reject=True),True)
 for key in ['G','zg','zr']:
  add('only '+key,d[d.band==key])
  add('omit '+key,d[d.band!=key])
 seasons=np.floor((d.t+100)/365.25).astype(int)
 for year in sorted(set(seasons)):
  add('omit season '+str(year),d[seasons!=year],True)
 return pd.DataFrame(rows)
def timing_summary(z):
 v=z['a'];COV=z['cov'];p=period(v[0]);y=v[1]
 # Conditional circular point-mass gravitational-radiation interpretation.
 # G M_sun / c^3 is the nominal IAU solar mass parameter divided by c^3.
 sun=1.3271244e20/CL**3
 mc=(abs(y)*1.e-12*5/(192*np.pi))**.6*p/(2*np.pi*sun)
 return dict(ref_bjd_tdb=J0,P=p,phase2=v[2],pdot12=y,pdot_ms_per_year=y*1e-12*31557600*1000,
  GR_only_equiv_chirp_msun=mc,chirp_stat=mc*.6*float(np.sqrt(COV[1,1]))/abs(y),
  timing_acceleration_mps2=y*1e-12*CL/p,tdb_seconds_per_year=31557600.)

from scipy.stats import chi2 as chi2_dist
def clock(x,a):
 return 4*np.pi*phase(x,*a[:2])+a[2]
def shift(t,a,b):
 return (clock(t,b)-clock(t,a))*PREF/(4*np.pi)
def gradients(t,a):
 x=np.asarray(t)*DSEC/1.e8
 k=1./PREF+a[0]*1.e-8
 return np.column_stack([4*np.pi*x*(1.-1.e-4*a[1]*k*x),-2*np.pi*1.e4*k*k*x*x,np.ones(len(x))])*PREF/(4*np.pi)
def prediction_cov(t,z):
 H=gradients(t,z['a'])
 return H@z['cov']@H.T
def oc_rows(obj,z,lin):
 # Descriptive, two-coefficient timings relative to the best constant ephemeris.
 # Subtract other harmonics and reference levels using full fit. Main fits always use the unbinned data.
 d=obj.d
 rows=[]
 intervals=np.floor((d.t+100)/365.25).astype(int).values
 c=clock(d.t.values,z['a'])
 coef=z['b']
 for j,band in enumerate(obj.bands):
  m0=obj.m[j]
  j2=obj.basex.shape[1]+(2*len(obj.h)-1)*j+2
  amp=coef[j2]
  c2=c
  dt=shift(d.t.values,z['a'],lin['a'])
  pure=z['res']*obj.e+amp*np.cos(c2)*obj.eff[2]
  for season in np.unique(intervals[m0]):
   use=m0&(intervals==season)
   if use.sum()<5:continue
   w=1/obj.e[use]
   A=np.c_[np.ones(len(w)),np.cos(c2[use])*obj.eff[2][use],np.sin(c2[use])*obj.eff[2][use]]
   L=A*w[:,None]
   if np.linalg.cond(L)>12:continue
   b=np.linalg.lstsq(L,pure[use]*w,rcond=None)[0]
   fac=PREF/(4*np.pi)
   prob=np.linalg.inv(L.T@L)
   f=np.array([0.,-b[2],b[1]])/(b[1]**2+b[2]**2)
   center=np.average(obj.t[use],weights=w**2)
   delt=np.average(dt[use],weights=w**2)
   rows.append(dict(band=band,season=season,N=int(use.sum()),t=center,oc=fac*np.arctan2(b[2],b[1])+delt,err=fac*np.sqrt(f@prob@f),model=delt,amp=np.hypot(*b[1:])))
 return pd.DataFrame(rows)
def pixelcheck(path,out,z,lin):
 rows=[];images=[]
 for v in [59,73,86]:
  f=io.BytesIO()
  reduce_cube(path/f's{v}.zip',f,RA0,DE0)
  f.seek(0)
  rw,im=pixfit(f,z['a'])
  f.seek(0)
  t,l,s,px,level,psf,x,y,ex=extract_pix(f)
  # Compute a block-robust uncertainty on the quadrature angle, using the same 0.30 d blocks as filtering.
  theta=clock(t,z['a'])
  X=np.c_[np.ones(len(t)),np.cos(theta),np.sin(theta)]
  b=np.linalg.lstsq(X,l,rcond=None)[0];res=l-X@b
  group=np.floor((t-t.min())/.30).astype(int)
  u=np.zeros((group.max()+1,3))
  np.add.at(u,group,res[:,None]*X)
  V=np.linalg.inv(X.T@X)
  deriv=PREF/(4*np.pi)*np.array([0.,-b[2],b[1]])/np.sum(b[1:]**2)
  sb=np.linalg.norm(u@V@deriv)
  rw.update(sector=v,t=t.mean(),block_err=sb,oc=rw['dt']+np.mean(shift(t,z['a'],lin['a'])))
  rw['err_s']=np.hypot(max(sb,rw['terr']),1.5)
  rows.append(rw);images.append(im)
  # Scratch product made in this call only. Original 9 x 9 stacks are the replay inputs.
  f.close()
 tab=pd.DataFrame(rows)
 V=prediction_cov(tab.t.values,z)
 tab['pred_error']=np.sqrt(np.diag(V))
 tab['pull']=tab.dt/np.hypot(tab.pred_error,tab.err_s)
 cov=np.diag(tab.err_s.to_numpy()**2)+V
 chi=float(tab.dt@np.linalg.solve(cov,tab.dt))
 return tab,images,dict(covariance_s2=cov.tolist(),chi2=chi,n=3,tail=float(chi2_dist.sf(chi,3)))

def clock_audit(path):
 # Midpoints can be independently recovered from HJD(UTC) and the original frame timing.
 a=pd.read_csv(path/'ztf.csv')
 m=a.mjd.values
 hp,_=erfa.epv00(2400000.5,m+.0008)
 resid=(a.hjd.values-2400000.5-m)*DSEC-(hp['p']@direction(RA0,DE0))*AU/CL
 h=fits.Header.fromstring((path/'ztf_original.head').read_bytes(),sep='')
 sample=a[a.expid.eq(int(h['EXPID']))].iloc[0]
 delta=(float(h['OBSMJD'])-sample.mjd)*DSEC
 assert abs(delta)<.05 and h['EXPTIME']==sample.exptime
 tab=pd.DataFrame(dict(seconds=a.exptime,hjd_minus_helio_start=resid))
 v=tab.groupby('seconds').hjd_minus_helio_start.agg(['count','min','median','max']).reset_index()
 assert np.max(abs(resid-a.exptime/2))<.20
 return v,dict(expid=int(h['EXPID']),input_minus_obsmjd_s=-delta,shutopen=h['SHUTOPEN'],image_exposure=h['EXPTIME'])
def radial(path,z):
 # Keck LRIS measurements from Table 1, Kosakowski et al., ApJ 959, 114, v2.
 # Use differences only, avoiding any assumption about the table's absolute phase convention.
 x=pd.read_csv(path/'keck.csv')
 t=(x.mjd-x.mjd.mean()).values*DSEC
 p=period(z['a'][0])
 def sol(dt):
  phase=2*np.pi*t/p
  smear=np.sinc(dt/p)
  X=np.c_[np.ones(len(t)),np.cos(phase)*smear,np.sin(phase)*smear]
  A=X/x.error.values[:,None]
  b=np.linalg.lstsq(A,(x.rv/x.error).values,rcond=None)[0]
  K=np.hypot(*b[1:])
  grad=np.r_[0.,b[1:]/K]
  chi=float(np.sum(((x.rv.values-X@b)/x.error.values)**2))
  ek=np.sqrt(grad@np.linalg.inv(A.T@A)@grad)
  return [K,ek,b[0],chi]
 k,e,g,c=sol(120.)
 return dict(K_120=k,K_formal_error=e,K_instant=sol(0.)[0],gamma=g,chi2=c,dof=len(t)-3, mass_function_solar=(k*1000)**3*p/(2*np.pi*1.3271244e20))
def literature(path,z,lin):
 # Compare minima phases modulo half an orbit. This does not distinguish superior from inferior conjunction.
 tab=pd.read_csv(path/'conjunctions.csv')
 u=tab.bjd_tdb.values-J0
 def offset(a):
  return np.angle(np.exp(1j*(clock(u,a)-np.pi)))*PREF/(4*np.pi)
 tab['minus_quadratic_s']=offset(z['a'])
 tab['minus_linear_s']=offset(lin['a'])
 tab['fit_err_s']=np.sqrt(np.diag(prediction_cov(u,z)))
 tab['formal_pull']=tab.minus_quadratic_s/np.hypot(tab.fit_err_s,tab.err_s)
 return tab
def gr_comparison(path,z):
 # Central values only. There are correlated mass estimates and model-dependent contributions from tides.
 a=pd.read_csv(path/'mass_scenarios.csv')
 a['chirp_solar']=(a.visible*a.companion)**.6/(a.visible+a.companion)**.2
 p=period(z['a'][0])
 a['point_mass_pdot12']=-1.e12*192*np.pi/5*(2*np.pi*1.3271244e20*a.chirp_solar/CL**3/p)**(5/3)
 return a
def fitprofile(o,z):
 rows=[]
 for q in sorted(set(np.arange(-18.,3.1,.5).tolist()+[-11.6,float(z['a'][1])])):
  m=o.fit(z['a'],fix=q)
  rows.append([q,m['chi2']-z['chi2'],period(m['a'][0])])
 return pd.DataFrame(rows,columns=['pdot12','delta_chi2','period_s'])
def phase_products(d,o,z):
 t=d.t.to_numpy()
 q=((clock(t,z['a'])-np.pi)/(4*np.pi))%1.
 tab=d.copy()
 tab['orbital_phase']=q
 tab['fit']=z['pred']
 tab['reference']=o.basex@z['b'][:o.basex.shape[1]]
 tab['residual_sigma']=z['res']
 return tab

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#17283d'
sea='#007979'
orange='#b4491c'
blue='#3158b3'
pale='#dbe3eb'
colors={'G':blue,'zg':sea,'zr':orange}
labels={'G':'Gaia G','zg':'ZTF g','zr':'ZTF r'}
def jyear(t):return 2000.+(t+J0-2451545.)/365.25
def config():
 plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':pale,'xtick.color':ink,'ytick.color':ink,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlepad':11,'axes.labelpad':6,'legend.frameon':False,'savefig.dpi':145})
def finish(f,out):
 f.savefig(out,facecolor='white',bbox_inches='tight',pad_inches=.25)
 plt.close(f)
def fig1(out,d,z,lin,tab,oc,pixels,profile):
 config()
 f=plt.figure(figsize=(12.2,8.2))
 gs=f.add_gridspec(2,2,left=.08,right=.985,top=.85,bottom=.092,height_ratios=[1.25,1],wspace=.22,hspace=.48)
 f.text(.08,.955,'ZTF J0526+5934   /   Timing of the ellipsoidal wave',fontsize=19,weight='bold')
 f.text(.08,.912,'Apparent orbital period change of %.3f ms per year     |     1,125 unbinned measurements     |     TESS excluded from fit'%timing_summary(z)['pdot_ms_per_year'],size=11,color=sea)
 ax=f.add_subplot(gs[0,:])
 x=np.linspace(d.t.min()-70,d.t.max()+70,450)
 y=shift(x,z['a'],lin['a'])
 e=np.sqrt(np.diag(prediction_cov(x,z)))
 ax.fill_between(jyear(x),y-1.96*e,y+1.96*e,color=ink,alpha=.12,lw=0)
 ax.plot(jyear(x),y,'-',color=ink,lw=1.8,zorder=2,label='Quadratic fit and 95% band')
 ax.axhline(0,color='#98a6bb',ls='--',lw=1)
 for key in colors:
  v=oc[oc.band==key]
  ax.errorbar(jyear(v.t),v.oc,yerr=v.err,fmt='o',ms=5,color=colors[key],label=labels[key],lw=1.15,capsize=2)
 ax.errorbar(jyear(pixels.t),pixels.oc,yerr=pixels.err_s,fmt='D',ms=6,color='#783c92',markerfacecolor='white',markeredgewidth=1.4,lw=1.2,capsize=2,label='TESS holdout')
 ax.set(xlabel='Julian year',ylabel='O minus C  (s)',xlim=(jyear(x.min()),jyear(x.max())))
 ax.set_title('A    Arrival times relative to the best constant period',loc='left',size=12)
 ax.legend(ncol=5,loc='lower center',fontsize=9,columnspacing=1.7)
 ax.grid(axis='y',color=pale,alpha=.55)
 ax.set_ylim(min(-110,ax.get_ylim()[0]-20),max(67,ax.get_ylim()[1]+5))
 ax=f.add_subplot(gs[1,0])
 for b in colors:
  v=tab[tab.band==b]
  u=[]
  for j in range(32):
   q=v[(v.orbital_phase*32).astype(int)==j]
   if len(q)<1:continue
   w=q.e**-2
   u.append((np.average(q.orbital_phase,weights=w),np.average(q.y-q.reference,weights=w),np.sqrt(1./w.sum())))
  u=np.array(u)
  ax.errorbar(u[:,0],u[:,1],yerr=u[:,2],fmt='o',ms=3.1,color=colors[b],alpha=.85,capsize=1,lw=.9)
 v=tab[tab.band=='zr'].sort_values('orbital_phase')
 ax.plot(v.orbital_phase,v.fit-v.reference,lw=1.6,color=ink)
 ax.set(xlim=(0,1),xlabel='Orbital phase from a double-wave minimum',ylabel='Relative flux  (ppt)')
 ax.set_title('B    Phase at the fitted period change',loc='left',size=12)
 ax.grid(axis='y',color=pale,alpha=.7)
 ax=f.add_subplot(gs[1,1])
 ax.set_title('C    Period refitted at each trial derivative',loc='left',size=12)
 ax.plot(profile.pdot12,profile.delta_chi2,'o-',color=ink,lw=1.6,ms=2.7)
 for q,label,col in [(-14.,'v1 section 5.2',orange),(0.,'Constant',blue)]:
  v=profile[profile.pdot12==q].iloc[0].delta_chi2
  ax.plot([q,q],[0,v],ls='--',lw=1.2,color=col)
  ax.scatter(q,v,color=col,s=30)
  ax.annotate(label,(q,v),xytext=((43 if q<0 else -32),10),textcoords='offset points',ha='center',color=col,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.8))
 k=z['a'][1]
 ax.plot(k,0,'o',color=sea,ms=6)
 ax.annotate(r'$%.2f \pm %.2f$'%(k,z['er'][1]),(k,0),xytext=(0,24),textcoords='offset points',ha='center',color=sea,fontsize=12)
 ax.set(xlim=(profile.pdot12.min()-1,profile.pdot12.max()+1),ylim=(-29.,profile.delta_chi2.max()*1.08),xlabel=r'Apparent $\dot P$  ($10^{-12}$ s/s)',ylabel=r'$\Delta\chi^2$')
 ax.grid(axis='y',color=pale,alpha=.7)
 finish(f,out/'timing.png')
def fig2(out,z,pixels,images,hold,ctrl,lit):
 config()
 f=plt.figure(figsize=(12.2,7.5))
 gs=f.add_gridspec(2,6,left=.08,right=.985,top=.827,bottom=.10,height_ratios=[1,1],hspace=.51,wspace=.82)
 f.text(.08,.96,'J0526+5934   /   Independent pixels and matched controls',fontsize=18,weight='bold')
 f.text(.08,.918,'TESS in-phase coefficient at twice the predicted orbital frequency. White crosses mark the Gaia position. Each map has its own scale.',size=10.4,color=sea)
 for j,(r,im) in enumerate(zip(pixels.itertuples(),images)):
  ax=f.add_subplot(gs[0,j*2:j*2+2])
  lim=abs(im).max()
  a=ax.imshow(im,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest',origin='lower')
  ax.plot(r.x,r.y,'+',ms=16,markeredgewidth=4,color=ink)
  ax.plot(r.x,r.y,'+',ms=16,markeredgewidth=2.2,color='white')
  ax.set(xticks=[0,2,4,6,8],yticks=[0,2,4,6,8],xlabel='Pixel column')
  if j==0:ax.set_ylabel('Pixel row')
  ax.set_title('Sector %d    /    SNR %.1f'%(r.sector,r.sn),size=11)
  b=f.colorbar(a,ax=ax,shrink=.87,pad=.035)
  b.ax.tick_params(labelsize=8)
  b.set_label('e$^-$ / s',fontsize=9)
 ax=f.add_subplot(gs[1,:3])
 ax.set_title('Measured minus predicted minima',loc='left',size=12)
 ax.axvline(0,color='#8b9eb1',ls='--')
 for i,r in enumerate(pixels.itertuples()):
  ax.errorbar(r.dt,5-i,xerr=np.hypot(r.err_s,r.pred_error),fmt='D',ms=5,color='#783c92',capsize=3)
 for i,r in enumerate(lit.itertuples()):
  ax.errorbar(r.minus_quadratic_s,2-i,xerr=np.hypot(r.fit_err_s,r.err_s),fmt='o',ms=6,color=sea,capsize=3)
 ax.set_yticks(range(6),['ULTRASPEC','Lin et al.','McDonald','S86','S73','S59'])
 ax.set(ylim=(-.6,5.6),xlabel='Residual with combined error  (s)')
 ax.grid(axis='y',color=pale,alpha=.5)
 ax=f.add_subplot(gs[1,3:])
 ax.set_title('Constant-clock residual resampling',loc='left',size=12)
 ax.hist(ctrl.pdot12.iloc[:-1],bins=16,color=ink)
 ax.axvline(z['a'][1],ymax=.64,lw=2,color=sea)
 ax.axvline(ctrl.pdot12.iloc[-1],ymax=.64,lw=2,color=orange)
 ax.text(.05,.87,'Observed\n%.2f'%z['a'][1],color=sea,transform=ax.transAxes,weight='bold',va='top')
 ax.text(.95,.87,'Injection\n%.2f recovered'%ctrl.pdot12.iloc[-1],color=orange,transform=ax.transAxes,weight='bold',va='top',ha='right')
 ax.set(xlim=(-9.,9.2),xlabel=r'Refitted $\dot P$  ($10^{-12}$ s/s)',ylabel='Trials')
 finish(f,out/'checks.png')

import hashlib,json
def esa_term(path,mag,isccd):
 import zipfile
 with zipfile.ZipFile(path/'esa_phot.zip') as h:
  s='AdditionalErrorsG'+('ccd' if isccd else 'fov')+'.csv'
  with h.open(next(n for n in h.namelist() if n.endswith('/'+s))) as f:
   tab=pd.read_csv(f)
 return np.interp(mag,tab.iloc[:,0].to_numpy(),tab.AdditionalFluxError.to_numpy())
def esavisits(path,d):
 g=pd.read_csv(path/'gaia.csv',dtype={'solution_id':str,'source_id':str,'transit_id':str}).set_index('transit_id')
 a=d.copy()
 m=a.band=='G'
 q=g.loc[a.loc[m,'obs'].values]
 a.loc[m,'e']=np.hypot(q.g_flux_error,esa_term(path,q.g_mag,False)).to_numpy()*1000./q.g_flux.median()
 return a
def extension(d,z,sen,prof):
 # All delay terms act on the clock as a whole. A positive delay means a later arrival.
 # The nonlinear coefficients are profiled over independent flux amplitudes at each step.
 class Delayed(Fit):
  def __init__(self,d,kind):
   super().__init__(d,coord=kind=='light')
   self.kind=kind
  def delay(self,a):
   if self.kind=='drift':return (self.d.band.to_numpy()!='G')*self.t/365.25*a[2]
   w=2*np.pi*self.t/(365.25*15)
   return a[3]*(np.cos(w)-1)+a[4]*(np.sin(w)-w)
 def alt(kind,fix):
  ob=Delayed(d,kind)
  if kind=='drift':p=[*z['a'][:2],0.];eps=[2.e-6,1.e-4,2.e-4]
  else:p=[*z['a'],0.,0.];eps=[2.e-6,1.e-4,2.e-5,1.e-3,1.e-3]
  def full(a):return a if fix is None else np.insert(a,1,fix)
  if fix is not None:p.pop(1);eps.pop(1)
  def fun(a):return ob.res(full(a))
  def jac(v):return np.column_stack([(fun(v+u)-fun(v-u))/(2*eps[j]) for j,u in enumerate(np.diag(eps))])
  sol=least_squares(fun,p,jac=jac,x_scale='jac',max_nfev=70,ftol=1.e-9,xtol=1.e-9)
  assert sol.success
  a=full(sol.x)
  groups=np.unique(d.night.values,return_inverse=True)[1]
  n=len(d)-len(ob.solve(a)[1])-len(sol.x)
  M=np.zeros((groups.max()+1,len(sol.x)))
  np.add.at(M,groups,sol.fun[:,None]*sol.jac)
  inv=np.linalg.pinv(sol.jac.T@sol.jac)
  er=np.sqrt(np.diag(inv@(M.T@M)@inv*len(d)/n))
  ret=dict(pdot12=a[1],chi2=2.*sol.cost,dof=n,params=a,errors_free=er)
  if kind=='drift':
   ret.update(slope_sec_yr=a[2],slope_error=er[-1],gain_free_colours=float(sen.loc[sen.test=='free phases','chi2'].iloc[0])-2.*sol.cost)
  else:ret.update(amp_sec=np.hypot(a[3],a[4]),relative_chi2=2.*sol.cost-z['chi2'])
  return ret
 v=sen[sen.test.str.startswith('omit season ')].pdot12.to_numpy()
 jack=np.sqrt((len(v)-1)/len(v)*np.sum((v-v.mean())**2))
 return dict(season_jackknife12=jack,n_seasons=len(v),range12=[v.min(),v.max()],
  fixed_costs={str(x):float(prof.loc[prof.pdot12==x,'delta_chi2'].iloc[0]) for x in (-11.6,-12.,-14.,0.)},
  relative_drift=alt('drift',None),drift_constant=alt('drift',0.),
  circular_delay_15yr_zero=alt('light',0.),circular_delay_15yr_slow=alt('light',-4.81))

def main():
 P=Path(__file__).resolve().parent
 path=P/'input'
 expected=json.loads((path/'hashes.json').read_bytes())
 for k,h in expected.items():
  if hashlib.sha256((path/k).read_bytes()).hexdigest()!=h:raise ValueError('Input hash failed for '+k)
 out=P/'replay'
 out.mkdir(exist_ok=True)
 d=observations(path)
 audit,timing=clock_audit(path)
 o,z,lin=solver(d)
 a=evidence(z,lin)
 rv=radial(path,z)
 lit=literature(path,z,lin)
 g=gr_comparison(path,z)
 prof=fitprofile(o,z)
 tab=phase_products(d,o,z)
 oc=oc_rows(o,z,lin)
 aliases=alias_table(d)
 sen=sensitivity(path,d,z)
 pixels,images,hold=pixelcheck(path,out,z,lin)
 ctrl=controls(d,o,z)
 controls0=ctrl[ctrl.truth==0]
 nin=int((controls0.delta_chi2>=a['delta_chi2']).sum())
 truth=ctrl.iloc[-1]
 recovered=bool(abs(truth.pdot12-truth.truth)<3*truth.err12 and truth.delta_chi2>25.)
 fig1(out,d,z,lin,tab,oc,pixels,prof)
 fig2(out,z,pixels,images,hold,ctrl,lit)
 for key,df in dict(epochs=tab,exposure_clock=audit,seasonal=oc,literature=lit,point_mass=g,profile=prof,aliases=aliases,sensitivity=sen,tess=pixels,controls=ctrl).items():
  df.to_csv(out/(key+'.csv'),index=False,float_format='%.13g',lineterminator='\n')
 t=dict(timing=timing_summary(z),model=a,params=z['a'],coefficients=z['b'],reference_levels=o.bases,band_order=o.bands,covariance=z['cov'],linear_params=lin['a'],rv=rv,ztf_header=timing,n_days=d.night.nunique(),counts=d.band.value_counts().to_dict(),span_tdb=[d.t.min()+J0,d.t.max()+J0],tess_holdout=hold,
  delta_chi2_at_minus14=float(prof[prof.pdot12==-14.].delta_chi2.iloc[0]),null_exceed=nin,null_count=len(controls0),null_largest=controls0.delta_chi2.max(),null_sd=controls0.pdot12.std(),injection=truth.to_dict(),injection_recovery=recovered)
 t['revision2']=extension(d,z,sen,prof)
 def plain(q):return q.tolist() if isinstance(q,np.ndarray) else q.item()
 (out/'summary.json').write_bytes((json.dumps(t,indent=2,sort_keys=True,allow_nan=False,default=plain)+'\n').encode())
 if not (nin==0 and recovered and a['delta_chi2']>25 and a['pdot12']<0 and hold['tail']>.01):raise ValueError('Timing checks failed')
 print('J0526+5934 | N=%d P=%.9f s dP/dt=%.5f +/- %.5f (day) in 1e-12 s/s | null=%d/%d | injected=%.1f recovered=%.3f'%(len(d),a['period_s'],a['pdot12'],a['err12'],nin,len(controls0),truth.truth,truth.pdot12))
 print('Season jackknife %.3f, conditional on stable phase' % t['revision2']['season_jackknife12'])
if __name__=='__main__':main()
