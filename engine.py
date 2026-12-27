"""Independent synthetic credit risk calculations. Monetary units INR million."""
from pathlib import Path
from functools import lru_cache
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,numpy as np,pandas as pd
from scipy.special import expit,logit,ndtr,ndtri
from scipy.optimize import brentq,least_squares
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,roc_curve,precision_recall_curve
DATA=Path(__file__).parent/'finance'
@lru_cache
def read(n):return pd.read_csv(DATA/(n+'.csv'))
CUR=read('source_tenor_curve')
def df(t):return np.exp(np.interp(t,np.r_[0,CUR.maturity_years],np.r_[0,np.log(CUR.discount_factor)]))
B=read('borrower_master').merge(read('borrower_financial_statements'),on='borrower_id').merge(read('default_history')[['borrower_id','future_default','split']],on='borrower_id').merge(read('credit_ratings')[['borrower_id','origination_pd']],on='borrower_id')
H=read('repayment_history').sort_values('month').groupby('borrower_id').tail(1)
B=B.merge(H[['borrower_id','days_past_due','utilisation']],on='borrower_id').sort_values('borrower_id').reset_index(drop=True)
X=np.c_[np.log1p(B.debt_inr_m/B.ebitda_inr_m),np.log(np.maximum(B.cashflow_inr_m/(B.interest_inr_m+B.principal_service_inr_m),.05)),B.days_past_due/30,B.utilisation]
if not np.isfinite(X).all():raise ValueError('invalid financial ratio')
TR=B.split.eq('train').to_numpy();Y=B.future_default.to_numpy();SCALER=StandardScaler().fit(X[TR]);MODEL=LogisticRegression(C=1,max_iter=2000).fit(SCALER.transform(X[TR]),Y[TR])
PRED=MODEL.predict_proba(SCALER.transform(X))[:,1];PIT=np.clip(PRED,.0005,.8);KNOWN=B.known_credit_impaired.astype(bool).to_numpy();PD=np.where(KNOWN,1,PIT);STAGE=np.where(KNOWN,3,np.where((PIT>=2*B.origination_pd)|(B.days_past_due>=30),2,1))
B=B.assign(model_pd=PIT,pd=PD,ttc=np.clip(.7*PIT+.3*.035,.0005,.8),stage=STAGE)
F=read('credit_facilities').merge(read('collateral_master')[['facility_id','value_inr_m']],on='facility_id',how='left').merge(B[['borrower_id','sector','segment','rating','stage','pd']],on='borrower_id')
F.value_inr_m=F.value_inr_m.fillna(0);IDX=B.index.to_series().set_axis(B.borrower_id).loc[F.borrower_id].to_numpy();EAD=(F.outstanding_inr_m+F.undrawn_inr_m*F.ccf).to_numpy()
LGD=1-np.minimum(EAD,.65*F.value_inr_m+np.maximum(EAD-.65*F.value_inr_m,0)*.15)/EAD;LGD=np.asarray(LGD)
MAT=F.maturity_years.to_numpy();EIR=F.eir.to_numpy();ST=STAGE[IDX]
def prob(x,name):
    if not np.isfinite(x) or not 0<=x<=1:raise ValueError(name+' outside [0,1]')
def exposure(out,und,ccf):
    prob(ccf,'CCF')
    if min(out,und)<0 or not np.isfinite(out+und):raise ValueError('negative EAD')
    return out+und*ccf
def lgd(ead,coll):
    if ead<=0 or coll<0:raise ValueError('invalid collateral/EAD')
    secured=.65*coll;return 1-min(ead,secured+.15*max(ead-secured,0))/ead
def loss(pd,lgd,ead):
    prob(pd,'PD');prob(lgd,'LGD')
    if ead<0 or not np.isfinite(ead):raise ValueError('negative EAD')
    return pd*lgd*ead
def ecl(p,l,stage,mat,eir):
    p,l,stage,mat,eir=np.broadcast_arrays(p,l,stage,mat,eir);term=np.zeros_like(p,dtype=float);one=np.zeros_like(term)
    for year in range(1,6):
        amt=(1-p)**(year-1)*p*l/(1+eir)**(year-.5)*(mat>=year);term+=amt
        if year==1:one=amt
    one=np.where(stage==3,l,one);term=np.where(stage==3,l,term)
    return one,term,np.where(stage==1,one,term)
def shockpd(p,m):return expit(logit(np.clip(p,1e-12,1-1e-12))+np.log(m))
def weighted_ecl(p,l,e):
    total=np.zeros(len(F))
    for a in read('macroeconomic_scenarios').itertuples():
        ps=np.where(KNOWN,1,shockpd(p,a.pd_odds_multiplier));total+=a.weight*ecl(ps[IDX],e*np.clip(l+a.lgd_add,0,1),ST,MAT,EIR)[2]
    return total
BASE_ECL=weighted_ecl(PD,LGD,EAD)
F=F.assign(ead=EAD,lgd=LGD,el=PD[IDX]*EAD*LGD,ecl=BASE_ECL)
def survival(h,t):
    if np.any(np.asarray(h)<0):raise ValueError('negative hazard')
    t=np.asarray(t)
    if np.any(t<0) or np.any(t>5):raise ValueError('tenor outside [0,5]')
    return np.exp(-sum(v*np.clip(t-a,0,b-a) for v,a,b in zip(h,[0,1,3],[1,3,5])))
def legs(h,t,r,f=4):
    prob(r,'recovery')
    if f<=0:raise ValueError('frequency must be positive')
    if t<=0 or t>5 or abs(t*f-round(t*f))>1e-9:raise ValueError('invalid CDS tenor')
    end=np.arange(1,round(t*f)+1)/f;start=end-1/f;mid=(start+end)/2;m=survival(h,start)-survival(h,end)
    rp=np.sum(df(end)*survival(h,end)/f+df(mid)*m/(2*f));pl=(1-r)*np.sum(df(mid)*m)
    return float(rp),float(pl)
def bootstrap(quotes,r):
    if len(quotes)!=3 or min(quotes)<0:raise ValueError('invalid spreads')
    h=[]
    for t,q in zip([1,3,5],quotes):
        def fun(v):
            a,b=legs(h+[v],t,r);return b-q*a
        h.append(brentq(fun,0,3,xtol=1e-13))
    return h
SP=read('credit_spread_curves');CDS=read('cds_contracts');HZ={e:bootstrap(g.sort_values('tenor_years').spread_decimal.tolist(),float(g.recovery.iloc[0])) for e,g in SP.groupby('reference_entity')}
def cds(x,h=None,r=None):
    h=HZ[x['reference_entity']] if h is None else h;r=x['recovery'] if r is None else r
    rp,pl=legs(h,x['tenor_years'],r,x['frequency']);n=x['notional_inr_m'];c=x['coupon'];side=x['protection_direction']
    return dict(risky_pv01=rp,premium_leg_inr_m=n*c*rp,protection_leg_inr_m=n*pl,fair_spread=pl/rp,signed_mtm_inr_m=side*n*(pl-c*rp),buyer_upfront_inr_m=n*(pl-c*rp),par_residual=pl-pl/rp*rp)
def merton(e,d,ev,r,mu):
    if min(e,d,ev)<=0 or not np.isfinite(e+d+ev+r+mu):raise ValueError('invalid Merton parameters')
    def equity(v,s):
        a=(np.log(v/d)+r+.5*s*s)/s;b=a-s;eq=v*ndtr(a)-d*np.exp(-r)*ndtr(b);return np.array([max(eq,1e-300),v*s*ndtr(a)/max(eq,1e-300)])
    sol=least_squares(lambda z:np.log(np.maximum(equity(*np.exp(z)),1e-300)/[e,ev]),np.log([e+d,ev*e/(e+d)]),max_nfev=200,xtol=1e-12,ftol=1e-12,gtol=1e-12)
    v,s=np.exp(sol.x);res=max(abs(sol.fun))
    if res>1e-7:raise ValueError('MERTON_NONCONVERGENCE')
    dd=(np.log(v/d)+mu-.5*s*s)/s;dq=(np.log(v/d)+r-.5*s*s)/s
    return dict(asset_value_inr_m=v,asset_vol=s,distance_to_default=dd,pd_physical=ndtr(-dd),pd_risk_neutral=ndtr(-dq),residual=res)
M=read('expected_merton_results')[['borrower_id','equity_market_inr_m','equity_vol','debt_barrier_inr_m','r','physical_drift']].set_index('borrower_id')
@lru_cache
def merton_id(b):
    x=M.loc[b];return merton(x.equity_market_inr_m,x.debt_barrier_inr_m,x.equity_vol,x.r,x.physical_drift)
RAT=['AAA','AA','A','BBB','BB','B','CCC','Default'];TRANS=read('rating_transition_matrix')
def matrix(label,n=1):
    if n<1 or n>30:raise ValueError('invalid years')
    a=TRANS[TRANS.matrix==label].pivot(index='from_rating',columns='to_rating',values='probability').loc[RAT,RAT].to_numpy()
    if (a<0).any() or not np.allclose(a.sum(1),1,atol=1e-12):raise ValueError('invalid matrix')
    return np.linalg.matrix_power(a,n)
CP=read('counterparty_master');PROFILES=read('derivative_exposure_profiles')
def cva(cp,hm=1,ee_mult=1,la=0):
    p=PROFILES[PROFILES.counterparty_id==cp['counterparty_id']].sort_values('years').copy();t=p.years.to_numpy();h=cp['hazard_risk_neutral']*hm;m=np.exp(-h*np.r_[0,t[:-1]])-np.exp(-h*t)
    p['cva']=np.clip(1-cp['recovery']+la,0,1)*df(t)*p.ee_inr_m*ee_mult*m
    return p
def scenario_inputs(m=1,la=0,ef=1,rho=.18,hm=1,eem=1,target=''):
    if m<=0 or ef<=0 or hm<0 or eem<0 or not 0<=rho<1:raise ValueError('invalid scenario input')
    mask=np.ones(len(B),bool) if not target else ((B.segment==target)|(B.sector==target)).to_numpy()
    p=np.where(KNOWN,1,shockpd(PIT,np.where(mask,m,1)));l=np.clip(LGD+np.where(mask[IDX],la,0),0,1);e=EAD*np.where(mask[IDX],ef,1)
    return p,l,e
def simulate(p,l,e,rho,paths=10000,seed=51022):
    if not 0<=rho<1:raise ValueError('rho outside [0,1)')
    if not 1000<=paths<=100000:raise ValueError('paths must be 1000–100000')
    g=np.random.default_rng(seed);bl=np.bincount(IDX,weights=l*e,minlength=len(B));threshold=ndtri(p);vals=[]
    for start in range(0,paths,2000):
        n=min(2000,paths-start);factor=g.standard_normal((n,1));z=g.standard_normal((n,len(B)));flag=(np.sqrt(rho)*factor+np.sqrt(1-rho)*z)<threshold;vals.append(np.sum(flag*bl,axis=1))
    v=np.concatenate(vals);qr=float(np.quantile(v,.99));es=float(np.sort(v)[-int(np.ceil(.01*len(v))):].mean());el=float(p@bl)
    return dict(paths=paths,analytic_el_inr_m=el,mc_mean_inr_m=v.mean(),unexpected_loss_sd_inr_m=v.std(ddof=1),mc_mean_se_inr_m=v.std(ddof=1)/np.sqrt(paths),var99_inr_m=qr,es99_inr_m=es,economic_capital_inr_m=qr-el),v
@lru_cache
def base_mc():return simulate(PD,LGD,EAD,.18,100000)
def stress(m=1,la=0,ef=1,rho=.18,hm=1,eem=1,target='',paths=0):
    p,l,e=scenario_inputs(m,la,ef,rho,hm,eem,target)
    ew=weighted_ecl(p,l,e);cd=sum(cds(x,np.asarray(HZ[x['reference_entity']])*hm,np.clip(x['recovery']-la,0,1))['signed_mtm_inr_m'] for x in CDS.to_dict('records'))
    cv=sum(cva(x,hm,eem,la).cva.sum() for x in CP.to_dict('records'))
    out=dict(ead=e.sum(),el=np.sum(p[IDX]*l*e),ecl=ew.sum(),weighted_pd=np.dot(p[IDX],e)/e.sum(),weighted_lgd=np.dot(l,e)/e.sum(),cds_mtm=cd,cva=cv)
    if paths:out.update(simulate(p,l,e,rho,paths)[0])
    return out
def model_metrics():
    yy=Y[~TR];q=PRED[~TR];fpr,tpr,_=roc_curve(yy,q);pr,re,_=precision_recall_curve(yy,q);cal=pd.DataFrame(dict(p=q,y=yy));cal['bin']=pd.cut(q,np.linspace(0,1,11),include_lowest=True).astype(str)
    return dict(auc=roc_auc_score(yy,q),ap=average_precision_score(yy,q),brier=brier_score_loss(yy,q),ks=max(tpr-fpr),n=len(yy),defaults=int(yy.sum()),fpr=fpr.tolist(),tpr=tpr.tolist(),precision=pr.tolist(),recall=re.tolist(),calibration=cal.groupby('bin',observed=True).agg(n=('y','size'),pred=('p','mean'),observed=('y','mean')).reset_index().to_dict('records'),coefs=MODEL.coef_[0].tolist())
