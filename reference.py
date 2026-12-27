from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.special import expit,logit,ndtr,ndtri
from scipy.optimize import brentq,least_squares
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,brier_score_loss,roc_curve
from sklearn.preprocessing import StandardScaler
P=Path(__file__).parent; rng=np.random.default_rng(51021)
N=1200; B=np.array([f'B{i+1:04}' for i in range(N)]); ratings=np.array(['AAA','AA','A','BBB','BB','B','CCC','Default']); sectors=np.array(['Manufacturing','Technology','Energy','Retail','Real estate','Services','Healthcare','Transport'])
def save(name,obj):
 d=obj if isinstance(obj,pd.DataFrame) else pd.DataFrame(obj);d.to_csv(P/(name+'.csv'),index=False,float_format='%.14g');return d
def df(t):
 t=np.asarray(t);return np.exp(np.interp(t,curve_t,curve_logdf))
c=pd.read_csv(P/'source_tenor_curve.csv');curve_t=np.r_[0,c.maturity_years];curve_logdf=np.r_[0,np.log(c.discount_factor)]
# INR million, annual rates decimal. Synthetic observation features at 2025-12-20.
seg=rng.choice(['Corporate','SME','Retail'],N,p=[.35,.38,.27]);sector=rng.choice(sectors,N);rev=np.exp(rng.normal(np.where(seg=='Corporate',5,np.where(seg=='SME',2.7,.15)),.7));ebitda=rev*rng.uniform(.05,.31,N);assets=rev*rng.uniform(.8,2.5,N);debt=assets*rng.uniform(.12,.78,N);equity=assets-debt;interest=debt*rng.uniform(.065,.14,N);principal=debt*rng.uniform(.06,.22,N);cash=ebitda*rng.uniform(.55,1.05,N)
dpd=rng.choice([0,10,30,60,90],N,p=[.68,.14,.11,.05,.02]);util=rng.uniform(.1,.98,N);ic=ebitda/interest;de=debt/equity;dscr=cash/(interest+principal);lev=debt/ebitda
truepd=expit(-3.65+.30*np.log1p(lev)-.55*np.log(np.maximum(dscr,.05))+.020*dpd+.65*util)
y=rng.binomial(1,truepd); split=np.full(N,'train',object);tr,te=train_test_split(np.arange(N),test_size=.25,random_state=51,stratify=y);split[te]='test'
X=np.c_[np.log1p(lev),np.log(np.maximum(dscr,.05)),dpd/30,util];sc=StandardScaler().fit(X[tr]);lr=LogisticRegression(C=1,max_iter=2000).fit(sc.transform(X[tr]),y[tr]);pred=lr.predict_proba(sc.transform(X))[:,1];pit=np.clip(pred,.0005,.8);ttc=np.clip(.7*pit+.3*.035,.0005,.8)
# Known defaults independent from future target labels; illustrative separate current state, not feature.
known=rng.random(N)<.012; orig=np.clip(pit*rng.uniform(.45,1.35,N),.0001,.95);stage=np.where(known,3,np.where((pit>=2*orig)|(dpd>=30),2,1));grade=np.searchsorted([.002,.006,.015,.035,.075,.16],pit);grade=np.where(known,7,grade)
borrow=save('borrower_master',dict(borrower_id=B,segment=seg,sector=sector,observation_date='2025-12-20',valuation_date='2026-12-21',synthetic=1,known_credit_impaired=known.astype(int),rating=ratings[grade]))
fin=save('borrower_financial_statements',dict(borrower_id=B,as_of_date='2025-12-20',revenue_inr_m=rev,ebitda_inr_m=ebitda,assets_inr_m=assets,debt_inr_m=debt,equity_inr_m=equity,interest_inr_m=interest,principal_service_inr_m=principal,cashflow_inr_m=cash,interest_coverage=ic,debt_equity=de,dscr=dscr,leverage=lev))
hist=save('repayment_history', [dict(borrower_id=b,month=str(pd.Timestamp('2025-12-01')-pd.DateOffset(months=j))[:10],days_past_due=int(d if j==0 else max(0,d+rng.choice([-10,0,10]))),utilisation=float(u)) for b,d,u in zip(B,dpd,util) for j in range(12)])
save('default_history',dict(borrower_id=B,observation_date='2025-12-20',outcome_end='2026-12-20',future_default=y,split=split))
save('credit_ratings',dict(borrower_id=B,rating=ratings[grade],origination_pd=orig,pit_pd=pit,ttc_pd=ttc,stage=stage))
pd1=np.where(known,1,pit);pds=save('expected_pd_results',dict(borrower_id=B,split=split,model_pd=pit,pit_pd=pd1,ttc_pd=ttc,hazard_physical=-np.log1p(-np.minimum(pit,.999)),five_year_cumulative_pd=np.where(known,1,1-(1-pit)**5),one_year_survival=1-pd1,actual_future_default=y))
q=pred[te]; yy=y[te];fpr,tpr,_=roc_curve(yy,q);auc=roc_auc_score(yy,q)
save('pd_model_metrics',[dict(split='held_out_borrowers',n=len(te),defaults=int(yy.sum()),roc_auc=auc,pr_auc_average_precision=average_precision_score(yy,q),precision=precision_score(yy,q>=.1,zero_division=0),recall=recall_score(yy,q>=.1,zero_division=0),f1=f1_score(yy,q>=.1,zero_division=0),ks=max(tpr-fpr),gini=2*auc-1,brier=brier_score_loss(yy,q),threshold=.1)])
save('pd_model_coefficients',dict(feature=['log1p_leverage','log_dscr','dpd_div30','utilisation'],mean=sc.mean_,scale=sc.scale_,coefficient=lr.coef_[0],intercept=lr.intercept_[0]))
cal=pd.DataFrame({'p':q,'y':yy});cal['bin']=pd.cut(q,np.linspace(0,1,11),include_lowest=True).astype(str);save('pd_calibration',cal.groupby('bin',observed=True).agg(n=('y','size'),mean_pred=('p','mean'),observed_default=('y','mean')).reset_index())
# Train-only WOE, additive smoothing.
woe=[]
for j,nm in enumerate(['log1p_leverage','log_dscr','dpd_div30','utilisation']):
 edges=np.unique(np.quantile(X[tr,j],[0,.2,.4,.6,.8,1]));edges[0]=-np.inf;edges[-1]=np.inf;bins=np.digitize(X[tr,j],edges[1:-1]);k=len(edges)-1
 for b in range(k):
  good=((bins==b)&(y[tr]==0)).sum();bad=((bins==b)&(y[tr]==1)).sum();g=(good+.5)/((y[tr]==0).sum()+.5*k);d=(bad+.5)/((y[tr]==1).sum()+.5*k);w=np.log(g/d);woe.append(dict(feature=nm,bin=b,lower_bound=str(edges[b]),upper_bound=str(edges[b+1]),good=int(good),bad=int(bad),woe=w,iv_component=(g-d)*w))
save('woe_scorecard',woe)
# two facilities per borrower; collateral is exclusively allocated
idx=np.repeat(np.arange(N),2);F=np.array([f'F{i+1:05}' for i in range(len(idx))]);typ=np.array([rng.choice({'Corporate':['Corporate loan','Corporate bond','Revolver'],'SME':['SME loan','Revolver'],'Retail':['Retail loan','Revolver']}[seg[i]]) for i in idx]);out=debt[idx]*rng.uniform(.10,.40,len(idx));und=np.where(typ=='Revolver',out*rng.uniform(.1,1,len(idx)),0);ccf=np.where(typ=='Revolver',.5,0);mat=rng.integers(1,6,len(idx));secured=rng.random(len(idx))<.57;coll=np.where(secured,out*rng.uniform(.5,1.5,len(idx)),0);cid=np.where(secured,np.char.add('C',F),'');eir=rng.uniform(.07,.15,len(idx));ead=out+und*ccf
recovery=np.minimum(ead,coll*.65+np.maximum(ead-coll*.65,0)*.15);lgd=1-recovery/ead
fac=save('credit_facilities',dict(facility_id=F,borrower_id=B[idx],facility_type=typ,outstanding_inr_m=out,undrawn_inr_m=und,ccf=ccf,maturity_years=mat,eir=eir,secured=secured.astype(int),collateral_id=cid,credit_utilisation=out/(out+und)))
save('collateral_master',dict(collateral_id=cid[secured],facility_id=F[secured],borrower_id=B[idx][secured],value_inr_m=coll[secured],haircut=.35))
save('expected_ead_results',dict(facility_id=F,outstanding_inr_m=out,undrawn_inr_m=und,ccf=ccf,ead_inr_m=ead))
save('expected_lgd_results',dict(facility_id=F,collateral_inr_m=coll,recovery_inr_m=recovery,lgd=lgd))
el=pd1[idx]*ead*lgd;save('expected_loss_results',dict(facility_id=F,borrower_id=B[idx],pd=pd1[idx],lgd=lgd,ead_inr_m=ead,el_inr_m=el))
port=save('credit_portfolio',dict(facility_id=F,borrower_id=B[idx],sector=sector[idx],rating=ratings[grade[idx]],stage=stage[idx],ead_inr_m=ead,el_inr_m=el))
# constant physical hazard, bullet EAD. Midyear discount, stage 3 immediate proxy.
def ecl(p,loss,st,mat,eir):
 p=np.asarray(p); surv=np.ones(len(p));lt=np.zeros(len(p));one=np.zeros(len(p))
 for year in range(1,6):
  marginal=surv*p;v=marginal*loss/(1+eir)**(year-.5)*(mat>=year);lt+=v
  if year==1:one=v.copy()
  surv*=1-p
 one=np.where(st==3,loss,one);lt=np.where(st==3,loss,lt)
 return one,lt,np.where(st==1,one,lt)
macro=save('macroeconomic_scenarios',[{'scenario':'base','weight':.6,'pd_odds_multiplier':1.,'lgd_add':0.},{'scenario':'upside','weight':.2,'pd_odds_multiplier':.70,'lgd_add':-.04},{'scenario':'downside','weight':.2,'pd_odds_multiplier':1.65,'lgd_add':.08}])
def shockpd(p,m):return expit(logit(np.clip(p,1e-12,1-1e-12))+np.log(m))
def calc_ecl(p,l,e):
 one,lt,_=ecl(p[idx],e*l,stage[idx],mat,eir);weighted=np.zeros(len(F))
 for a in macro.itertuples():
  pp=np.where(known,1,shockpd(p,a.pd_odds_multiplier));_,_,z=ecl(pp[idx],e*np.clip(l+a.lgd_add,0,1),stage[idx],mat,eir);weighted+=a.weight*z
 return one,lt,weighted
one,life,weighted=calc_ecl(pd1,lgd,ead);save('expected_ecl_results',dict(facility_id=F,stage=stage[idx],ecl_12m_inr_m=one,ecl_lifetime_inr_m=life,weighted_ecl_inr_m=weighted))
# absorbing migration: PD ladder not same as borrower PIT, migration loss proxy incremental rating risk
T=np.zeros((8,8));dps=np.array([.001,.004,.009,.025,.06,.13,.28])
for i,dp in enumerate(dps):
 T[i,7]=dp;T[i,i]=.84*(1-dp);T[i,max(0,i-1)]+=.07*(1-dp);T[i,min(6,i+1)]+=.09*(1-dp)
T[7,7]=1;Ts=T.copy()
for i in range(7):
 dp=min(.95,T[i,7]*1.7);Ts[i,:7]*=(1-dp)/(1-T[i,7]);Ts[i,7]=dp
trans=[];mig=[]
for label,m in [('base',T),('stress',Ts)]:
 for i in range(8):
  for j in range(8):trans.append(dict(matrix=label,from_rating=ratings[i],to_rating=ratings[j],probability=m[i,j]))
 for h in [1,2,3,5,10]:
  power=np.linalg.matrix_power(m,h)
  for i in range(8):
   for j in range(8):mig.append(dict(matrix=label,years=h,from_rating=ratings[i],to_rating=ratings[j],probability=power[i,j],default_probability=power[i,7]))
save('rating_transition_matrix',trans);save('expected_credit_migration',mig)
# Merton synthetic market equity generated from assets and debt; solve inverse with log variables
merton=[]
for i in np.where(seg=='Corporate')[0][:150]:
 V=assets[i];D=debt[i];sig=rng.uniform(.15,.47);r=-np.log(df(1));mu=.075
 def eq(v,s):
  d1=(np.log(v/D)+(r+.5*s*s))/s;d2=d1-s;E=v*ndtr(d1)-D*np.exp(-r)*ndtr(d2);return E,v*s*ndtr(d1)/E
 E,es=eq(V,sig);sol=least_squares(lambda a:np.log(np.asarray(eq(*np.exp(a)))/[E,es]),np.log([E+D,es*E/(E+D)]),max_nfev=200,xtol=1e-12,gtol=1e-12,ftol=1e-12);v,s=np.exp(sol.x);dd=(np.log(v/D)+(mu-.5*s*s))/s;dq=(np.log(v/D)+(r-.5*s*s))/s;merton.append(dict(borrower_id=B[i],equity_market_inr_m=E,equity_vol=es,debt_barrier_inr_m=D,r=r,physical_drift=mu,asset_value_inr_m=v,asset_vol=s,distance_to_default=dd,pd_physical=ndtr(-dd),pd_risk_neutral=ndtr(-dq),residual=np.max(np.abs(sol.fun))))
save('expected_merton_results',merton)
# CDS synthetic spreads generated with exact same trapezoid-discrete convention; sequential bootstrap from 1,3,5 year quotes.
def cds_legs(haz,tenor,recovery,freq=4):
 t=np.arange(1,round(tenor*freq)+1)/freq;prev=t-1/freq
 def surv(u):return np.exp(-sum(h*np.clip(u-a,0,b-a) for h,a,b in zip(haz,[0,1,3],[1,3,5])))
 S=surv(t);S0=surv(prev);m=S0-S;mid=(prev+t)/2;rp=np.sum(df(t)*S/freq+df(mid)*m/(2*freq));prot=(1-recovery)*np.sum(df(mid)*m);return rp,prot
sp=[];hz=[];survrows=[];contracts=[];prices=[];haz_by={};rec_by={}
for i in range(40):
 ent=B[np.where(seg=='Corporate')[0][i]];rec=float(rng.uniform(.25,.55));truth=np.sort(rng.uniform(.006,.14,3));boot=[]
 for j,t in enumerate([1,3,5]):
  rp,pl=cds_legs(truth,t,rec);s=pl/rp
  h=brentq(lambda v: cds_legs(boot+[v],t,rec)[1]-s*cds_legs(boot+[v],t,rec)[0],0,3,xtol=1e-13);boot.append(h);sp.append(dict(reference_entity=ent,tenor_years=t,spread_decimal=s,spread_bps=s*10000,recovery=rec));hz.append(dict(reference_entity=ent,tenor_years=t,calibrated_hazard=h,target_hazard=truth[j],residual=cds_legs(boot,t,rec)[1]-s*cds_legs(boot,t,rec)[0]))
 haz_by[ent]=boot;rec_by[ent]=rec
 for t in np.arange(.25,5.01,.25):
  s=np.exp(-sum(h*np.clip(t-a,0,b-a) for h,a,b in zip(boot,[0,1,3],[1,3,5])));survrows.append(dict(reference_entity=ent,years=t,survival=s,cumulative_default=1-s,discount_factor=float(df(t))))
 for j,t in enumerate([1,3,5]):
  notional=float(rng.choice([5,10,20,50]));freq=int(rng.choice([2,4]));coupon=float(rng.choice([.01,.05]));side=int(rng.choice([-1,1]));cid=f'CDS{i*3+j+1:03}'
  rp,pl=cds_legs(boot,t,rec,freq);mtm=side*notional*(pl-coupon*rp);contracts.append(dict(cds_id=cid,reference_entity=ent,notional_inr_m=notional,tenor_years=t,recovery=rec,coupon=coupon,frequency=freq,protection_direction=side))
  rp2,pl2=cds_legs(np.asarray(boot)+.0001,t,rec,freq);_,plr=cds_legs(boot,t,min(rec+.01,1),freq)
  prices.append(dict(cds_id=cid,risky_pv01=rp,protection_leg_inr_m=notional*pl,premium_leg_inr_m=notional*coupon*rp,fair_spread=pl/rp,buyer_upfront_inr_m=notional*(pl-coupon*rp),signed_mtm_inr_m=mtm,hazard_1bp_change_inr_m=side*notional*(pl2-coupon*rp2-pl+coupon*rp),recovery_1pp_change_inr_m=side*notional*(plr-pl),par_residual=pl-(pl/rp)*rp))
save('credit_spread_curves',sp);save('hazard_rate_inputs',sp);save('expected_hazard_rates',hz);save('expected_survival_probabilities',survrows);save('cds_contracts',contracts);save('expected_cds_prices',prices)
# Counterparty netting sets: scenario simulated two trades in same legal set; exposure normal proxy, no netting between sets.
cp=[];ep=[];cva=[]
for i in range(40):
 cp_id=f'CP{i+1:03}';h=float(rng.uniform(.006,.06));R=.4;col=float(rng.uniform(0,.7));cp.append(dict(counterparty_id=cp_id,netting_set_id=f'NS{i+1:03}',legal_netting_assumed=1,hazard_risk_neutral=h,recovery=R,collateral_inr_m=col))
 prev=0
 for t in [0,.25,.5,1,2,3,5]:
  z=rng.normal(size=(5000,2)); mtm1=.2+.45*np.sqrt(t)*z[:,0];mtm2=-.1+.30*np.sqrt(t)*(.4*z[:,0]+np.sqrt(.84)*z[:,1]);ex=np.maximum(mtm1+mtm2-col,0);ee=float(ex.mean());pfe=float(np.quantile(ex,.95));dp=np.exp(-h*prev)-np.exp(-h*t);val=(1-R)*float(df(t))*ee*dp
  ep.append(dict(counterparty_id=cp_id,netting_set_id=f'NS{i+1:03}',years=t,ee_inr_m=ee,pfe95_inr_m=pfe,collateral_inr_m=col,paths=5000,exposure_model='two_trade_correlated_normal_proxy'))
  cva.append(dict(counterparty_id=cp_id,years=t,ee_inr_m=ee,marginal_default=dp,discount_factor=float(df(t)),lgd=1-R,cva_inr_m=val));prev=t
save('counterparty_master',cp);save('derivative_exposure_profiles',ep);save('expected_cva_results',cva)
# portfolio loss simulation exact borrower grouping, correlated Gaussian, block memory
def simulate(p,loss,rho,paths,seed):
 g=np.random.default_rng(seed);threshold=ndtri(p);loss=np.asarray(loss);vals=[]
 for size in range(0,paths,2000):
  n=min(2000,paths-size);factor=g.standard_normal((n,1));z=g.standard_normal((n,N));flag=(np.sqrt(rho)*factor+np.sqrt(1-rho)*z)<threshold;vals.append(flag@loss)
 return np.concatenate(vals)
def risk(v,p,loss):
 var=float(np.quantile(v,.99));tail=np.sort(v)[-int(np.ceil(.01*len(v))):];return dict(paths=len(v),analytic_el_inr_m=float(p@loss),mc_mean_inr_m=float(v.mean()),unexpected_loss_sd_inr_m=float(v.std(ddof=1)),mc_mean_se_inr_m=float(v.std(ddof=1)/np.sqrt(len(v))),var99_inr_m=var,es99_inr_m=float(tail.mean()),economic_capital_inr_m=var-float(p@loss))
loss=np.bincount(idx,weights=ead*lgd,minlength=N);v=simulate(pd1,loss,.18,100000,51022);rr=risk(v,pd1,loss);save('expected_portfolio_risk',[rr]);save('monte_carlo_losses',dict(path_id=np.arange(1,len(v)+1),loss_inr_m=v))
# concentration and conditional EL contribution proxy separate from tail risk
be=np.bincount(idx,weights=ead,minlength=N);save('name_concentration',dict(borrower_id=B,ead_inr_m=be,share=be/be.sum(),el_inr_m=pd1*loss,el_share=pd1*loss/el.sum()))
con=port.groupby('sector').agg(ead_inr_m=('ead_inr_m','sum'),el_inr_m=('el_inr_m','sum')).reset_index();con['ead_share']=con.ead_inr_m/ead.sum();save('sector_concentration',con)
# marginal tail risk allocation at same factor draws via conditional tail defaults; exact sample contributions from replay
g=np.random.default_rng(51022);tail_sum=np.zeros(N);cut=np.sort(v)[-1000];ties=int((v>cut).sum());needed=1000-ties
for start in range(0,len(v),2000):
 n=min(2000,len(v)-start);z=np.sqrt(.18)*g.standard_normal((n,1))+np.sqrt(.82)*g.standard_normal((n,N));flag=z<ndtri(pd1);vv=v[start:start+n];mask=vv>cut;eq=np.flatnonzero(vv==cut)[:needed];mask[eq]=True;needed-=len(eq);tail_sum+=flag[mask].sum(axis=0)*loss
save('tail_risk_contributions',dict(borrower_id=B,es_contribution_inr_m=tail_sum/1000))
# stress: odds, LGD additive, EAD factor, correlation; CDS hazard relative, CVA EE relative; not double counted.
spec=[('Base',1,0,1,.18,1,1,''),('Recession',1.7,.05,1.03,.22,1.5,1.2,''),('Rates +200bp',1.35,.02,1.02,.18,1.25,1.1,''),('Earnings decline',1.5,.02,1,.18,1.3,1.1,''),('Unemployment',1.55,.03,1.02,.2,1.2,1.1,'Retail'),('Property decline',1.35,.12,1,.2,1.25,1.15,'Real estate'),('Collateral depreciation',1,.15,1,.18,1.15,1.05,''),('Spread widening',1.1,0,1,.18,1.8,1.2,''),('Recovery deterioration',1,.2,1,.18,1,1,''),('Rating downgrade',1.5,.04,1,.2,1.4,1.1,''),('Energy distress',2.2,.08,1.05,.23,1.5,1.2,'Energy'),('Sovereign deterioration',1.35,.04,1,.23,1.5,1.25,''),('Counterparty distress',1,0,1,.18,1.8,1.6,''),('Correlation rise',1,0,1,.35,1,1,''),('Combined adverse',2.2,.13,1.1,.32,2,1.5,''),('Benign',.7,-.04,.98,.12,.8,.9,'')]
scenarios=[];stress=[];base_cds=sum(x['signed_mtm_inr_m'] for x in prices);base_cva=sum(x['cva_inr_m'] for x in cva)
for k,(name,m,la,ef,rho,hm,ee_mult,target) in enumerate(spec):
 sid=f'S{k:02}';scenarios.append(dict(scenario_id=sid,name=name,pd_odds_multiplier=m,lgd_add=la,ead_multiplier=ef,asset_correlation=rho,pricing_hazard_multiplier=hm,ee_multiplier=ee_mult,target_segment_or_sector=target,hypothetical=1))
 mask=np.ones(N,bool) if not target else ((seg==target)|(sector==target));pp=np.where(known,1,shockpd(pit,np.where(mask,m,1)));ll=np.clip(lgd+np.where(mask[idx],la,0),0,1);ee=ead*np.where(mask[idx],ef,1);ls=np.bincount(idx,weights=ll*ee,minlength=N)
 vs=v if k==0 else simulate(pp,ls,rho,10000,51022);riskrow=risk(vs,pp,ls);_,_,ew=calc_ecl(pp,ll,ee)
 cd=0
 for a in contracts:
  rp,pl=cds_legs(np.asarray(haz_by[a['reference_entity']])*hm,a['tenor_years'],np.clip(a['recovery']-la,0,1),a['frequency']);cd+=a['protection_direction']*a['notional_inr_m']*(pl-a['coupon']*rp)
 cv=0
 for a in cp:
  prev=0;h=a['hazard_risk_neutral']*hm
  for z in [x for x in ep if x['counterparty_id']==a['counterparty_id']]:
   t=z['years'];cv+=np.clip(1-a['recovery']+la,0,1)*float(df(t))*z['ee_inr_m']*ee_mult*(np.exp(-h*prev)-np.exp(-h*t));prev=t
 stress.append(dict(scenario_id=sid,name=name,weighted_pd=float(pp[idx]@ee/ee.sum()),weighted_lgd=float(ll@ee/ee.sum()),ead_inr_m=ee.sum(),ecl_inr_m=ew.sum(),provision_change_inr_m=ew.sum()-weighted.sum(),cds_mtm_inr_m=cd,cds_change_inr_m=cd-base_cds,cva_inr_m=cv,cva_change_inr_m=cv-base_cva,**riskrow))
save('credit_stress_scenarios',scenarios);save('expected_stress_results',stress)
# testing catalog: deterministic values plus stochastic confidence intervals, application pending
tests=[]
def test(cat,inputs,formula,expected,tol=1e-8,error=''):
 tests.append(dict(test_id=f'CX{len(tests)+1:04}',category=cat,input_values=json.dumps(inputs,default=lambda x:x.item() if hasattr(x,'item') else str(x)),financial_formula=formula,expected_result=expected,absolute_tolerance=tol,expected_error_condition=error,application_actual_result='',application_pass_fail='PENDING'))
for i in range(120):
 test('EAD',{'outstanding':out[i],'undrawn':und[i],'ccf':ccf[i]},'outstanding + undrawn * ccf',ead[i])
 test('LGD',{'ead':ead[i],'collateral':coll[i]},'1-min(EAD,0.65*collateral+0.15*max(EAD-0.65*collateral,0))/EAD',lgd[i])
 test('EL',{'PD':pd1[idx[i]],'LGD':lgd[i],'EAD':ead[i]},'PD*LGD*EAD',el[i])
 test('ECL',{'pd':pd1[idx[i]],'loss':ead[i]*lgd[i],'maturity':mat[i],'eir':eir[i],'stage':stage[idx[i]]},'sum marginal PD * loss / (1+EIR)^(year-.5); impaired immediate',life[i])
for a in hz:test('hazard calibration',{'entity':a['reference_entity'],'tenor':a['tenor_years']},'bootstrap par premium equals protection',a['calibrated_hazard'],1e-8)
for a in prices:
 for field in ['risky_pv01','premium_leg_inr_m','protection_leg_inr_m','fair_spread','signed_mtm_inr_m','par_residual']:
  test('CDS '+field,{'cds_id':a['cds_id']},field,a[field],1e-7)
 test('CDS symmetry',{'cds_id':a['cds_id']},'buyer + seller MTM',0)
for a in merton:test('Merton calibration',{'borrower_id':a['borrower_id']},'solve equity value and equity volatility equations',a['asset_value_inr_m'],1e-6)
for a in survrows[::4]:test('survival',{'entity':a['reference_entity'],'years':a['years']},'exp(-integrated hazard)',a['survival'])
for a in cva:test('CVA',{'EE':a['ee_inr_m'],'LGD':a['lgd'],'DF':a['discount_factor'],'marginal_pd':a['marginal_default']},'EE*LGD*DF*marginal_pd',a['cva_inr_m'])
for label,m in [('base',T),('stress',Ts)]:
 for i in range(8):
  test('transition row sum',{'matrix':label,'rating':ratings[i]},'sum row',1)
  test('migration',{'matrix':label,'rating':ratings[i],'years':5},'matrix power entry default',np.linalg.matrix_power(m,5)[i,7])
for a in stress:
 test('stress EL',{'scenario_id':a['scenario_id']},'sum borrower EL',a['analytic_el_inr_m'],1e-6)
 test('stress ECL',{'scenario_id':a['scenario_id']},'sum weighted facility ECL',a['ecl_inr_m'],1e-6)
test('Monte Carlo mean',{'paths':100000,'rho':.18},'sample mean vs analytical EL',rr['analytic_el_inr_m'],5*rr['mc_mean_se_inr_m'])
# tail resampling block uncertainty (same reference estimate, tolerance estimated from split blocks)
for key in ['var99_inr_m','es99_inr_m']:
 blocks=[risk(a,pd1,loss)[key] for a in np.array_split(v,20)];test('Monte Carlo '+key,{'paths':100000,'rho':.18},key,rr[key],5*np.std(blocks,ddof=1)/np.sqrt(20))
test('zero PD',{'PD':0,'LGD':.5,'EAD':100},'PD*LGD*EAD',0)
test('zero hazard',{'hazard':0,'years':5},'exp(-hazard*T)',1)
for cat,inp,err in [('PD',{'pd':-0.1},'PD outside [0,1]'),('LGD',{'lgd':1.1},'LGD outside [0,1]'),('EAD',{'ead':-1},'negative EAD'),('hazard',{'hazard':-.01},'negative hazard'),('CDS',{'frequency':0},'frequency must be positive'),('correlation',{'rho':1.1},'rho outside [0,1)')]:test('invalid '+cat,inp,'reject',None,0,err)
save('validation_cases',tests)
# independent identities, numerical integration cross-check approximation via exact same specified cashflow convention
assert len(set(F))==len(F) and len(set(B))==N
assert np.max(np.abs(assets-debt-equity))<1e-10
assert np.max(np.abs(T.sum(1)-1))<1e-12 and np.max(np.abs(Ts.sum(1)-1))<1e-12
assert max(abs(x['residual']) for x in hz)<1e-10
assert max(x['residual'] for x in merton)<1e-7
assert abs(v.mean()-el.sum())<5*rr['mc_mean_se_inr_m']
assert abs(tail_sum.sum()/1000-rr['es99_inr_m'])<1e-7
metrics=dict(borrowers=N,facilities=len(F),cds=len(contracts),counterparties=len(cp),scenarios=len(spec),tests=len(tests),ead_inr_m=float(ead.sum()),el_inr_m=float(el.sum()),ecl_inr_m=float(weighted.sum()),name_hhi=float(np.sum((be/be.sum())**2)),sector_hhi=float(np.sum(con.ead_share**2)),cva_inr_m=base_cva,auc=auc,**{k:v for k,v in rr.items() if k!='analytic_el_inr_m'},adverse_ecl=stress[-2]['ecl_inr_m'],adverse_var=stress[-2]['var99_inr_m'])
(P/'metrics.json').write_text(json.dumps(metrics,indent=2));print(metrics)
