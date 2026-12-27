from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).parent
read=lambda n:pd.read_csv(p/(n+'.csv'))
def save(n,x):x.to_csv(p/(n+'.csv'),index=False,float_format='%.14g')
pdv=read('expected_pd_results');pdv['score_points']=600-20/np.log(2)*(np.log(pdv.model_pd/(1-pdv.model_pd))+np.log(50));save('scorecard_points',pdv[['borrower_id','model_pd','score_points']])
a=read('credit_portfolio').merge(read('expected_lgd_results')[['facility_id','lgd']],on='facility_id');a['loss_at_default']=a.ead_inr_m*a.lgd
m=read('expected_credit_migration');rows=[]
for (matrix,years),g in m.groupby(['matrix','years']):
 for rating,gg in g.groupby('from_rating'):
  rank=['AAA','AA','A','BBB','BB','B','CCC','Default'];i=rank.index(rating);pdef=gg.loc[gg.to_rating=='Default','probability'].iloc[0];lossbase=a.loc[a.rating==rating,'loss_at_default'].sum()
  rows.append([matrix,years,rating,gg.loc[gg.to_rating.map(rank.index)<i,'probability'].sum(),gg.loc[gg.to_rating.map(rank.index)>i,'probability'].sum(),pdef,lossbase*pdef])
save('migration_loss_proxy',pd.DataFrame(rows,columns=['matrix','years','from_rating','upgrade_probability','downgrade_including_default','default_probability','expected_default_loss_inr_m']))
e=read('expected_ecl_results');stress=read('expected_stress_results');base=e.weighted_ecl_inr_m.sum();ad=stress.loc[stress.name=='Combined adverse','ecl_inr_m'].iloc[0]
save('provision_reconciliation',pd.DataFrame([['Opening illustrative allowance',base],['Adverse incremental allowance',ad-base],['Closing adverse allowance',ad]],columns=['line','amount_inr_m']))
cp=read('counterparty_master');ep=read('derivative_exposure_profiles');now=ep[ep.years==0].merge(cp[['counterparty_id','recovery']],on='counterparty_id');now['forced_default_loss_inr_m']=now.ee_inr_m*(1-now.recovery);save('counterparty_default_scenario',now[['counterparty_id','ee_inr_m','recovery','forced_default_loss_inr_m']])
rows=[]
for c,g in ep.groupby('counterparty_id'):
 gg=g.sort_values('years'); rows.append([c,np.interp(0,gg.years,gg.ee_inr_m),np.trapezoid(gg.ee_inr_m,gg.years)/5])
save('counterparty_epe',pd.DataFrame(rows,columns=['counterparty_id','current_exposure_inr_m','five_year_time_weighted_epe_inr_m']))
# Independently cross-check reference CSVs (not application execution).
f=read('credit_facilities');b=read('borrower_master');assert b.borrower_id.is_unique and f.facility_id.is_unique and set(f.borrower_id)<=set(b.borrower_id)
assert set(read('collateral_master').facility_id)<=set(f.facility_id)
for ff in p.glob('*.csv'): assert len(pd.read_csv(ff))>0,ff
l=read('expected_loss_results');assert np.allclose(l.el_inr_m,l.pd*l.lgd*l.ead_inr_m,rtol=0,atol=1e-9)
assert np.allclose(f.outstanding_inr_m+f.undrawn_inr_m*f.ccf,read('expected_ead_results').ead_inr_m)
assert np.allclose(read('rating_transition_matrix').groupby(['matrix','from_rating']).probability.sum(),1)
c=read('expected_cva_results');assert np.allclose(c.cva_inr_m,c.ee_inr_m*c.discount_factor*c.lgd*c.marginal_default)
v=read('monte_carlo_losses').loss_inr_m; r=read('expected_portfolio_risk').iloc[0];assert len(v)==100000 and abs(v.mean()-r.analytic_el_inr_m)<5*r.mc_mean_se_inr_m
assert abs(np.quantile(v,.99)-r.var99_inr_m)<1e-7 and abs(v.nlargest(1000).mean()-r.es99_inr_m)<1e-7
assert abs(read('tail_risk_contributions').es_contribution_inr_m.sum()-r.es99_inr_m)<1e-7
t=read('validation_cases');assert t.test_id.is_unique and t.application_pass_fail.eq('PENDING').all() and t.application_actual_result.isna().all()
print('Independent CSV checks passed: joins, EAD, EL, transition, CVA, Monte Carlo statistics, tail allocation, pending flags.')
# Independent CDS quote bump engine: quarterly bootstrap, then actual contract frequency.
from scipy.optimize import brentq
curve=read('source_tenor_curve')
ct=np.r_[0,curve.maturity_years]; cl=np.r_[0,np.log(curve.discount_factor)]
def legs(h,T,R,f):
 t=np.arange(1,round(T*f)+1)/f; a=t-1/f; mid=(a+t)/2
 def s(x):
  return np.exp(-np.array([sum(v*max(0,min(z,end)-start) for v,start,end in zip(h,[0,1,3],[1,3,5])) for z in x]))
 mass=s(a)-s(t); d=lambda x:np.exp(np.interp(x,ct,cl))
 return np.sum(d(t)*s(t)/f+d(mid)*mass/(2*f)),(1-R)*np.sum(d(mid)*mass)
quotes=read('credit_spread_curves'); contracts=read('cds_contracts'); base=read('expected_cds_prices').set_index('cds_id'); rows=[]
for entity, qs in quotes.groupby('reference_entity'):
 qs=qs.sort_values('tenor_years'); recovery=qs.recovery.iloc[0]
 for bump in [0,1,3,5]:
  h=[]
  for r in qs.itertuples():
   sp=r.spread_decimal+(.0001 if r.tenor_years==bump else 0)
   h.append(brentq(lambda x: legs(h+[x],r.tenor_years,recovery,4)[1]-sp*legs(h+[x],r.tenor_years,recovery,4)[0],0,3,xtol=1e-13))
  for a in contracts[contracts.reference_entity==entity].itertuples():
   ann,prot=legs(h,a.tenor_years,a.recovery,a.frequency);mtm=a.protection_direction*a.notional_inr_m*(prot-a.coupon*ann)
   if bump==0: assert abs(mtm-base.loc[a.cds_id,'signed_mtm_inr_m'])<1e-8
   else: rows.append([a.cds_id,bump,mtm,mtm-base.loc[a.cds_id,'signed_mtm_inr_m']])
save('cds_quote_spread_sensitivity',pd.DataFrame(rows,columns=['cds_id','bumped_tenor_years','repriced_mtm_inr_m','one_bp_quote_change_inr_m']))
print('Independent CDS bootstrap and full repricing verified; quote bump outputs written.')
