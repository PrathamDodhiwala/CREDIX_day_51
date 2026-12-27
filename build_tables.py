from pathlib import Path
import pandas as pd,numpy as np,json
p=Path(__file__).parent; o=p/'workbook_tables';o.mkdir(exist_ok=True)
def rd(n):return pd.read_csv(p/(n+'.csv'))
def tab(d):
 d=d.replace({np.inf:'inf',-np.inf:'-inf'});return [list(d.columns)]+d.astype(object).where(pd.notna(d),None).values.tolist()
def t(n,cols=None,limit=None):
 d=rd(n);return tab(d[cols] if cols else d) if limit is None else tab((d[cols] if cols else d).head(limit))
m=json.loads((p/'metrics.json').read_text())
model={}
model['Executive Summary']=[['Metric','Value','Basis']]+[[k,v,'Reference; INR million where indicated'] for k,v in m.items()]
model['Financial Assumptions']=[['Assumption','Value','Unit'],['Collateral haircut',.35,'decimal'],['Unsecured recovery',.15,'decimal'],['Asset correlation',.18,'decimal'],['Valuation date','2026-12-21','ISO'],['MC seed',51022,'integer']]
mapping=[
('Borrower Master','borrower_master'),('Credit Facility Master','credit_facilities'),('Borrower Financial Analysis','borrower_financial_statements'),('Financial Ratios','borrower_financial_statements'),('Credit Scorecards','pd_model_coefficients'),('Weight of Evidence','woe_scorecard'),('Information Value','woe_scorecard'),('Probability of Default','expected_pd_results'),('Loss Given Default','expected_lgd_results'),('Exposure at Default','expected_ead_results'),('Expected Loss','expected_loss_results'),('Unexpected Loss','expected_portfolio_risk'),('Corporate Asset Valuation','expected_merton_results'),('Merton Default Model','expected_merton_results'),('Distance to Default','expected_merton_results'),('Hazard Rates','expected_hazard_rates'),('Survival Probability','expected_survival_probabilities'),('Credit Spread Curves','credit_spread_curves'),('CDS Contract Master','cds_contracts'),('CDS Premium Leg','expected_cds_prices'),('CDS Protection Leg','expected_cds_prices'),('Fair CDS Spread','expected_cds_prices'),('CDS Upfront Valuation','expected_cds_prices'),('Credit Rating Transition','rating_transition_matrix'),('Credit Migration Analysis','expected_credit_migration'),('IFRS 9 Staging','credit_ratings'),('12-Month ECL','expected_ecl_results'),('Lifetime ECL','expected_ecl_results'),('Scenario-Weighted ECL','expected_ecl_results'),('Counterparty Exposure','derivative_exposure_profiles'),('Potential Future Exposure','derivative_exposure_profiles'),('Credit Valuation Adjustment','expected_cva_results'),('Portfolio Credit Risk','expected_portfolio_risk'),('Monte Carlo Credit Losses','monte_carlo_losses'),('Credit VaR and Expected Shortfall','expected_portfolio_risk'),('Concentration Risk','sector_concentration'),('Credit Stress Testing','expected_stress_results'),('Validation and Reconciliation','validation_cases')]
for name,n in mapping:
 name=name[:31];model[name]=t(n,limit=1000 if n=='monte_carlo_losses' else 100 if name=='Validation and Reconciliation' else None)
model['Information Value']=tab(rd('woe_scorecard').groupby('feature',as_index=False).iv_component.sum())
lg=rd('expected_lgd_results');lg.insert(2,'ead_inr_m',rd('expected_ead_results').ead_inr_m);model['Loss Given Default']=tab(lg)
v={'Reference Cases':t('validation_cases'),'Read Me':[['Field','Meaning'],['Application result','Pending independent application execution'],['Tolerance','Absolute; stochastic thresholds in cases'],['Expected error','Reject without fabricated output']]}
rows=[]
for f in sorted(p.glob('*.csv')):
 d=pd.read_csv(f)
 for k in d.columns:
  unit='INR million' if 'inr_m' in k else 'basis points' if k.endswith('_bps') else 'years' if 'year' in k else 'decimal' if any(a in k for a in ['pd','lgd','probability','hazard','yield','rate','spread_decimal','survival','weight','share','ccf','eir','recovery','correlation','vol']) and pd.api.types.is_numeric_dtype(d[k]) else 'identifier / label' if d[k].dtype=='object' else 'number or flag'
  rows.append([f.name,k,str(d[k].dtype),unit,int(d[k].isna().sum()),str(d[k].dropna().iloc[0])[:150] if d[k].notna().any() else 'blank'])
dictionary={'CSV Schema':[['File','Field','Inferred type','Unit','Missing rows','Example']]+rows,'Conventions':[['Convention','Meaning'],['Currency','INR millions'],['Rates','Decimal unless explicitly bps'],['Blank','Not applicable / pending as indicated'],['Keys','borrower_id, facility_id, cds_id, counterparty_id; time/tenor and matrix are composite keys']]}
for k,d in [('model',model),('validation',v),('dictionary',dictionary)]: (o/(k+'.json')).write_text(json.dumps(d,allow_nan=False))
