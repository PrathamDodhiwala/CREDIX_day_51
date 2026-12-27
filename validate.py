from engine import *
SC=read('credit_stress_scenarios').set_index('scenario_id')
@lru_cache
def scenario(sid):
    s=SC.loc[sid];return stress(s.pd_odds_multiplier,s.lgd_add,s.ead_multiplier,s.asset_correlation,s.pricing_hazard_multiplier,s.ee_multiplier,'' if pd.isna(s.target_segment_or_sector) else s.target_segment_or_sector)
def execute(c,x):
    if c=='EAD':return exposure(x['outstanding'],x['undrawn'],x['ccf'])
    if c=='LGD':return lgd(x['ead'],x['collateral'])
    if c in ('EL','zero PD'):return loss(x['PD'],x['LGD'],x['EAD'])
    if c=='ECL':return float(ecl(x['pd'],x['loss'],x['stage'],x['maturity'],x['eir'])[1])
    if c=='hazard calibration':return HZ[x['entity']][[1,3,5].index(x['tenor'])]
    if c.startswith('CDS '):
        row=CDS[CDS.cds_id==x['cds_id']].iloc[0].to_dict()
        if c=='CDS symmetry':return cds(row)['signed_mtm_inr_m']+cds(dict(row,protection_direction=-row['protection_direction']))['signed_mtm_inr_m']
        return cds(row)[c[4:]]
    if c=='Merton calibration':return merton_id(x['borrower_id'])['asset_value_inr_m']
    if c=='survival':return survival(HZ[x['entity']],x['years'])
    if c=='zero hazard':return survival([x['hazard']]*3,x['years'])
    if c=='CVA':return x['EE']*x['LGD']*x['DF']*x['marginal_pd']
    if c=='transition row sum':return matrix(x['matrix'])[RAT.index(x['rating'])].sum()
    if c=='migration':return matrix(x['matrix'],x['years'])[RAT.index(x['rating']),7]
    if c.startswith('stress '):return scenario(x['scenario_id'])[c[7:].lower()]
    if c.startswith('Monte Carlo '):
        r,_=base_mc();k=c[12:];return r['mc_mean_inr_m' if k=='mean' else k]
    if c=='invalid PD':return loss(x['pd'],.4,1)
    if c=='invalid LGD':return loss(.1,x['lgd'],1)
    if c=='invalid EAD':return loss(.1,.4,x['ead'])
    if c=='invalid hazard':return survival([x['hazard']],1)
    if c=='invalid CDS':return legs([.1]*3,1,.4,x['frequency'])
    if c=='invalid correlation':return simulate(PD,LGD,EAD,x['rho'])
    raise ValueError('unknown category')
def run():
    rows=[]
    for r in read('validation_cases').to_dict('records'):
        x=json.loads(r['input_values']);c=r['category'];expected=r['expected_result'];tol=r['absolute_tolerance'];actual=None;ok=False
        try:
            actual=execute(c,x);ok=pd.isna(r['expected_error_condition']) and abs(float(actual)-float(expected))<=tol
        except Exception as e:actual=str(e);ok=actual==r['expected_error_condition']
        rows.append(dict(test_id=r['test_id'],category=c,expected=expected,actual=actual,tolerance=tol,status='PASS' if ok else 'FAIL'))
    return pd.DataFrame(rows)
if __name__=='__main__':
    r=run();r.to_csv('validation_results.csv',index=False);print(r.status.value_counts());print(r[r.status=='FAIL'].head(30).to_string(index=False))
