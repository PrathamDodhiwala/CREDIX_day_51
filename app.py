from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from functools import lru_cache
import argparse,threading,webbrowser
from validate import run,scenario,SC
from engine import *
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def groups(key):
    g=F.groupby(key).agg(ead=('ead','sum'),el=('el','sum'),ecl=('ecl','sum')).reset_index()
    return g.to_dict('records')
def histogram(v):
    c,e=np.histogram(v,bins=45);return dict(counts=c,edges=e)
@lru_cache
def initial():
    v,losses=base_mc();va=run();return dict(metrics=dict(ead=EAD.sum(),el=F.el.sum(),ecl=BASE_ECL.sum(),borrowers=len(B),facilities=len(F),cds=len(CDS),counterparties=len(CP),name_hhi=sum((F.groupby('borrower_id').ead.sum()/EAD.sum())**2),sector_hhi=sum((F.groupby('sector').ead.sum()/EAD.sum())**2),cva=sum(cva(x).cva.sum() for x in CP.to_dict('records'))),model=model_metrics(),risk=v,hist=histogram(losses),sectors=groups('sector'),stages=groups('stage'),ratings=groups('rating'),borrowers=B[['borrower_id','segment','sector','rating','pd','stage','model_pd','ttc','days_past_due','utilisation']].to_dict('records'),scenarios=SC.reset_index().to_dict('records'),cds=CDS.to_dict('records'),merton_ids=M.index.tolist(),counterparties=CP.to_dict('records'),validation=va.to_dict('records'))
def endpoint(op,p):
    if op=='borrower':
        b=B[B.borrower_id==p['id']].iloc[0];rows=F[F.borrower_id==p['id']];i=int(b.name);return dict(borrower=b.to_dict(),facilities=rows.to_dict('records'),contributions=(SCALER.transform(X[i:i+1])[0]*MODEL.coef_[0]).tolist(),intercept=float(MODEL.intercept_[0]),history=read('repayment_history')[read('repayment_history').borrower_id==p['id']].sort_values('month').to_dict('records'))
    if op=='pd':
        v=float(p['leverage']);d=float(p['dscr']);dpd=float(p['dpd']);u=float(p['util'])
        if min(v,d,dpd,u)<0 or u>1 or d<=0:raise ValueError('invalid PD inputs')
        row=np.array([[np.log1p(v),np.log(max(d,.05)),dpd/30,u]]);z=SCALER.transform(row)[0]*MODEL.coef_[0];pred=float(expit(MODEL.intercept_[0]+sum(z)))
        return dict(pd=pred,clipped=np.clip(pred,.0005,.8),contributions=z,intercept=float(MODEL.intercept_[0]))
    if op=='ecl':
        pd0,lgd0,ead0,eir=[float(p[x]) for x in ['pd','lgd','ead','eir']];st=int(p['stage']);mat=int(p['mat']);loss(pd0,lgd0,ead0)
        if st not in [1,2,3] or not 1<=mat<=5 or eir<0:raise ValueError('invalid ECL parameters')
        one,life,selected=ecl(pd0,ead0*lgd0,st,mat,eir);mac=[]
        for x in read('macroeconomic_scenarios').itertuples():
            p1=1 if st==3 else shockpd(pd0,x.pd_odds_multiplier);z=ecl(p1,ead0*np.clip(lgd0+x.lgd_add,0,1),st,mat,eir)[2];mac.append(dict(scenario=x.scenario,weight=x.weight,ecl=float(z),weighted=float(z*x.weight)))
        return dict(one=float(one),life=float(life),selected=float(selected),weighted=sum(x['weighted'] for x in mac),scenarios=mac)
    if op=='merton':
        if p.get('id'):return dict(inputs=M.loc[p['id']].to_dict(),**merton_id(p['id']))
        return merton(*[float(p[k]) for k in ['equity','debt','vol','r','mu']])
    if op=='cds':
        row=CDS[CDS.cds_id==p['id']].iloc[0].to_dict();r=float(p.get('recovery',row['recovery']));quotes=p.get('quotes',SP[SP.reference_entity==row['reference_entity']].sort_values('tenor_years').spread_decimal.tolist());h=bootstrap(np.asarray(quotes,float),r);row.update(coupon=float(p.get('coupon',row['coupon'])),notional_inr_m=float(p.get('notional',row['notional_inr_m'])),protection_direction=int(p.get('side',row['protection_direction'])))
        if row['notional_inr_m']<=0 or row['coupon']<0 or row['protection_direction'] not in [-1,1]:raise ValueError('invalid contract')
        out=cds(row,h,r);t=np.arange(0,5.01,.25);return dict(contract=row,hazards=h,quotes=quotes,survival=survival(h,t),times=t,**out)
    if op=='migration':
        n=int(p['years']);label=p['matrix'];a=matrix(label,n);return dict(matrix=a,default=a[:,7],ratings=RAT,years=list(range(1,n+1)),curves=[matrix(label,i)[:,7] for i in range(1,n+1)])
    if op=='risk':
        rho=float(p['rho']);paths=int(p['paths']);v,losses=base_mc() if rho==.18 and paths==100000 else simulate(PD,LGD,EAD,rho,paths);return dict(**v,hist=histogram(losses))
    if op=='cva':
        x=CP[CP.counterparty_id==p['id']].iloc[0].to_dict();rows=cva(x,float(p['hazard_mult']),float(p['ee_mult']),float(p['lgd_add']));return dict(contract=x,rows=rows.to_dict('records'),total=rows.cva.sum())
    if op=='stress':
        args=[float(p[k]) for k in ['m','la','ef','rho','hm','eem']];return stress(*args,p.get('target',''),int(p.get('paths',0)))
    raise ValueError('unknown endpoint')
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(Path(__file__).parent/'web'),**kw)
    def send(self,x,status=200):
        blob=json.dumps(clean(x),allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(blob)));self.end_headers();self.wfile.write(blob)
    def do_GET(self):
        if self.path=='/api/data':
            try:self.send(initial())
            except Exception as e:self.send({'error':str(e)},500)
        else:super().do_GET()
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length',0))
            if n>1000000:raise ValueError('request too large')
            self.send(endpoint(self.path[5:],json.loads(self.rfile.read(n))))
        except Exception as e:self.send({'error':str(e)},400)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=8050);a.add_argument('--no-browser',action='store_true');a=a.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);url=f'http://127.0.0.1:{a.port}';print('CREDIX — '+url,flush=True)
    if not a.no_browser:threading.Timer(.7,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
