"""Start a local server and exercise all ten research workspaces."""
import json,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
p=subprocess.Popen([sys.executable,'app.py','--no-browser','--port','8063'],cwd=Path(__file__).parent,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
url='http://127.0.0.1:8063'
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen(url,timeout=.5) as r: assert b'CREDIX' in r.read()
            break
        except OSError:time.sleep(.25)
    else:raise RuntimeError('Server failed to start')
    def get(path):
        with urllib.request.urlopen(url+path,timeout=120) as r:return r.read()
    def call(k,v):
        req=urllib.request.Request(url+'/api/'+k,data=json.dumps(v).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
    assert b'function overview' in get('/app.js')
    assert b'--rust' in get('/style.css')
    d=json.loads(get('/api/data'))
    assert d['metrics']['borrowers']==1200 and d['metrics']['facilities']==2400
    assert len(d['validation'])==2145 and all(x['status']=='PASS' for x in d['validation'])
    assert call('borrower',{'id':d['borrowers'][0]['borrower_id']})['facilities']
    assert 0<call('pd',dict(leverage=2,dscr=1.5,dpd=0,util=.5))['pd']<1
    assert call('ecl',dict(pd=.03,lgd=.45,ead=100,eir=.085,stage=2,mat=4))['weighted']>0
    assert call('merton',{'id':d['merton_ids'][0]})['residual']<1e-6
    assert call('merton',dict(equity=100,debt=50,vol=.3,r=.06,mu=.075))['asset_value_inr_m']>100
    c=call('cds',{'id':d['cds'][0]['cds_id']});assert len(c['hazards'])==3
    assert call('cds',dict(id=d['cds'][0]['cds_id'],quotes=c['quotes'],recovery=.4,coupon=.01,notional=5,side=-1))['contract']['protection_direction']==-1
    assert len(call('migration',dict(matrix='stress',years=5))['matrix'])==8
    assert call('risk',dict(rho=.3,paths=10000))['paths']==10000
    assert call('cva',dict(id=d['counterparties'][0]['counterparty_id'],hazard_mult=1,ee_mult=1,lgd_add=0))['total']>0
    s=call('stress',dict(m=2,la=.1,ef=1.1,rho=.3,hm=1.5,eem=1.2,target='',paths=10000))
    assert s['ecl']>d['metrics']['ecl'] and s['paths']==10000
    try:call('pd',dict(leverage=2,dscr=1.5,dpd=0,util=2))
    except urllib.error.HTTPError as e:assert e.code==400
    else:raise AssertionError('Invalid input accepted')
    print('All HTTP smoke checks passed. 2,145 fixture comparisons passed.')
finally:p.terminate();p.wait()
