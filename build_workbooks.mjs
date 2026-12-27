import fs from "node:fs/promises";
import {Workbook,SpreadsheetFile} from "@oai/artifact-tool";
const dir=process.argv[2]||process.cwd();const src=dir+'/workbook_tables';
for(const [key,file] of [['model','financial_model'],['validation','financial_validation'],['dictionary','data_dictionary']]){
 const data=JSON.parse(await fs.readFile(src+'/'+key+'.json','utf8'));const wb=Workbook.create({defaultFont:'Helvetica Neue'});
 for(const name of Object.keys(data))wb.worksheets.add(name);
 for(const [name,rows] of Object.entries(data)){
 const s=wb.worksheets.getItem(name),n=rows.length,w=rows[0].length;
 s.showGridLines=false;s.getRange('B2').values=[[name]];s.getRange('B3').values=[[(key==='model'?'Reference snapshot unless formula; full CSV in package.':'Reference only — application testing pending')]];s.getRange('A:A').format.columnWidth=2.83203125;
 const title=s.getRangeByIndexes(1,1,1,w);title.format.font={name:'Helvetica Neue',size:14,bold:true,color:'#233B50'};title.format.borders={bottom:{style:'thin',color:'#336B87'}};
 const range=s.getRangeByIndexes(4,1,n,w);range.values=rows;range.format.font={name:'Helvetica Neue',size:10,color:'#233B50'};range.format.rowHeight=14;range.format.verticalAlignment='center';
 const head=s.getRangeByIndexes(4,1,1,w);head.format.fill='#233B50';head.format.font={name:'Helvetica Neue',size:10,bold:true,color:'#FFFFFF'};head.format.wrapText=true;head.format.rowHeight=30;head.format.horizontalAlignment='center';
 for(let i=0;i<w;i++){const ss=rows.slice(0,80).map(r=>String(r[i]??''));let wid=Math.max(13,Math.min(62,Math.max(...ss.map(x=>x.length))+2));const col=s.getRangeByIndexes(4,i+1,n,1);col.format.columnWidth=wid;
 if(rows.slice(1).some(r=>typeof r[i]==='number'))s.getRangeByIndexes(5,i+1,n-1,1).setNumberFormat('#,##0.000000;(#,##0.000000);0');}
 if(n>15)s.freezePanes.freezeRows(5);
 const form=(a,f)=>{s.getRange(a).formulas=[[f]];s.getRange(a).format.font.color='#141414';};
 const input=(a)=>{s.getRange(a).format.fill='#FFF0D8';s.getRange(a).format.font.color='#175CA8'};
 const repeat=(col,fn)=>{s.getRange(col+'6:'+col+(n+4)).formulas=Array.from({length:n-1},(_,i)=>[fn(i+6)]);};
 if(name==='Executive Summary'){form('C12',"=SUM('Exposure at Default'!F6:F2405)");form('C13',"=SUM('Expected Loss'!G6:G2405)");form('C14',"=SUM('Scenario-Weighted ECL'!F6:F2405)");}
 if(name==='Financial Assumptions')input('C6:C8');
 if(name==='Financial Ratios'){repeat('L',r=>'=E'+r+'/I'+r);repeat('M',r=>'=G'+r+'/H'+r);repeat('N',r=>'=K'+r+'/(I'+r+'+J'+r+')');repeat('O',r=>'=G'+r+'/E'+r);}
 if(name==='Exposure at Default'){input('C6:E'+(n+4));repeat('F',r=>'=C'+r+'+D'+r+'*E'+r);}
 if(name==='Loss Given Default'){repeat('D',r=>"='Exposure at Default'!F"+r);repeat('E',r=>"=MIN(D"+r+",C"+r+"*(1-'Financial Assumptions'!C6)+MAX(D"+r+"-C"+r+"*(1-'Financial Assumptions'!C6),0)*'Financial Assumptions'!C7)");repeat('F',r=>'=IF(D'+r+'=0,0,1-E'+r+'/D'+r+')');}
 if(name==='Expected Loss'){repeat('E',r=>"='Loss Given Default'!F"+r);repeat('F',r=>"='Exposure at Default'!F"+r);repeat('G',r=>'=D'+r+'*E'+r+'*F'+r);}
 if(name==='Credit Valuation Adjustment')repeat('H',r=>'=D'+r+'*E'+r+'*F'+r+'*G'+r);
 if(name==='Survival Probability')repeat('E',r=>'=1-D'+r);
 if(name==='Fair CDS Spread')repeat('F',r=>"=D"+r+"/('CDS Contract Master'!D"+r+"*C"+r+")");
 if(name==='CDS Upfront Valuation'){repeat('G',r=>'=D'+r+'-E'+r);repeat('H',r=>"=G"+r+"*'CDS Contract Master'!I"+r);}
 if(name==='Reference Cases'){s.getRange('C6:C'+(n+4)).format.columnWidth=40;s.getRange('D6:D'+(n+4)).format.columnWidth=65;}
 }
 wb.recalculate();
 const out=await SpreadsheetFile.exportXlsx(wb);await out.save(dir+'/'+file+'.xlsx');console.log('saved '+file);
 if(key==='model'){for(const name of ['Executive Summary','Exposure at Default','Expected Loss']){try{const blob=await wb.render({sheetName:name,range:'B2:G10',scale:1,format:'png'});await fs.writeFile(src+'/'+name+'.png',new Uint8Array(await blob.arrayBuffer()))}catch(e){console.log('render',e.message)}}}
}
