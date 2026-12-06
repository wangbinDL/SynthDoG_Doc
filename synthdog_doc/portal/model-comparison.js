'use strict';
(() => {
const el = id => document.getElementById(id);
const labels = {official:'原始 OmniDocBench',synthetic:'多语言合成',real:'多语言真实'};
const pages = {official:1651,synthetic:1980,real:1883};
const arms = {'original-v2':'未微调','arm-a-v2':'A','arm-b-v2':'B','arm-c-v2':'C'};
const kinds = {text:'正文',formula:'公式',table:'表格'};
const colors = {text:'#006e94',formula:'#b14e9a',table:'#e16920'};
const langs={simplified_chinese:'简体中文',traditional_chinese:'繁体中文',english:'英语',ar:'阿拉伯语',ja:'日语','zh-Hans':'简体中文',nl:'荷兰语',pl:'波兰语',en:'英语',de:'德语',ru:'俄语'};
const mk=(tag,txt,cls)=>{const n=document.createElement(tag);if(txt!=null)n.textContent=txt;if(cls)n.className=cls;return n};
const opt=(parent,value,label)=>{const o=mk('option',label);o.value=value;parent.append(o)};
const press=(parent,caption,value,current,fn)=>{const b=mk('button',caption);b.type='button';b.dataset.value=value;b.setAttribute('aria-pressed',String(value===current));b.onclick=()=>fn(value);parent.append(b)};
let chosen='official',focus='table',catalog,board=[];const menus={};
function parseCSV(str){const rows=[];let row=[],field='',quoted=false;
  str=str.replace(/^\ufeff/,''); for(let i=0;i<str.length;i++){const c=str[i];
    if(quoted){if(c==='"'&&str[i+1]==='"'){field+='"';i++;}else if(c==='"')quoted=false;else field+=c;}
    else if(c==='"'&&field==='')quoted=true;else if(c===','){row.push(field);field='';}
    else if(c==='\n'){row.push(field.replace(/\r$/,''));rows.push(row);row=[];field='';}else field+=c;}
  if(quoted)throw new Error('评分 CSV 引号未闭合');
  if(field||row.length){row.push(field.replace(/\r$/,''));rows.push(row);}return rows;}
async function getBoard(){
 const r=await fetch('../benchmark.html',{cache:'no-store'});if(!r.ok)throw new Error('评测主页 HTTP '+r.status);
 const doc=new DOMParser().parseFromString(await r.text(),'text/html');const links=doc.querySelectorAll('a[download="synthdog-doc-scores.csv"]');
 if(links.length!==1)throw new Error('找不到唯一的正式成绩表');const uri=links[0].getAttribute('href');
 if(!/^data:text\/csv;[^,]*;base64,/.test(uri))throw new Error('成绩表格式错误');
 const str=new TextDecoder('utf-8',{fatal:true}).decode(Uint8Array.from(atob(uri.slice(uri.indexOf(',')+1)),c=>c.charCodeAt(0)));
 const [header,...rows]=parseCSV(str);if(header.length!==9||header[6]!=='状态'||header[7]!=='综合分（0–100）'||rows.length!==48)throw new Error('正式成绩表的列或数量变化');
 const keys=new Set();const result=rows.map(x=>{
  const ds=Object.keys(labels).find(k=>labels[k]===x[4]);const isRef=x[2]==='参考模型';
  const arm=isRef?'':x[2].startsWith('原模型')?'original-v2':/^[ABC] 组/.test(x[2])?'arm-'+x[2][0].toLowerCase()+'-v2':null;
  const method=isRef?'reference':x[3].startsWith('一阶段')?'one_stage':x[3].startsWith('两阶段')?'two_stage':null;
  const val=x[6]==='已测'&&x[7].trim()!==''?Number(x[7]):null;
  if(!ds||Number(x[5])!==pages[ds]||arm===null||!method||x.length!==9
    ||!(val===null?(x[6]==='待测'&&x[7]===''&&x[8]===''):(Number.isFinite(val)&&val>=0&&val<=100&&['是','否'].includes(x[8]))))throw new Error('评分状态或范围错误');
  const name=isRef?x[1]:arms[arm];const key=[ds,name,method].join('/');if(keys.has(key))throw new Error('重复的评分格');keys.add(key);
  return {ds,isRef,arm,method,name,val,flag:x[8]==='是',how:x[3]};
 });for(const s of Object.keys(labels)){if(result.filter(x=>x.ds===s&&x.isRef).length!==8||result.filter(x=>x.ds===s&&!x.isRef).length!==8)throw new Error('模型覆盖不完整');}return result;
}
function number(row){return row.val===null?'待出分':row.val.toFixed(2)+(row.flag?'†':'');}
function drawScores(){
 el('settitle').textContent=labels[chosen]+' · '+pages[chosen].toLocaleString('en-US')+' 页';
 const ref=board.filter(x=>x.ds===chosen&&x.isRef).sort((a,b)=>(b.val??-1)-(a.val??-1));
 const trial=board.filter(x=>x.ds===chosen&&!x.isRef);
 el('scoreline').textContent='已核验：参考模型 '+ref.filter(x=>x.val!==null).length+'/8，试点含未微调底座 '+trial.filter(x=>x.val!==null).length+'/8。';
 el('bars').replaceChildren();for(const x of ref){const row=mk('div',null,'chartrow');row.title=x.how;const meter=mk('span',null,'meter');const fill=mk('i');fill.style.width=(x.val??0)+'%';meter.append(fill);
 row.append(mk('span',x.name),meter,mk('span',number(x),'num'));el('bars').append(row);}
 const [first,second]=ref.filter(x=>x.val!==null);
 const refStory={official:'前两名均采用版面检测后逐块识别。',synthetic:'这列由模板合成的文档与真实文档分开解释。',real:'前两名差距很小，未对这两个参考模型作配对显著性检验。'};
 el('reference-note').textContent=first&&second?'本列前两位为 '+first.name+'（'+number(first)+'）和 '+second.name+'（'+number(second)+'），相差 '+(first.val-second.val).toFixed(2)+' 分。'+refStory[chosen]:'参考模型评分尚不完整。';
 el('pilot').replaceChildren();for(const [arm,label] of Object.entries(arms)){const tr=mk('tr');tr.append(mk('td',label));for(const m of ['one_stage','two_stage'])tr.append(mk('td',number(trial.find(x=>x.arm===arm&&x.method===m))));el('pilot').append(tr);}
 const cf=trial.filter(x=>x.arm!=='original-v2'&&x.method==='one_stage'&&x.val!==null).sort((a,b)=>b.val-a.val);
 const tip={official:'参考模型使用各自的推理方式。评估微调增益请看右表的同配置底座。',synthetic:'三组直出接近满分；一旦要求模型先定位，配方差异明显。',real:'A 直出与 A 两阶段的全量综合分接近；位置框是否必需，决定用哪条流程。'};
 let comparison=(chosen==='official'&&trial.find(x=>x.arm==='arm-a-v2'&&x.method==='one_stage').val===null)?'A 的官方直出已完成单项核验；两种方式成对入表，下方可先看已保存的预测。':'三组直出成绩尚未全部发布，暂不排配方名次。';
 if(cf.length===3){
  if(chosen==='synthetic')comparison='三组直出最高和最低仅相差 '+(cf[0].val-cf[2].val).toFixed(2)+' 分。';
  else {const orig=trial.find(x=>x.arm==='original-v2'&&x.method==='one_stage');
   comparison='三组直出最高为 '+cf[0].name+'（'+number(cf[0])+'）'+(orig.val===null?'':'，比同配置未微调底座高 '+(cf[0].val-orig.val).toFixed(2)+' 分')+'。';}
 }
 el('takeaway').textContent=comparison+tip[chosen];
}
function sample(){return catalog.examples.find(x=>x.set===chosen&&x.kind===focus);}
function drawBoxes(){const e=sample(),mode=el('boxes').value;const svg=el('overlay');svg.replaceChildren();
 const rect=(c,col)=>{const n=document.createElementNS('http://www.w3.org/2000/svg','rect');for(const [k,v] of Object.entries({x:c[0]*1000,y:c[1]*1000,width:(c[2]-c[0])*1000,height:(c[3]-c[1])*1000,fill:'none',stroke:col,'stroke-width':2,'vector-effect':'non-scaling-stroke'}))n.setAttribute(k,String(v));svg.append(n)};
 if(mode==='gt'){rect(e.gt_box,'#da5421');el('boxnote').textContent='橙色：供读者核对的标注区域；模型推理时没有使用标注框。';}
 else if(mode==='none')el('boxnote').textContent='当前未叠框。';
 else {const bs=e.crops[mode],n=Object.values(bs).reduce((s,v)=>s+v.length,0);
 for(const [type,boxes] of Object.entries(bs))for(const b of boxes)rect(b,colors[type]);
 el('boxnote').textContent=arms[mode]+' 两阶段：实际送去识别 '+n+' 块（蓝色文字 '+bs.text.length+'、紫色公式 '+bs.formula.length+'、橙色表格 '+bs.table.length+'）。'+(n===0?'此页未送出可用裁块。':'');}
}
function readout(side){const e=sample(),key=menus[side].value,r=e.outputs[key],n=el(side+'-body');n.replaceChildren();
 const status={ok:'正常结束',truncated:'生成截断',empty:'保存的输出为空',saved:'已保存'}[r.status]||r.status;
 n.append(mk('p',status+' · 整页输出 '+r.length.toLocaleString('en-US')+' 个字符','tag'));
 if(r.length===0){n.append(mk('p','实测空输出。','notice'));return;}
 const prefix=mk('pre',r.prefix);prefix.dataset.part='prefix';
 if(e.kind==='text'){n.append(mk('div',r.length>700?'页首 700 个字符':'页首原文','tag'),prefix);return;}
 const marker=e.kind==='table'?'表格':'公式';n.append(mk('div','首个'+marker+'标记附近 · 可能与标注焦点不同','tag'));
 if(r.near){const near=mk('pre',r.near);near.dataset.part='marker';n.append(near);}
 else n.append(mk('p','未检出约定的 Markdown / HTML / LaTeX 标记，不能单凭这一点判断内容缺失。','note compact'));
 const d=mk('details');d.append(mk('summary',r.length>700?'展开页首 700 个字符':'展开页首原文'),prefix);n.append(d);
}
function drawSample(){
 const e=sample();if(!e)throw new Error('缺少当前样例');
 const link=new URL(location.href);link.searchParams.set('set',chosen);link.searchParams.set('case',focus);history.replaceState(null,'',link);
 el('cases').replaceChildren();for(const k of ['table','formula','text'])press(el('cases'),kinds[k]+'示例',k,focus,v=>{focus=v;drawSample();});
 const src='model-comparison-v1/'+e.image;el('scan').src=src;el('scan').alt=labels[chosen]+' '+kinds[e.kind]+'示例（'+(langs[e.language]||e.language)+'）：'+e.page;
 el('zoom').href=src;el('pageinfo').textContent=(langs[e.language]||e.language)+' · '+e.doc+' · '+e.width+' × '+e.height+' · '+e.page;
 el('truth').open=false;el('gt').textContent=e.gt_snippet;drawBoxes();readout('left');readout('right');
}
function defaults(){const top=board.filter(x=>x.ds===chosen&&x.isRef&&x.val!==null).sort((a,b)=>b.val-a.val)[0];
 const mapped=top?Object.entries(catalog.models).find(([k,v])=>!k.includes('/')&&(v===top.name||v.startsWith(top.name+' ·'))):null;
 menus.left.value=mapped?mapped[0]:'MinerU2.5-Pro';menus.right.value='arm-a-v2/one_stage';}
function setDS(id){chosen=id;el('datasets').replaceChildren();for(const [k,v] of Object.entries(labels))press(el('datasets'),v,k,chosen,i=>setDS(i));
 el('sample-set').value=id;el('boxes').value='gt';defaults();drawScores();drawSample();}

function pair(a,b,overlay){menus.left.value=a;menus.right.value=b;el('boxes').value=overlay;drawBoxes();readout('left');readout('right');}
async function start(){
 el('theme').onclick=()=>{const h=document.documentElement;h.dataset.theme=h.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('portal-theme-light-v1',h.dataset.theme)}catch(e){}};
 try{const [b,j]=await Promise.all([getBoard(),fetch('model-comparison-v1/examples.json').then(r=>{if(!r.ok)throw new Error('样例 HTTP '+r.status);return r.json()})]);
 board=b;catalog=j;if(j.version!==1||j.examples.length!==9||Object.keys(j.models).length!==16)throw new Error('样例不完整');
 for(const [k,v] of Object.entries(labels))opt(el('sample-set'),k,v);
 for(const side of ['left','right']){const d=mk('div',null,'result'),l=mk('label',side==='left'?'模型一':'模型二');const sel=mk('select');sel.id=side;sel.setAttribute('aria-label',l.textContent);l.htmlFor=side;
 for(const [v,t] of Object.entries(j.models))opt(sel,v,t);const box=mk('div');box.id=side+'-body';d.append(l,sel,box);el('readouts').append(d);menus[side]=sel;sel.onchange=()=>readout(side);}
 el('sample-set').onchange=x=>setDS(x.target.value);el('boxes').onchange=drawBoxes;
 el('preset-ref').onclick=()=>{defaults();el('boxes').value='gt';drawBoxes();readout('left');readout('right')};el('preset-ac').onclick=()=>pair('arm-a-v2/two_stage','arm-c-v2/two_stage','arm-a-v2');
 el('preset-b').onclick=()=>pair('arm-b-v2/one_stage','arm-b-v2/two_stage','arm-b-v2');
 const query=new URLSearchParams(location.search),which=query.get('set'),show=query.get('case');if(Object.hasOwn(kinds,show))focus=show;setDS(Object.hasOwn(labels,which)?which:'official');document.body.dataset.ready='yes';
 }catch(err){el('error').hidden=false;el('error').textContent=err.message+'；请从评测主页查阅正式表。';}
}
start();
})();
