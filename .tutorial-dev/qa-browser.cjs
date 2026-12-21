const fs=require('fs'),cp=require('child_process'),path=require('path');
const html=fs.readFileSync('index.html','utf8');
const assertions=String.raw`
window.addEventListener('load',()=>{
const results=[];const check=(name,fn)=>{try{if(!fn())throw Error('assertion false');results.push({name,ok:true})}catch(e){results.push({name,ok:false,error:e.message})}};
const set=(id,v)=>{const e=document.getElementById(id);e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}))};
check('Five complete downloadable files',()=>Object.keys(window.WORKSHOP).length===5&&window.WORKSHOP['xray.py'].includes('loss.backward()'));
check('Neuron gradient reduces loss',()=>{let a=+document.getElementById('loss').textContent;document.getElementById('learn-step').click();return +document.getElementById('loss').textContent<a});
check('Tensor shape and bytes come from the shared sentence',()=>{set('batch',3);return document.getElementById('tensor-shape').textContent==='[3, 8, 2]'&&document.getElementById('tensor-size').textContent.includes('48 embedding values')});
check('Eight embeddings produce the same neuron input',()=>Math.abs(CASE.x[0]-.8)<1e-12&&Math.abs(CASE.x[1]-.6)<1e-12);
check('Token inspection selects the actual vector row',()=>{document.querySelector('[data-token="6"]').click();return document.getElementById('token-detail').textContent.includes('[2.8, 1.6]')});
check('Initial X-ray matches the original neuron probability',()=>Math.abs(xraySnapshot().forward.p[0]-1/(1+Math.exp(.9)))<1e-12);
check('Zero B initially makes A gradient zero',()=>xraySnapshot().forward.dA.every(x=>x===0)&&xraySnapshot().forward.dB.some(x=>x!==0));
check('Both LoRA gradients agree with finite differences',()=>{xUpdate();let f=xForward();const eps=1e-5;return ['A','B'].every(key=>xs[key].every((v,j)=>{xs[key][j]=v+eps;const up=xForward().loss;xs[key][j]=v-eps;const down=xForward().loss;xs[key][j]=v;return Math.abs((up-down)/(2*eps)-f['d'+key][j])<1e-7}))});
check('LoRA learns this example while base weights stay frozen',()=>{xReset();const start=xraySnapshot();for(let i=0;i<25;i++)xUpdate();const now=xraySnapshot();return now.forward.loss<start.forward.loss&&now.forward.p[0]>.5&&JSON.stringify(start.state.W)===JSON.stringify(now.state.W)&&JSON.stringify(start.state.bias)===JSON.stringify(now.state.bias)&&now.state.A.some((v,i)=>v!==start.state.A[i])});
check('Full head comparison changes W',()=>{document.querySelector('[data-xmode="full"]').click();const before=JSON.stringify(xs.W);xUpdate();return JSON.stringify(xs.W)!==before});
check('Quantized-base mode freezes reconstructable codes',()=>{document.querySelector('[data-xmode="qlora"]').click();let before=JSON.stringify(xs.W);xUpdate();return JSON.stringify(xs.W)===before&&xs.W.every((r,i)=>r.every((v,j)=>Math.abs(v-xs.codes[i][j]*xs.scale)<1e-12))});
check('Step-through applies update only at the optimizer stage',()=>{document.querySelector('[data-xmode="lora"]').click();for(let i=0;i<5;i++)document.getElementById('xray-next').click();if(xs.n!==0||xphase!==5)return false;document.getElementById('xray-next').click();return xs.n===1&&xphase===0});
check('Neuron settings can be carried into adapter experiment',()=>{set('w1',1.23);document.getElementById('xray-import').click();return xs.W[0][0]===1.23});
check('Trace viewer rejects an unsupported file schema',()=>{try{renderTrace({schema:'unknown'});return false}catch{return true}});
check('Real trace text is rendered without HTML execution',()=>{const datum={generated:'<img src=x onerror=alert(1)>',target_loss:.2,next_tokens:[],layers:[{shape:[1,8,2],sample:[.2,.3]}]};renderTrace({schema:'weights-wisdom-xray-v1',sentence:'QA fixture only',model:'fixture',revision:'test',tokens:[],base:datum,adapted:datum,module:{name:'fixture'},embedding:{shape:[1,8,2]},gradients:{}});return !document.querySelector('#trace-view img')&&document.querySelector('#trace-view').textContent.includes('<img')});
check('LoRA r8 width4096 = 65536',()=>document.getElementById('lora-count').textContent==='65,536');
check('LoRA rank doubles parameter count',()=>{set('rank',16);return document.getElementById('lora-count').textContent==='131,072'});
check('Full tuning updates all weights',()=>{document.querySelector('[data-method=full]').click();return document.getElementById('lora-count').textContent==='16,777,216'&&document.getElementById('rank').disabled});
check('QLoRA shows quantized base',()=>{document.querySelector('[data-method=qlora]').click();return document.getElementById('lora-equation').textContent.includes('dequantize')});
check('Quantizer finite outputs',()=>{set('qbits',2);set('qvalue',1);return document.getElementById('quant-note').textContent.includes('Absolute rounding error: 0.0000')});
check('Memory calculator 7B 4bit = 3.5GB',()=>document.getElementById('memory-bars').textContent.includes('3.50 GB'));
check('All 5 pipeline stages',()=>{document.querySelector('[data-step="4"]').click();return document.getElementById('pipeline-content').textContent.includes('One row of weights becomes one score')});
check('All cloud tabs render',()=>['azure','google','aws','open'].every(v=>{document.querySelector('[data-cloud='+v+']').click();return document.getElementById('cloud-content').querySelectorAll('a').length>=3}));
check('Theme toggle',()=>{let old=document.documentElement.dataset.theme;document.getElementById('theme').click();return document.documentElement.dataset.theme!==old});
check('Glossary filters',()=>{set('glossary-search','NF4');return document.querySelectorAll('#glossary article').length>0&&document.querySelectorAll('#glossary article').length<32});
check('Quiz feedback',()=>{document.querySelector('[data-q="0"][data-a="1"]').click();return document.getElementById('answer-0').textContent.startsWith('Correct.')});
check('Checklists update',()=>{let e=document.querySelector('#checklist input');e.checked=true;e.dispatchEvent(new Event('change'));return !document.getElementById('check-count').textContent.startsWith('0')});
check('Code file selection',()=>{let e=document.getElementById('recipe-file');e.value='evaluate.py';e.dispatchEvent(new Event('change'));return document.getElementById('recipe-code').textContent===window.WORKSHOP['evaluate.py']});
check('Every internal anchor resolves',()=>[...document.querySelectorAll('a[href^="#"]')].every(a=>document.getElementById(a.hash.slice(1))));
check('No remote dependencies',()=>document.querySelectorAll('script[src],link[rel=stylesheet],img[src],iframe').length===0);
check('No horizontal page overflow',()=>document.documentElement.scrollWidth<=window.innerWidth);
const out=document.createElement('pre');out.id='qa-results';out.textContent=JSON.stringify(results);document.body.append(out);
});`;
fs.mkdirSync('qa',{recursive:true});
fs.writeFileSync('qa/test.html',html.replace('</body>','<script>'+assertions+'</script></body>'));
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
const target=process.argv[2]==='mobile'?'mobile':'desktop';
const args=['--headless','--disable-gpu','--no-sandbox','--disable-software-rasterizer','--disable-crash-reporter','--no-first-run','--no-default-browser-check','--disable-extensions',
 '--user-data-dir='+path.resolve('qa/chrome-'+target),'--window-size='+(target==='mobile'?'390,844':'1440,1000'),
 '--virtual-time-budget=2000','--dump-dom','file:///'+path.resolve('qa/test.html').replace(/\\/g,'/')];
const r=cp.spawnSync(chrome,args,{encoding:'utf8',timeout:30000,windowsHide:true,maxBuffer:4e6});
fs.writeFileSync('qa/'+target+'-dom.html',r.stdout||'');
const match=(r.stdout||'').match(/<pre id="qa-results">([\s\S]*?)<\/pre>/);
if(match){const results=JSON.parse(match[1].replace(/&quot;/g,'"').replace(/&amp;/g,'&'));console.log(JSON.stringify(results,null,2));if(results.some(x=>!x.ok))process.exitCode=1;}
else {console.log({status:r.status,error:r.error?.message,stderr:r.stderr?.slice(0,1200)});process.exitCode=1;}
