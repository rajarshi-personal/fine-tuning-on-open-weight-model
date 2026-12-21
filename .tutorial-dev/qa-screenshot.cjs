const cp=require('child_process'),path=require('path');
const mode=process.argv[2]||'desktop';
const target=mode==='mobile'?'390,900':'1440,1050';
const url='file:///'+path.resolve('index.html').replace(/\\/g,'/')+(mode==='lora'?'#lora':'');
const r=cp.spawnSync('C:/Program Files/Google/Chrome/Application/chrome.exe',[
'--headless','--no-sandbox','--disable-gpu','--disable-software-rasterizer','--no-first-run',
'--hide-scrollbars','--user-data-dir='+path.resolve('qa/shot-'+mode),'--window-size='+target,
'--virtual-time-budget=1500','--screenshot='+path.resolve('qa/'+mode+'.png'),url
],{encoding:'utf8',windowsHide:true,timeout:30000});
console.log('Screenshot '+mode+': exit '+r.status);
