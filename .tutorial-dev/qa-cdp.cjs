// Dependency-free local Chrome verification via its DevTools protocol.
const fs=require('fs'),path=require('path'),cp=require('child_process'),net=require('net'),crypto=require('crypto');
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function connect(url){
 const u=new URL(url),sock=net.connect(+u.port,u.hostname);let data=Buffer.alloc(0),upgraded=false,id=0;const pending=new Map();
 await new Promise((resolve,reject)=>{sock.once('error',reject);sock.once('connect',()=>{sock.write(`GET ${u.pathname} HTTP/1.1\r\nHost: ${u.host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${crypto.randomBytes(16).toString('base64')}\r\nSec-WebSocket-Version: 13\r\n\r\n`)});
 sock.on('data',chunk=>{data=Buffer.concat([data,chunk]);if(!upgraded){let e=data.indexOf('\r\n\r\n');if(e<0)return;if(!data.subarray(0,e).toString().includes('101'))return reject(Error('WebSocket upgrade failed'));data=data.subarray(e+4);upgraded=true;resolve()}
 while(data.length>=2){let n=data[1]&127,off=2;if(n===126){if(data.length<4)return;n=data.readUInt16BE(2);off=4}else if(n===127){if(data.length<10)return;n=Number(data.readBigUInt64BE(2));off=10}if(data.length<off+n)return;const opcode=data[0]&15,body=data.subarray(off,off+n);data=data.subarray(off+n);if(opcode===1){const msg=JSON.parse(body.toString());if(pending.has(msg.id)){const {resolve,reject}=pending.get(msg.id);pending.delete(msg.id);msg.error?reject(Error(JSON.stringify(msg.error))):resolve(msg.result)}}}
 });});
 return {close:()=>sock.end(),send(method,params={}){return new Promise((resolve,reject)=>{const msg=Buffer.from(JSON.stringify({id:++id,method,params}));pending.set(id,{resolve,reject});let header;if(msg.length<126){header=Buffer.from([129,128|msg.length])}else{header=Buffer.alloc(4);header[0]=129;header[1]=254;header.writeUInt16BE(msg.length,2)}const mask=crypto.randomBytes(4),body=Buffer.from(msg);for(let i=0;i<body.length;i++)body[i]^=mask[i%4];sock.write(Buffer.concat([header,mask,body]));})}};
}
async function main(){
 const profile=path.resolve('qa/cdp-profile-'+Date.now());fs.mkdirSync(profile,{recursive:true});
 const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless','--no-sandbox','--disable-gpu','--no-first-run','--disable-software-rasterizer','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{windowsHide:true,stdio:'ignore'});
 let browser,page;try{
 let port;for(let i=0;i<60;i++){try{port=fs.readFileSync(profile+'/DevToolsActivePort','utf8').split('\n')[0];break}catch{await wait(100)}}if(!port)throw Error('Chrome did not expose a local debugging port');
 const list=await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();page=await connect(list.find(x=>x.type==='page').webSocketDebuggerUrl);
 const version=await (await fetch('http://127.0.0.1:'+port+'/json/version')).json();browser=await connect(version.webSocketDebuggerUrl);
 await page.send('Page.enable');await page.send('Runtime.enable');
 const url='file:///'+path.resolve('index.html').replace(/\\/g,'/');
 await page.send('Page.navigate',{url});await wait(500);
 const evaluate=async expression=>{const r=await page.send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
 const results=[];
 for(const width of [1440,768,390,320]){
  await page.send('Emulation.setDeviceMetricsOverride',{width,height:1000,deviceScaleFactor:1,mobile:width<500});
  await evaluate(`document.documentElement.style.scrollBehavior='auto';document.documentElement.dataset.theme='light';window.scrollTo(0,0)`);await wait(100);
  const dims=await evaluate(`({viewport:innerWidth,scroll:document.documentElement.scrollWidth,body:document.body.getBoundingClientRect().width,themeRight:document.getElementById('theme').getBoundingClientRect().right})`);
  results.push({width,...dims,pass:dims.scroll<=width&&dims.themeRight<=width});
  if(dims.scroll>width)console.log('Overflow',await evaluate(`[...document.querySelectorAll('main *')].filter(e=>e.getBoundingClientRect().right>320&&!e.closest('pre,.table-wrap,.matrix-wrap')).map(e=>({tag:e.tagName,id:e.id,cls:e.className,right:e.getBoundingClientRect().right,text:e.textContent.slice(0,60)})).slice(0,20)`));
  if(width===1440||width===390){const r=await page.send('Page.captureScreenshot',{format:'png'});fs.writeFileSync('qa/actual-'+width+'.png',Buffer.from(r.data,'base64'));}
 }
 await page.send('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
 await evaluate(`document.documentElement.dataset.theme='dark';document.getElementById('xray').scrollIntoView();`);await wait(150);
 fs.writeFileSync('qa/dark-lora.png',Buffer.from((await page.send('Page.captureScreenshot',{format:'png'})).data,'base64'));
 const downloads=path.resolve('qa/downloads');fs.mkdirSync(downloads,{recursive:true});await browser.send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:downloads});
 for(const file of ['requirements.txt','common.py','train.py','evaluate.py','xray.py']){
  await evaluate(`document.getElementById('recipe-file').value=${JSON.stringify(file)};document.getElementById('recipe-file').dispatchEvent(new Event('change'));document.getElementById('download-code').click()`);
  let content;for(let i=0;i<40;i++){try{content=fs.readFileSync(downloads+'/'+file,'utf8');break}catch{await wait(50)}}
  const expected=await evaluate(`window.WORKSHOP[${JSON.stringify(file)}]`);results.push({download:file,pass:content===expected});
 }
 await evaluate(`xReset();paused=false;motion();document.getElementById('xray-play').click()`);await wait(1050);
 results.push({interaction:'Animation advances the computation',pass:await evaluate(`xphase===1&&xTimer!==null`)});
 await evaluate(`document.getElementById('xray-play').click()`);
 results.push({interaction:'Animation pauses',pass:await evaluate(`xTimer===null`)});
 const fixture={schema:'weights-wisdom-xray-v1',sentence:'TEST FIXTURE - not measured',model:'test',revision:'test',tokens:[{position:0,id:1,token:'I'}],embedding:{shape:[1,1,2]},module:{name:'test'},gradients:{},base:{generated:'other',target_loss:1,next_tokens:[],layers:[{shape:[1,1,2]}]},adapted:{generated:'card_arrival',target_loss:.2,next_tokens:[],layers:[{shape:[1,1,2]}]}};
 const tracePath=path.resolve('qa/trace-fixture.json');fs.writeFileSync(tracePath,JSON.stringify(fixture));
 const {root}=await page.send('DOM.getDocument');const {nodeId}=await page.send('DOM.querySelector',{nodeId:root.nodeId,selector:'#trace-file'});
 await page.send('DOM.setFileInputFiles',{nodeId,files:[tracePath]});await wait(150);
 results.push({interaction:'Local trace file import',pass:await evaluate(`document.getElementById('trace-view').textContent.includes('TEST FIXTURE')&&document.getElementById('trace-status').textContent.startsWith('Real trace loaded')`)});
 const badPath=path.resolve('qa/invalid-trace.json');fs.writeFileSync(badPath,'not json');await page.send('DOM.setFileInputFiles',{nodeId,files:[badPath]});await wait(150);
 results.push({interaction:'Malformed trace error is visible',pass:await evaluate(`document.getElementById('trace-status').textContent.startsWith('Could not load trace:')`)});
 console.log(JSON.stringify(results,null,2));fs.writeFileSync('qa/cdp-results.json',JSON.stringify(results,null,2));if(results.some(x=>!x.pass))process.exitCode=1;
 }finally{if(browser){await browser.send('Browser.close').catch(()=>{});browser.close()}if(page)page.close();proc.kill();}
}
main().catch(e=>{console.error(e);process.exit(1)});
