const fs=require('fs');
let html=fs.readFileSync('index.html','utf8');
html=html.replace('<span>05</span> LoRA & QLoRA','<span>05</span> LoRA & model X-ray');
html=html.replace('data-xmode="full" aria-pressed="false">Full tuning','data-xmode="full" aria-pressed="false">Full head tuning');
const controls=html.match(/<div class="actions"><button class="btn primary" id="xray-next">[\s\S]*?<\/div>/)[0];
html=html.replace(controls,'').replace('<div class="xray-flow" id="xray-flow">',()=>controls+'<div class="xray-flow" id="xray-flow">');
html=html.replace('<div class="table-wrap"><table><thead><tr><th>Object</th>', '<h3>Translate these same axes to the real workshop</h3><p>Our teaching request used [1,8,2]. In Qwen, the chat-formatted sequence is longer and the hidden width is larger. The axis meanings stay the same; the numbers depend on your tokenizer, batching and model configuration.</p><div class="table-wrap"><table><thead><tr><th>Object</th>');
fs.writeFileSync('index.html',html);
