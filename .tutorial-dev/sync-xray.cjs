const fs=require('fs');
let html=fs.readFileSync('index.html','utf8');
const source=fs.readFileSync('.tutorial-dev/xray.js','utf8');
html=html.replace(/<script>\s*'use strict';\s*const xf=[\s\S]*?<\/script>/,()=>'<script>\n'+source+'\n</script>');
fs.writeFileSync('index.html',html);
for(const [,src] of html.matchAll(/<script(?: [^>]*)?>([\s\S]*?)<\/script>/g))new Function(src);
console.log('X-ray script synced; script syntax valid.');
