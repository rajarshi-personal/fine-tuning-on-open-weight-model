let selectedToken=3;
function tensor(){const b=+$('batch').value;$('batch-out').textContent=b;$('token-shape').textContent=`[${b}, 8]`;$('tensor-shape').textContent=`[${b}, 8, 2]`;$('pooled-shape').textContent=`[${b}, 2]`;$('logit-shape').textContent=`[${b}, 2]`;$('tensor-size').textContent=`${b} × 8 × 2 = ${b*16} embedding values · ${b*32} bytes in BF16`;
$('case-tokens').innerHTML=CASE.tokens.map((t,i)=>`<button data-token="${i}" aria-pressed="${i===selectedToken}">${t}</button>`).join('');
$('embedding-rows').innerHTML=CASE.tokens.map((t,i)=>`<tr style="${i===selectedToken?'background:var(--tint)':''}"><td>${i}</td><td>${t} / ${i+1}</td><td>${CASE.vectors[i][0].toFixed(1)}</td><td>${CASE.vectors[i][1].toFixed(1)}</td></tr>`).join('');
$('token-detail').textContent=`X[0, ${selectedToken}, :] = E[${selectedToken+1}] = [${CASE.vectors[selectedToken].join(', ')}] for “${CASE.tokens[selectedToken]}”. Batch row 0, token position ${selectedToken}, both coordinates.`;
$$('#case-tokens button').forEach(b=>b.onclick=()=>{selectedToken=+b.dataset.token;tensor()});}
$('batch').oninput=tensor;tensor();
