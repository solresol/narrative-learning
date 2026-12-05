export function rng(seed) {let t=seed>>>0;return ()=>{t=(t+0x6D2B79F5)>>>0;let n=t;n=Math.imul(n^(n>>>15),n|1);n^=n+Math.imul(n^(n>>>7),n|61);return ((n^(n>>>14))>>>0)/4294967296;};}
function shuffle(items,random){const out=items.slice();for(let i=out.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[out[i],out[j]]=[out[j],out[i]];}return out;}
export function partition(raw,seed=2026) {
  const random=rng(seed), groups=[[],[],[]]; if(raw.length<12||raw.length>60) throw Error("Use 12 to 60 rows, with at least six of each class.");
  const features=raw[0]?.x.length;
  if(features<2||features>5||raw.some(r=>r.x.length!==features||r.x.some(v=>!Number.isFinite(v)||Math.abs(v)>1e12)||![0,1].includes(r.y))) throw Error("Use consistent numeric features between −10¹² and 10¹², and exactly two classes.");
  for(const y of [0,1]){
    const rows=shuffle(raw.filter(r=>r.y===y),random);if(rows.length<6) throw Error("Each class needs at least six rows.");
    const val=Math.max(2,Math.floor(rows.length/4)), test=val;
    groups[0].push(...rows.slice(val+test));groups[1].push(...rows.slice(0,val));groups[2].push(...rows.slice(val,val+test));
  }
  return groups.map(g=>shuffle(g,random));
}
export function parseCSV(input){
  if(input.length>131072)throw Error("CSV must be 128 KB or smaller.");
  input=input.replace(/^\uFEFF/,"");const grid=[];let row=[],field="",q=false,closed=false;
  for(let i=0;i<=input.length;i++){let c=input[i];
    if(q){if(c===undefined)throw Error("Unclosed quoted field.");if(c==='"'){if(input[i+1]==='"'){field+='"';i++;}else{q=false;closed=true;}}else{field+=c;}continue;}
    if(c===','||c==='\n'||c==='\r'||c===undefined){row.push(field.trim());field="";closed=false;if(c!==','){if(row.some(Boolean))grid.push(row);row=[];if(c==='\r'&&input[i+1]==='\n')i++;}continue;}
    if(closed){if(c!==" "&&c!=="\t")throw Error("Unexpected text after a quoted field.");continue;}
    if(c==='"'){if(field.trim())throw Error("Unexpected quote in unquoted field.");q=true;field="";continue;}field+=c;
  }
  const names=grid.shift()??[];
  if(names.length<3||names.length>6||names.some(n=>!n||n.length>44)||new Set(names).size!==names.length)throw Error("Use a unique header with 2–5 feature names and a final class column (max 44 characters each).");
  if(grid.length<12||grid.length>60)throw Error("Use 12 to 60 data rows.");
  if(grid.some(r=>r.length!==names.length||r.some(v=>!v)||r.at(-1).length>40))throw Error("Every row needs every field; class names may have at most 40 characters.");
  const classes=[...new Set(grid.map(r=>r.at(-1)))];
  if(classes.length!==2)throw Error("The final column must contain exactly two classes.");
  const raw=grid.map(r=>({x:r.slice(0,-1).map(v=>Number(v)),y:classes.indexOf(r.at(-1))}));partition(raw);return {names:names.slice(0,-1),classes,raw};
}
export function synth(kind,seed,noise){
  const rand=rng(seed), raw=[];
  for(let j=0;j<2;j++)for(let i=0;i<24;i++){
    for(let attempts=0;attempts<2000;attempts++){const a=rand(),b=rand();let y;
      if(kind==="corners")y=Number((a>.5)===(b>.5));
      else if(kind==="orbit")y=Number(Math.hypot(a-.5,b-.5)>.34);
      else y=Number(a+b>1);
      if(rand()<noise)y=1-y;
      if(y===j){raw.push({x:[Math.round(a*100)/100,Math.round(b*100)/100],y});break;}
    }
  }
  return raw;
}
export function grade(rows,p){let right=0;const count=[0,0],hits=[0,0];rows.forEach((r,i)=>{count[r.y]++;if(r.y===p[i]){right++;hits[r.y]++;}});return {right,total:rows.length,balanced:(hits[0]/count[0]+hits[1]/count[1])/2};}
export function baselineRule(rows,names,previous=[]){
  const candidates=[];
  for(let f=0;f<names.length;f++){
    const sorted=[...new Set(rows.map(r=>r.x[f]))].sort((a,b)=>a-b);
    for(let i=1;i<sorted.length;i++){const threshold=+(sorted[i-1]/2+sorted[i]/2).toPrecision(12);
      for(const left of [0,1]){const info={f,threshold,left},score=grade(rows,rows.map(r=>evalBaseline(info,r.x))).balanced;
        candidates.push({...info,score,text:"If "+names[f]+" ≤ "+threshold+", predict "+(left?"B":"A")+"; otherwise predict "+(left?"A":"B")+"."});
      }
    }
  }
  candidates.sort((a,b)=>b.score-a.score);
  return candidates.find(c=>!previous.includes(c.text))??candidates[0]??{f:0,threshold:0,left:0,text:"Always predict A.",constant:0};
}
export function evalBaseline(r,x){return r.constant??(x[r.f]<=r.threshold?r.left:1-r.left);}
export const publicRows = rows=>rows.map(r=>r.x);
export const trainingRows = rows=>rows.map(r=>[...r.x,r.y===0?"A":"B"]);
export function cleanPredictions(out,n){
  if(!out||!Array.isArray(out.labels)||out.labels.length!==n||out.labels.some(v=>!["A","B","?"].includes(v)))throw Error("The browser model did not return one valid prediction per row.");
  return out.labels.map(v=>v==="A"?0:v==="B"?1:null);
}
