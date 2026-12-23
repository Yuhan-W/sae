const el = id => document.getElementById(id);
const param = new URLSearchParams(location.search);
const unique = items => [...new Set(items)];
function choices(id,items,value){
  el(id).replaceChildren(...items.map(x => new Option(x,x)));
  if(items.includes(value)) el(id).value=value;
}
const startup=records[Number(param.get('i')) || 0];
choices('model',unique(records.map(x=>x.model)),startup.model);
choices('scene',unique(records.map(x=>x.name)),startup.name);
if(param.has('i')) document.querySelector('main').classList.add('print');
const colors=[[22,77,135],[145,186,213],[252,252,250],[245,182,122],[173,56,38]];
const lut=Array.from({length:1025},(_,i)=>{
  const j=Math.min(3,i>>8), f=i/256-j;
  return colors[j].map((v,k)=>Math.round(v+(colors[j+1][k]-v)*f));
});
const read=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const pct=n=>(n*100).toFixed(1)+'%';
let d,fields,n,limit,locked=false,p=40,r=0;
for(let a=0;a<2;a++){
  el('maps').insertAdjacentHTML('beforeend','<div class="flex group"><h2 id="h'+a+'"></h2><small id="s'+a+'"></small></div><div class="grid" id="g'+a+'"></div>');
  for(let b=0;b<3;b++){
    el('g'+a).insertAdjacentHTML('beforeend','<div><h3 id="t'+a+b+'"></h3><canvas id="c'+a+b+'"></canvas></div>');
    el('detail').insertAdjacentHTML('beforeend','<div><small>'+['Field','Tuning'][a]+' · '+['Raw','4D','Error'][b]+'</small><canvas id="z'+a+b+'"></canvas></div>');
  }
}
function slice(a,b,o){
  const m=a?9:n, c=document.createElement('canvas');
  c.width=c.height=m;
  const ctx=c.getContext('2d'), im=ctx.createImageData(m,m);
  for(let i=0;i<m*m;i++){
    let v=fields[b][a?i*n*n+o:o*n*n+i]/limit;
    if(b===2)v*=Number(el('amp').value);
    im.data.set(lut[Math.max(0,Math.min(1024,Math.round(512+512*v)))],4*i);
    im.data[4*i+3]=255;
  }
  ctx.putImageData(im,0,0);return c;
}
function probe(){
  for(let a=0;a<2;a++)for(let b=0;b<3;b++){
    const c=el('z'+a+b),m=a?9:n,i=a?p:r;
    c.width=c.height=m*10;
    const ctx=c.getContext('2d');ctx.imageSmoothingEnabled=false;
    ctx.drawImage(slice(a,b,a?r:p),0,0,c.width,c.height);
    ctx.strokeStyle='#142331';ctx.lineWidth=2;ctx.strokeRect(i%m*10,Math.floor(i/m)*10,10,10);
  }
  const val=fields.map(f=>f[p*n*n+r].toFixed(4));
  el('info').innerHTML='<strong>Target ('+(p%9-4)+', '+(Math.floor(p/9)-4)+') &nbsp; Receiver ('+(r%n)+', '+Math.floor(r/n)+')</strong><p>Raw '+val[0]+' &nbsp; 4D '+val[1]+'<br>Error '+val[2]+' · '+(locked?'Frozen':'Hover to inspect')+'</p>';
}
function toggle(){locked=!locked;el('lock').textContent=locked?'Release probe':'Freeze probe';probe()}
el('lock').onclick=toggle;
function draw(a,b){
  const c=el('c'+a+b), outer=a?n:9,inner=a?9:n, tile=inner*6,gap=4,stride=tile+gap;
  c.width=c.height=outer*stride-gap;
  const ctx=c.getContext('2d');ctx.imageSmoothingEnabled=false;
  ctx.fillStyle='#d6dfe5';ctx.fillRect(0,0,c.width,c.height);
  for(let o=0;o<outer*outer;o++)ctx.drawImage(slice(a,b,o),o%outer*stride,Math.floor(o/outer)*stride,tile,tile);
  function point(event){
    if(locked)return;
    const rect=c.getBoundingClientRect(), x=(event.clientX-rect.left)*c.width/rect.width,y=(event.clientY-rect.top)*c.height/rect.height;
    if(x<0||y<0||x>=c.width||y>=c.height||x%stride>=tile||y%stride>=tile)return;
    const i=Math.floor(y/stride)*outer+Math.floor(x/stride),j=Math.floor(y%stride/6)*inner+Math.floor(x%stride/6);
    [p,r]=a?[j,i]:[i,j];probe();
  }
  c.onpointermove=point;c.onclick=e=>{point(e);toggle()};
}
function update(initial=false){
  const rows=records.filter(x=>x.model===el('model').value&&x.name===el('scene').value);
  const l=initial?startup.label:el('mode').value;
  choices('mode',rows.map(x=>x.label),l.startsWith('Block')&&rows.length>2?rows[3].label:l);
  d=rows[el('mode').selectedIndex];n=d.side;r=Math.floor(n/2)*(n+1);
  const raw=read(d.raw),fit=read(d.fit);
  fields=[raw,fit,raw.map((x,i)=>x-fit[i])];
  limit=raw.map(Math.abs).sort()[Math.floor(.995*raw.length)];
  const cross=n===9, donor=d.label==='Frozen donors', single=d.label.startsWith('Block');
  const u=cross?'object position':'patch',amp=el('amp').value;
  el('title').textContent=d.model+'   /   '+d.name;
  el('desc').textContent=d.label+'   ·   '+(single?'Single head':'Mean over heads')+'   ·   '+(cross?'Crossed within each trajectory':'Fixed receiving image');
  el('thumb').hidden=cross;
  if(!cross)el('thumb').src='data:image/jpeg;base64,'+d.image;
  el('scale').innerHTML='Centered score &nbsp; −'+limit.toFixed(3)+' <i class="legend"></i> +'+limit.toFixed(3)+' &nbsp;·&nbsp; white = 0';
  el('metric').innerHTML='<b>'+pct(d.coverage)+'</b><p>'+(donor?'Frozen prediction':'4D coverage')+'</p>';
  el('h0').textContent='A   /   Response across '+(cross?'object positions':'the image');
  el('h1').textContent='B   /   Tuning over target positions';
  el('s0').textContent='9 × 9 targets   ·   each tile spans '+n+' × '+n+' '+(cross?'positions':'patches');
  el('s1').textContent=n+' × '+n+' receivers   ·   each tile spans 9 × 9 targets';
  for(let a=0;a<2;a++)for(let b=0;b<3;b++){
    el('t'+a+b).textContent=['Raw kernel',donor?'Frozen 4D prediction':'4D reconstruction','Residual ×'+amp][b];
    draw(a,b);
  }
  el('foot').textContent=(donor?'Fit on eight donor trajectories.':'Projected on x, y, x² and y² along the target grid.')+' Same scale in both views, clipped at the 99.5th percentile of |raw score|.'+(d.label==='Held-out mean'&&!cross?' Coverage before head averaging: '+pct(d.stacked)+'.':'');
  if(locked)toggle();else probe();
}
for(const id of ['model','scene','mode','amp'])el(id).onchange=()=>update();
update(true);
if(typeof figureReady==='function')figureReady();
