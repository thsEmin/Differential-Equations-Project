const N = 48, ALPHA = 0.05, DT = 0.0015, STEPS = 200, AMBIENT = 20, DX = 1 / (N - 1);
// Plate materials. The network learned one diffusivity (silver, α = 0.05 in model units);
// another material with ratio r = α/α_silver follows the same solution at time r·t, with the
// temperature rise divided by r (same heater power, slower spreading). The bare-plate colours
// match the spoon section.
const MATERIALS = {
  silver:    { name: 'Silver',          ratio: 1,              look: [195,200,207] },
  copper:    { name: 'Copper',          ratio: 1.11 / 1.66,    look: [197,112,63] },
  aluminium: { name: 'Aluminium',       ratio: 0.97 / 1.66,    look: [188,194,200] },
};
// Steel and wood are left out: their rescaled times fall below what the network learned.
// One fixed colour scale for every material, so a weaker heater, an earlier time or a
// better conductor looks dimmer. It is set at start-up to cover the hottest material.
let MAX_TEMP = 23.3, SPAN = MAX_TEMP - AMBIENT;
const END_TIME = DT * STEPS, LOW = 0.18, HIGH = 0.82;
const $ = (id) => document.getElementById(id);
const controls = { x: $('heaterX'), y: $('heaterY'), strength: $('strength'), time: $('time') };
const mapCanvas = $('mapCanvas'), heater = $('heater');
const state = { model: null, timer: null, frame: null, playing: null, view: 'map', angle: -0.6, data: null, material: 'silver', ...defaultCamera() };
function defaultCamera(){ return {zoom:1, tilt:Math.PI/6, panX:0, panY:0}; }

async function loadModel() {
  const response = await fetch('model.json');
  if (!response.ok) throw new Error('Could not load model.json');
  state.model = await response.json();
}

function features(row) {
  const [x, y, strength, time] = row;
  const result = [2*x-1, 2*y-1, 2*strength-1, 2*time-1];
  for (const v of [x, y]) for (let k=1;k<=4;k++) result.push(Math.sin(v*k*Math.PI));
  for (const v of [x, y]) for (let k=1;k<=4;k++) result.push(Math.cos(v*k*Math.PI));
  return result;
}

function predict(x, y, strength, seconds) {
  const m=state.model, t=seconds/END_TIME, f=features([x,y,strength,t]);
  const hidden = m.w1[0].map((_,j)=>Math.tanh(f.reduce((sum,v,i)=>sum+v*m.w1[i][j],m.b1[j])));
  const rise = new Float64Array(N*N);
  for (let i=0;i<rise.length;i++) {
    let value=m.b2[i]; for(let j=0;j<hidden.length;j++) value+=hidden[j]*m.w2[j][i];
    const r=Math.floor(i/N), c=i%N;
    const mask=(r===0||r===N-1||c===0||c===N-1)?0:1;
    rise[i]=AMBIENT+value*t*mask;
  }
  return rise;
}

function solve(x,y,strength,steps,alpha=ALPHA) {
  const u=new Float64Array(N*N), next=new Float64Array(N*N);
  const power=new Float64Array(N*N);
  for(let r=0;r<N;r++) for(let c=0;c<N;c++) {
    const px=c*DX, py=r*DX;
    power[r*N+c]=strength*20*Math.exp(-((px-x)**2+(py-y)**2)/(2*.08**2));
  }
  for(let s=0;s<steps;s++) {
    for(let r=1;r<N-1;r++) for(let c=1;c<N-1;c++) {
      const i=r*N+c, lap=(u[i+N]+u[i-N]+u[i+1]+u[i-1]-4*u[i])/(DX*DX);
      next[i]=u[i]+DT*(alpha*lap+power[i]);
    }
    u.set(next);
  }
  for(let i=0;i<u.length;i++)u[i]+=AMBIENT;
  return u;
}

const ratio=()=>MATERIALS[state.material].ratio;
function predictMaterial(x,y,strength,seconds) {
  const r=ratio(), field=predict(x,y,strength,seconds*r);
  for(let i=0;i<field.length;i++) field[i]=AMBIENT+(field[i]-AMBIENT)/r;
  return field;
}
const solveMaterial=(x,y,strength,steps)=>solve(x,y,strength,steps,ALPHA*ratio());
function setScale() {
  let top=0;
  for(const m of Object.values(MATERIALS)) top=Math.max(top,Math.max(...solve(.5,.5,1.4,STEPS,ALPHA*m.ratio)));
  MAX_TEMP=Math.ceil(top*2)/2; SPAN=MAX_TEMP-AMBIENT;
}
const plateRim=()=>rgb(MATERIALS[state.material].look);
function rmse(a,b,where=null) {let sum=0,n=0;for(let i=0;i<a.length;i++)if(!where||where(i)){sum+=(a[i]-b[i])**2;n++;}return Math.sqrt(sum/Math.max(1,n));}
function median(v){v.sort((a,b)=>a-b);return v[Math.floor(v.length/2)];}
function elapsed(fn){const start=performance.now();fn();return performance.now()-start;}
function benchmark(x,y,strength,steps){
  const modelTimes=[],solverTimes=[];
  for(let i=0;i<7;i++) modelTimes.push(elapsed(()=>predictMaterial(x,y,strength,steps*DT)));
  for(let i=0;i<7;i++) solverTimes.push(elapsed(()=>solveMaterial(x,y,strength,steps)));
  return {model:median(modelTimes),solver:median(solverTimes)};
}

/* ---------- colour ---------- */
const clamp=(v,low,high)=>Math.max(low,Math.min(high,v));
const palette=[[23,19,44],[70,28,104],[131,35,103],[187,47,78],[229,87,47],[247,174,56],[255,243,130]];
function heatColor(temp) {
  const z=clamp((temp-AMBIENT)/SPAN,0,0.999999)*(palette.length-1),i=Math.floor(z),q=z-i;
  return palette[i].map((v,k)=>Math.round(v*(1-q)+palette[i+1][k]*q));
}
const rgb=(c)=>`rgb(${c.map(Math.round).join(',')})`;

// Bilinear reading between grid points; u and v run from 0 to 1.
function sample(field,u,v) {
  const gx=clamp(u,0,1)*(N-1), gy=clamp(v,0,1)*(N-1);
  const c=Math.min(N-2,Math.floor(gx)), r=Math.min(N-2,Math.floor(gy)), a=gx-c, b=gy-r, i=r*N+c;
  return (field[i]*(1-a)+field[i+1]*a)*(1-b)+(field[i+N]*(1-a)+field[i+N+1]*a)*b;
}

/* ---------- map ---------- */
function drawMap(values,x,y) {
  const ctx=mapCanvas.getContext('2d'), tile=mapCanvas.width/N;
  for(let r=0;r<N;r++)for(let c=0;c<N;c++){
    ctx.fillStyle=rgb(heatColor(values[r*N+c]));
    ctx.fillRect(c*tile,(N-1-r)*tile,tile+.5,tile+.5);
  }
  const hx=x*(mapCanvas.width-1), hy=(1-y)*(mapCanvas.height-1);
  ctx.strokeStyle='rgba(255,255,255,.85)';ctx.lineWidth=2;
  ctx.beginPath();ctx.arc(hx,hy,7,0,Math.PI*2);ctx.stroke();
  ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(hx,hy,2,0,Math.PI*2);ctx.fill();
}

const CAMERA_X=300, CAMERA_Y=360, ZOOM_MIN=0.6, ZOOM_MAX=6, TILT_MIN=0.1, TILT_MAX=1.45;
function drawSurface(field,x,y) {
  const ctx=mapCanvas.getContext('2d'), size=600;
  ctx.save(); ctx.scale(mapCanvas.width/size,mapCanvas.height/size);
  const cos=Math.cos(state.angle), sin=Math.sin(state.angle), tilt=state.tilt, scale=400*state.zoom;
  const cx=CAMERA_X+state.panX, cy=CAMERA_Y+state.panY;
  const project=(u,v,temp)=>{
    const px=u-0.5, py=v-0.5, rx=px*cos-py*sin, ry=px*sin+py*cos, z=(temp-AMBIENT)/SPAN*0.5;
    return [cx+rx*scale, cy-(ry*Math.sin(tilt)+z*Math.cos(tilt))*scale, ry];
  };
  ctx.fillStyle='#17132c'; ctx.fillRect(0,0,size,size);
  const points=[];
  for(let r=0;r<N;r++) for(let c=0;c<N;c++) points.push(project(c*DX,r*DX,field[r*N+c]));
  const quads=[];
  for(let r=0;r<N-1;r++) for(let c=0;c<N-1;c++) {
    const ids=[r*N+c,r*N+c+1,(r+1)*N+c+1,(r+1)*N+c];
    quads.push({ids,depth:ids.reduce((s,i)=>s+points[i][2],0),temp:ids.reduce((s,i)=>s+field[i],0)/4});
  }
  quads.sort((a,b)=>b.depth-a.depth);
  ctx.lineWidth=0.7;
  for(const quad of quads) {
    ctx.beginPath();
    quad.ids.forEach((i,k)=>ctx[k?'lineTo':'moveTo'](points[i][0],points[i][1]));
    ctx.closePath();
    ctx.fillStyle=rgb(heatColor(quad.temp)); ctx.fill();
    ctx.strokeStyle='rgba(255,255,255,.16)'; ctx.stroke();
  }
  ctx.strokeStyle=plateRim(); ctx.lineWidth=5; ctx.lineJoin='round'; ctx.beginPath();
  [[0,0],[1,0],[1,1],[0,1]].forEach(([u,v],k)=>{ const p=project(u,v,AMBIENT); ctx[k?'lineTo':'moveTo'](p[0],p[1]); });
  ctx.closePath(); ctx.stroke();
  const foot=project(x,y,AMBIENT), top=project(x,y,sample(field,x,y));
  ctx.strokeStyle='#fff'; ctx.lineWidth=1.5; ctx.setLineDash([5,4]);
  ctx.beginPath(); ctx.moveTo(foot[0],foot[1]); ctx.lineTo(top[0],top[1]); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle='#fff'; ctx.beginPath(); ctx.arc(top[0],top[1],4,0,Math.PI*2); ctx.fill();
  ctx.font='16px "IBM Plex Mono",monospace'; ctx.fillText('Height and colour show temperature',18,30);
  ctx.fillStyle='rgba(255,255,255,.6)'; ctx.fillText(`${MATERIALS[state.material].name.toUpperCase()} · ZOOM ×${state.zoom.toFixed(1)} · TILT ${Math.round(state.tilt*180/Math.PI)}°`,18,54);
  ctx.textAlign='right'; ctx.fillText('At heater '+sample(field,x,y).toFixed(2)+'°',size-18,30); ctx.textAlign='left';
  ctx.restore();
}

/* ---------- rendering ---------- */
function render() {
  if(!state.data) return;
  const {prediction,x,y}=state.data, surface=state.view==='surface';
  if(surface) drawSurface(prediction,x,y); else drawMap(prediction,x,y);
  heater.hidden=surface;
  heater.style.left=`${x*100}%`; heater.style.top=`${(1-y)*100}%`;
}

function update(){
  state.frame=null;
  if(!state.model) return;
  const x=+controls.x.value,y=+controls.y.value,strength=+controls.strength.value,seconds=+controls.time.value;
  $('xOut').value=x.toFixed(2);$('yOut').value=y.toFixed(2);$('strengthOut').value=strength.toFixed(2);$('timeOut').value=seconds.toFixed(3);
  const steps=Math.round(seconds/DT),reference=solveMaterial(x,y,strength,steps),prediction=predictMaterial(x,y,strength,seconds);
  state.data={reference,prediction,x,y};
  render();
  $('tempRange').textContent=`SCALE ${AMBIENT.toFixed(1)}° — ${MAX_TEMP.toFixed(1)}° · PEAK ${Math.max(...prediction).toFixed(2)}°`;
  $('peak').textContent=`${Math.max(...prediction).toFixed(2)}°`;
  $('solverPeak').textContent=`solver reference ${Math.max(...reference).toFixed(2)}°`;
  $('rmse').textContent=rmse(reference,prediction).toFixed(4);
  const hottest=Math.max(...reference)-AMBIENT;
  $('hotError').textContent=rmse(reference,prediction,i=>reference[i]-AMBIENT>=hottest*.5).toFixed(4);
  $('speedup').textContent='—'; $('times').textContent='measuring…'; $('modelTime').textContent='calculating…';
  clearTimeout(state.timer);
  state.timer=setTimeout(()=>{
    const timing=benchmark(x,y,strength,steps);
    $('speedup').textContent=`${(timing.solver/Math.max(timing.model,.00001)).toFixed(1)}×`;
    $('times').textContent=`solver ${timing.solver.toFixed(2)} ms`;
    $('modelTime').textContent=`${timing.model.toFixed(3)} ms`;
  },300);
}
function schedule(){ if(!state.frame) state.frame=requestAnimationFrame(update); }

/* ---------- animation ---------- */
function stop() {
  cancelAnimationFrame(state.playing); state.playing=null; $('play').textContent='▶ Play heat spreading';
}
function play() {
  if(state.playing) return stop();
  const start=+controls.time.value>=END_TIME-1e-9?0:+controls.time.value, began=performance.now(), duration=6000;
  $('play').textContent='❚❚ Pause';
  const tick=(now)=>{
    const time=Math.min(END_TIME,start+Math.max(0,now-began)/duration*END_TIME);
    controls.time.value=time; update();
    if(time<END_TIME) state.playing=requestAnimationFrame(tick); else stop();
  };
  state.playing=requestAnimationFrame(tick);
}

/* ---------- interaction ---------- */
function position(event) {
  const box=mapCanvas.getBoundingClientRect();
  return {u:clamp((event.clientX-box.left)/box.width,0,1),v:clamp(1-(event.clientY-box.top)/box.height,0,1)};
}
function moveHeater(u,v) {
  controls.x.value=clamp(u,LOW,HIGH); controls.y.value=clamp(v,LOW,HIGH); schedule();
}
// Canvas point in the 600-unit space the surface is drawn in.
function surfacePoint(clientX,clientY) {
  const box=mapCanvas.getBoundingClientRect();
  return [(clientX-box.left)/box.width*600,(clientY-box.top)/box.height*600];
}
// Zoom by a factor, keeping the given canvas point fixed on screen.
function zoomAt(factor,px=CAMERA_X,py=CAMERA_Y) {
  const next=clamp(state.zoom*factor,ZOOM_MIN,ZOOM_MAX), k=next/state.zoom;
  state.panX=px-CAMERA_X-(px-CAMERA_X-state.panX)*k;
  state.panY=py-CAMERA_Y-(py-CAMERA_Y-state.panY)*k;
  state.zoom=next; render();
}
const touches=new Map();
let drag=null, touched=false, pinch=null;
function pinchState() {
  const [a,b]=[...touches.values()];
  return {dist:Math.hypot(a.x-b.x,a.y-b.y),mid:[(a.x+b.x)/2,(a.y+b.y)/2]};
}
function startDrag(event) {
  touched=event.pointerType==='touch';
  if(state.view==='surface') {
    touches.set(event.pointerId,{x:event.clientX,y:event.clientY});
    if(touches.size===2) { pinch=pinchState(); drag=null; }
    else drag={rotate:true,pan:event.shiftKey,lastX:event.clientX,lastY:event.clientY};
  }
  else if(event.currentTarget===heater||!touched) { drag={rotate:false}; if(event.currentTarget!==heater) { const p=position(event); moveHeater(p.u,p.v); } }
  else return;
  event.currentTarget.setPointerCapture(event.pointerId); event.preventDefault();
}
function moveDrag(event) {
  if(state.view==='surface') {
    if(!touches.has(event.pointerId)) return;
    touches.set(event.pointerId,{x:event.clientX,y:event.clientY});
    if(pinch&&touches.size===2) {
      const now=pinchState(), [mx,my]=surfacePoint(...now.mid), [ox,oy]=surfacePoint(...pinch.mid);
      state.panX+=mx-ox; state.panY+=my-oy;
      zoomAt(now.dist/Math.max(1,pinch.dist),mx,my); pinch=now; return;
    }
    if(!drag) return;
    const dx=event.clientX-drag.lastX, dy=event.clientY-drag.lastY; drag.lastX=event.clientX; drag.lastY=event.clientY;
    if(drag.pan||event.shiftKey) { const box=mapCanvas.getBoundingClientRect(); state.panX+=dx/box.width*600; state.panY+=dy/box.height*600; }
    else { state.angle+=dx*0.012; state.tilt=clamp(state.tilt+dy*0.008,TILT_MIN,TILT_MAX); }
    render(); return;
  }
  const p=position(event);
  if(drag) moveHeater(p.u,p.v);
}
for(const target of [mapCanvas,heater]) {
  target.addEventListener('pointerdown',startDrag);
  target.addEventListener('pointermove',moveDrag);
  for(const name of ['pointerup','pointercancel']) target.addEventListener(name,(event)=>{
    touches.delete(event.pointerId); pinch=null; drag=null;
  });
}
mapCanvas.addEventListener('wheel',(event)=>{
  if(state.view!=='surface') return;
  event.preventDefault();
  zoomAt(Math.exp(-event.deltaY*0.0015),...surfacePoint(event.clientX,event.clientY));
},{passive:false});
mapCanvas.addEventListener('dblclick',()=>{ if(state.view==='surface') resetCamera(); });
function resetCamera(){ Object.assign(state,defaultCamera()); render(); }
$('zoomIn').addEventListener('click',()=>zoomAt(1.25));
$('zoomOut').addEventListener('click',()=>zoomAt(0.8));
$('zoomReset').addEventListener('click',resetCamera);
// On touch screens a tap moves the heater, so swiping still scrolls the page.
mapCanvas.addEventListener('click',(event)=>{
  if(!touched||state.view==='surface') return;
  const p=position(event); moveHeater(p.u,p.v);
});
heater.addEventListener('keydown',(event)=>{
  const move={ArrowLeft:[-.01,0],ArrowRight:[.01,0],ArrowUp:[0,.01],ArrowDown:[0,-.01]}[event.key];
  if(!move) return;
  event.preventDefault(); moveHeater(+controls.x.value+move[0],+controls.y.value+move[1]);
});
mapCanvas.addEventListener('keydown',(event)=>{
  if(state.view!=='surface') return;
  const k=event.key;
  if(k==='ArrowLeft'||k==='ArrowRight') state.angle+=k==='ArrowLeft'?-.15:.15;
  else if(k==='ArrowUp'||k==='ArrowDown') state.tilt=clamp(state.tilt+(k==='ArrowDown'?.08:-.08),TILT_MIN,TILT_MAX);
  else if(k==='+'||k==='=') return event.preventDefault(), zoomAt(1.25);
  else if(k==='-'||k==='_') return event.preventDefault(), zoomAt(0.8);
  else if(k==='0') return event.preventDefault(), resetCamera();
  else return;
  event.preventDefault(); render();
});

for(const button of document.querySelectorAll('[data-view]')) button.addEventListener('click',()=>{
  state.view=button.dataset.view;
  for(const other of document.querySelectorAll('[data-view]')) other.setAttribute('aria-pressed',String(other===button));
  const surface=state.view==='surface';
  mapCanvas.classList.toggle('rotating',surface);
  if(surface) mapCanvas.tabIndex=0; else mapCanvas.removeAttribute('tabindex');
  mapCanvas.setAttribute('aria-label',surface?'Three-dimensional view of predicted temperature':'Predicted temperature map');
  $('zoomControls').hidden=!surface;
  $('viewNote').textContent=surface?'Scroll or pinch to zoom · drag to turn and tilt · shift-drag to move':'Predicts the whole plate in one pass';
  render();
});
for(const input of Object.values(controls))input.addEventListener('input',()=>{ if(input===controls.time) stop(); schedule(); });
$('play').addEventListener('click',play);
for(const button of document.querySelectorAll('[data-plate-material]')) button.addEventListener('click',()=>{
  state.material=button.dataset.plateMaterial;
  for(const other of document.querySelectorAll('[data-plate-material]')) other.setAttribute('aria-pressed',String(other===button));
  document.querySelector('.plate').style.setProperty('--rim',plateRim());
  $('materialNote').textContent=`α = ${(ALPHA*ratio()).toPrecision(2)} model units`;
  schedule();
});

// Figure 1: solver snapshots of one heater, sharing a colour scale.
function drawEvolution() {
  const canvases=[...document.querySelectorAll('[data-time]')];
  const fields=canvases.map(c=>solve(0.4,0.55,1,Math.round(+c.dataset.time/DT)));
  const top=Math.max(...fields[fields.length-1]);
  canvases.forEach((canvas,k)=>{
    const ctx=canvas.getContext('2d'), tile=canvas.width/N;
    for(let r=0;r<N;r++)for(let c=0;c<N;c++){
      ctx.fillStyle=rgb(heatColor(AMBIENT+(fields[k][r*N+c]-AMBIENT)/(top-AMBIENT)*SPAN));
      ctx.fillRect(c*tile,(N-1-r)*tile,tile,tile);
    }
  });
  $('figureMax').textContent=`${top.toFixed(1)}°`;
}

setScale();
drawEvolution();
$('play').disabled=true;
loadModel().then(()=>{ $('status').textContent='LIVE SIMULATION'; $('play').disabled=false; update(); }).catch(error=>{
  $('status').textContent='MODEL NOT LOADED';
  document.querySelector('.lab-card').insertAdjacentHTML('afterbegin',`<p class="load-error">The trained model could not be loaded. Try refreshing the page. When running locally, serve this folder through a web server.</p>`);
  console.error(error);
});
