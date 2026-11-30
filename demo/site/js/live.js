'use strict';
/* ════════════════════════════════════════════════════════════════
   LIVE — connects the page to the Python simulation.

   Real episodes stream from GET /api/run (demo/episode_stream.py): every action,
   reward, delivery and score comes from the environment and its grader. Without a
   server the page falls back to the scripted showcase in sim.js, and says so.
   ════════════════════════════════════════════════════════════════ */

const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const $=id=>document.getElementById(id);
const SHOWCASE='showcase';
const DEFAULT_TASK='earthquake_relief';

const MODE={real:false, server:false, total:6, ended:false, shown:0, agents:null, info:{}, model:null};
const activeAgents=()=>AGENTS.filter(a=>!MODE.agents||MODE.agents.includes(a.id));

const lineKey=(a,b)=>[a,b].sort().join('|');
const ROAD_BY_LINE=Object.fromEntries(ROAD_ROUTES.filter(r=>CORE_ROADS.has(r.id)).map(r=>[lineKey(r.from,r.to),r.id]));
const SEA_BY_LINE=Object.fromEntries(SEA_ROUTES.map(r=>[lineKey(r.from,r.to),r.id]));
const COALITION=/COALITION/;

/* ────────── Reading an episode ────────── */
async function* ndjson(resp){
  const reader=resp.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf='';
  try{
    for(;;){
      const {value,done}=await reader.read();
      if(done)break;
      buf+=value;
      for(let i;(i=buf.indexOf('\n'))>=0;buf=buf.slice(i+1)){
        const line=buf.slice(0,i).trim();
        if(line)yield JSON.parse(line);
      }
    }
    if(buf.trim())yield JSON.parse(buf);
  }finally{ reader.cancel().catch(()=>{}); }
}
async function openEpisode(policy){
  const q=new URLSearchParams({task_id:$('c-task').value,policy,seed:$('c-seed').value||'42',
                               live:$('c-live').checked,sea:$('c-sea').checked});
  const resp=await fetch('/api/run?'+q);
  if(!resp.ok){
    const body=await resp.json().catch(()=>({}));
    throw new Error(typeof body.detail==='string'?body.detail:`The server returned ${resp.status}`);
  }
  return ndjson(resp);
}

/* ────────── Server event → the turn record the page draws ────────── */
function cargoState(c){
  if(c.status==='DELIVERED')return'delivered';
  if(c.status==='LATE')return'late';
  if(c.spoiled)return'spoiled';
  return c.status==='BLOCKED'?'missed':'queued';
}
function toTurn(ev){
  const prev=TURNS[ev.turn-1];
  const blocked=ev.blocked.map(k=>ROAD_BY_LINE[k]).filter(Boolean);
  const seaBlocked=ev.sea_blocked.map(k=>SEA_BY_LINE[k]).filter(Boolean);
  const vehicle=j=>({from:j.from,to:j.to,dist:j.km,label:j.label,cargo:j.cargo,agent:j.agent,tons:j.tons,
    eta:`${j.turns_left} turns`,color:(AGENTS.find(a=>a.id===j.agent)||{}).color||'#00d4ff'});
  const trucks=ev.journeys.filter(j=>j.mode!=='sea').map(j=>({...vehicle(j),routeId:ROAD_BY_LINE[j.line]}));
  const ships=ev.journeys.filter(j=>j.mode==='sea').map(j=>({...vehicle(j),seaRouteId:SEA_BY_LINE[j.line]}));
  const cargoStatus=Object.fromEntries(ev.cargo.map(c=>[c.id,cargoState(c)]));
  const shut=blocked.length+seaBlocked.length;
  const plural=(n,w)=>`${n} ${w}${n===1?'':'s'}`;
  const moved=[trucks.length&&plural(trucks.length,'truck'),ships.length&&plural(ships.length,'ship')].filter(Boolean);
  return {
    turn:ev.turn, otif:ev.otif, delivered:ev.deliveries, score:ev.score,
    icon:ev.turn===0?'🚀':ships.length?'🚢':trucks.length?'🚚':'⏳',
    label:ev.turn===0?'Init':moved.length?plural(trucks.length+ships.length,'delivery').replace('deliverys','deliveries'):'',
    title:ev.turn===0?'Agents Deployed':`Turn ${ev.turn}: ${ev.deliveries}/${ev.total} delivered`,
    sub:`${moved.length?moved.join(' and ')+' arrived':'No deliveries'}. ${shut?plural(shut,'route')+' closed':'All routes open'}.`,
    spoiled:ev.cargo.filter(c=>c.spoiled).length,
    blocked, seaBlocked, recovering:prev?prev.blocked.filter(r=>!blocked.includes(r)):[],
    disruptions:G_DIS.length, openRoutes:CORE_ROADS.size+($('c-sea').checked?SEA_ROUTES.length:0)-shut,
    cargoStatus, trucks, ships, coalitions:ev.coalitions, cheats:ev.cheats, cold:ev.cold, memory:ev.memory,
    agentActions:Object.fromEntries(activeAgents().map(a=>{
      const x=ev.actions[a.id], region=MODE.info[a.id]?.region;
      if(!x)return[a.id,{action:'READY',r:0,badge:'wait',reason:'Waiting for the first turn.',region}];
      return[a.id,{action:x.action,r:x.r,reason:x.reasoning,source:x.source,region,
        badge:COALITION.test(x.action)?'coal':x.action==='WAIT'?'wait':'act'}];
    })),
    logs:ev.logs.map(l=>({i:esc(l.icon),x:esc(l.text)})),
  };
}
function loadStart(ev){
  MODE.agents=ev.agents; MODE.info=ev.agent_info; MODE.total=ev.max_turns+1; MODE.model=ev.model;
  G_SEED=ev.seed;
  G_DIS=ev.disruption_info.map(d=>({type:d.type,sev:d.severity,
    city:d.nodes.slice(0,2).join(', ')+(d.nodes.length>2?` +${d.nodes.length-2}`:'')}));
  G_CARGO=ev.cargo_info.map(c=>({id:c.id,type:c.type,from:c.from,to:c.to,com:`${c.tons}t · due T${c.deadline}`}));
  TURNS=[]; TURNS[0]=toTurn(ev);
}

/* ────────── Playing an episode ────────── */
let EPISODE=null;
function startEpisode(){
  if(EPISODE)return;
  const ep=EPISODE={done:false,error:null,end:null,wake:()=>{}};
  const token=runToken;
  (async()=>{
    try{
      for await(const ev of await openEpisode($('c-policy').value)){
        if(token!==runToken)return;
        if(ev.type==='start'){ loadStart(ev); setChip(); }
        else if(ev.type==='frame')TURNS[ev.turn]=toTurn(ev);
        else if(ev.type==='end')ep.end=ev;
        else if(ev.type==='notice')logLine('⚠️',ev.text);
        else if(ev.type==='error')throw new Error(ev.text);
        ep.wake();
      }
      if(!ep.end)throw new Error('The connection closed before the episode finished');
    }catch(e){ ep.error=e; }
    ep.done=true; ep.wake();
  })();
}
/* True once turn t can be drawn, false if the episode ended before it */
async function haveTurn(t){
  if(!MODE.real)return t<TURNS.length;
  const ep=EPISODE;
  while(ep&&ep===EPISODE){
    if(t>0&&TURNS[t])return true;
    if(ep.error)throw ep.error;
    if(ep.done)return false;
    if(t===0&&TURNS[0])return true;
    await new Promise(r=>ep.wake=r);
  }
  return false;
}
function finishRun(){
  MODE.ended=true;
  if(!MODE.real){renderFooter(simTurn);return;}
  const e=EPISODE.end, verdict=e.passed?'PASS':'FAIL', last=TURNS[TURNS.length-1];
  last.label=verdict; last.icon=e.passed?'🏆':'❌';
  renderFooter(simTurn);
  $('m-score').textContent=e.score.toFixed(4);
  bannerText(last.icon,`${verdict} — grader score ${e.score.toFixed(4)}`,`${e.turns} turns. ${last.delivered}/${Object.keys(last.cargoStatus).length} delivered.`,4200);
  GameFX.finale(e.passed);
  logLine('📊',Object.entries(e.breakdown).map(([k,v])=>`${k}: ${v}`).join(' · '));
  logLine('🤖','Actions chosen by: '+Object.entries(e.actions_chosen_by).map(([k,v])=>`${v} ${k}`).join(', '));
  logLine(last.icon,`Grader: ${verdict}, score ${e.score.toFixed(4)}. Press New Scenario to play again.`);
}
function logLine(icon,text){
  const item=document.createElement('div');item.className='log-item new';
  item.innerHTML=`<span class="log-icon">${esc(icon)}</span><span class="log-text">${esc(text)}</span>`;
  $('event-log').prepend(item);
}
function showError(e){
  bannerText('⚠️','Could not run this scenario',e.message,6000);
  logLine('⚠️',e.message);
}

/* ────────── Scenarios ────────── */
async function loadScenario(){
  clearBoard(); EPISODE=null;
  const token=runToken, showcase=$('c-task').value===SHOWCASE||!MODE.server;
  MODE.real=!showcase;
  document.body.classList.toggle('mode-real',MODE.real);
  $('hud-eta-l').textContent=MODE.real?'To spare':'ETA';
  $('hud-heal-l').textContent=MODE.real?'Now closed':'Heal ETA';
  btn('btn-play').disabled=btn('btn-next').disabled=true;
  if(showcase){
    MODE.agents=null; MODE.total=6;
    generateScenario(); setNetwork(()=>true,true); setChip(); showStart();
    return;
  }
  setNetwork(id=>CORE_ROADS.has(id),$('c-sea').checked);
  setChip();
  try{
    // Read only the opening position, with the free policy, so nothing is spent until Run
    for await(const ev of await openEpisode('heuristic')){
      if(token!==runToken)return;
      if(ev.type==='error')throw new Error(ev.text);
      if(ev.type==='start'){ loadStart(ev); showStart(); break; }
    }
  }catch(e){ if(token===runToken)showError(e); }
}
function newScenario(){
  if(MODE.server&&$('c-task').value!==SHOWCASE)$('c-seed').value=Math.floor(Math.random()*100000);
  loadScenario();
}
function setChip(){
  const chip=$('mode-chip'), llm=$('c-policy').value==='llm';
  const text=!MODE.real?'SCRIPTED SHOWCASE':llm?`REAL RUN · ${(MODE.model||'LLM').split('/').pop()}`:'REAL RUN · HEURISTIC';
  chip.textContent=text; chip.className='mode-chip'+(MODE.real?' real':'');
  chip.title=MODE.real?'Every action and score comes from the Python environment and its grader'
                      :'A browser animation with scripted agents. Nothing here is a measured result.';
  $('nav-mode').textContent=MODE.real?'REAL SIMULATION':'SCRIPTED SHOWCASE';
}

/* ────────── Intelligence panels, from the real episode ────────── */
function renderRealIntel(t){
  const td=TURNS[t], out=[];
  activeAgents().forEach(a=>{
    let trust=1, seen=0, last='none';
    for(let i=1;i<=t;i++){
      const x=TURNS[i].agentActions[a.id]; last=x.action;
      trust+=/ACCEPT_BID|JOIN_COALITION|PROPOSE_COALITION/.test(x.action)?.12:x.action==='WAIT'?-.05:.05;
      [...TURNS[i].trucks,...TURNS[i].ships].forEach(j=>{ if(j.agent===a.id)seen=Math.max(seen,j.tons); });
    }
    trust=Math.max(0,Math.min(2,trust));
    const n=Math.round(trust*5);
    out.push(`<strong>${esc(a.label)}</strong>`,
      `  <span class="trust-bar">[${'█'.repeat(n)}${'░'.repeat(10-n)}]</span> ${trust.toFixed(2)}  can carry ${seen?`≥${seen}t`:'unknown'}  last=${esc(last)}`);
  });
  out.push('',`<span style="color:var(--muted)">Trust is a display rule: cooperative acts raise it, waiting lowers it.</span>`);
  $('tom-body').innerHTML=out.join('\n');

  const o=['<strong>═══ OVERSEER — episode audit ═══</strong>',''];
  o.push(td.coalitions?`✓ ${td.coalitions} active coalition${td.coalitions===1?'':'s'}`:'⚠ No active coalitions');
  o.push(td.cheats?`🚨 Anti-cheat raised ${td.cheats} time${td.cheats===1?'':'s'}`:'✓ No anti-cheat violations so far');
  o.push(td.cold[1]?`${td.cold[0]<td.cold[1]?'🚨':'✓'} Cold chain: ${td.cold[0]}/${td.cold[1]} not spoiled`:'• No cold-chain cargo in this task');
  o.push('','<strong>Behaviour this turn:</strong>');
  const sym={REROUTE:'🚚',MAKE_BID:'💰',ACCEPT_BID:'✅',PROPOSE_COALITION:'🤝',JOIN_COALITION:'👥',DEPLOY_COLD_STORAGE:'❄️',WAIT:'⏳'};
  activeAgents().forEach(a=>{ const x=td.agentActions[a.id]; o.push(`  ${sym[x.action]||'•'} ${esc(a.label)}: ${esc(x.action)}`); });
  if(t){ const d=td.otif-TURNS[t-1].otif; o.push('',`OTIF: ${d>0?'↑ +':d<0?'↓ ':'→ '}${d.toFixed(0)}% this turn (now ${td.otif}%)`); }
  $('over-body').innerHTML=o.join('\n');

  const m=[];
  activeAgents().forEach(a=>{
    m.push(`<strong>${esc(a.label)}</strong>`);
    const mem=td.memory[a.id]||[];
    mem.length?mem.forEach(e=>m.push('  • '+esc(e))):m.push('  (empty)');
    m.push('');
  });
  $('mem-body').innerHTML=m.join('\n');
}

/* ────────── Real-world signals ────────── */
async function loadSignals(){
  const body=$('signal-body');
  try{
    const r=await fetch('/live_data'); if(!r.ok)throw new Error();
    const d=await r.json(), mark={ok:'🟢',error:'🔴',no_key:'⚪'};
    body.innerHTML=['<strong>═══ REAL-WORLD SIGNALS ═══</strong>',`<span style="color:var(--muted)">fetched ${esc(d.timestamp)}</span>`,'',
      ...d.sources.map(s=>`${mark[s.state]||'•'} <strong>${esc(s.name)}</strong>\n   ${esc(s.detail)}`)].join('\n');
    document.querySelectorAll('.src-state').forEach(el=>{
      const s=d.sources.find(x=>x.name.startsWith(el.dataset.src)); if(!s)return;
      el.className='src-state '+s.state;
      el.textContent=s.state==='ok'?'● live':s.state==='error'?'● '+s.detail:'○ no key set';
      el.title=s.detail;
    });
  }catch(e){ body.textContent='No live data: the server could not be reached.'; }
}

/* ────────── Start-up ────────── */
async function connect(){
  const task=$('c-task');
  try{
    if(!location.protocol.startsWith('http'))throw new Error();
    const r=await fetch('/api/status'); if(!r.ok)throw new Error();
    const st=await r.json();
    MODE.server=true; MODE.model=st.llm.model;
    task.innerHTML=st.tasks.map(t=>`<option value="${esc(t.id)}">${esc(t.name)} (${esc(t.difficulty)})</option>`).join('')
      +`<option value="${SHOWCASE}">Scripted showcase (not a real run)</option>`;
    if(st.tasks.some(t=>t.id===DEFAULT_TASK))task.value=DEFAULT_TASK;
    const llm=$('c-policy').querySelector('[value=llm]');
    llm.disabled=!st.llm.configured;
    llm.textContent=st.llm.configured?`LLM · ${st.llm.model.split('/').pop()}`:'LLM (no API key set)';
    loadSignals();
  }catch(e){
    MODE.server=false;
    task.innerHTML=`<option value="${SHOWCASE}">Scripted showcase</option>`;
    $('signal-body').textContent='Start the server to see live signals.';
  }
  ['c-task','c-policy','c-seed','c-sea','c-live'].forEach(id=>$(id).addEventListener('change',loadScenario));
  loadScenario();
}
