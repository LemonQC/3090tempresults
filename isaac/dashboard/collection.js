"use strict";
const node = id => document.getElementById(id);
const put = (id, value) => { node(id).textContent = value; };
const url = new URLSearchParams(location.search);
const labels = {1: "真实可抓", 0: "直接失败", "-1": "未知"};
const phaseNames = {random_direct: "随机初态", reverse: "逆向扰动", orientation_xy: "朝向与位置对照",
  wrist_positive_seed: "可抓姿态复验",
  physical_settle: "落稳", close: "闭合", lift: "抬升", hold: "保持"};
let state, selectedSlot, loaded, traces, inFlight = false;
let switchBatch = false;
let suggestedClip = "";

function selectOptions(id, list, previous) {
  const el = node(id);
  const choices = list.map(x => x.value).join("\n");
  if (choices !== [...el.options].map(x => x.value).join("\n")) {
    el.replaceChildren(...list.map(x => new Option(x.title, x.value)));
  }
  if (list.some(x => x.value === previous)) el.value = previous;
}

function actionsFor(row) {
  return row.trials.filter(t => t.has_trace);
}

function setClip(preferred) {
  const el = node("clips");
  if (preferred && [...el.options].some(o => o.value === preferred)) el.value = preferred;
  const video = node("video");
  const path = el.value;
  if (video.dataset.current === path) return;
  video.dataset.current = path;
  if (!path) {
    video.removeAttribute("src");
    video.load();
    return;
  }
  const format = video.canPlayType('video/mp4; codecs="avc1.64001e"') ? "video" : "webm";
  video.src = "/" + format + "/" + path.split("/").map(encodeURIComponent).join("/");
}

function render() {
  const data = state, batch = data.selected;
  selectOptions("run", data.runs.map(name => ({value:name,title:name})),data.run);
  selectOptions("batch",data.batches.map(b => ({value:b.id,title:b.id + (b.phase ? " · " + (phaseNames[b.phase] ?? b.phase) : "")})),batch?.id);
  put("live", {COMPLETE:"采集已保存", ERROR:"执行出错", RECORDING:"采集记录更新中",
    INVALID:"校验失败，保留诊断记录"}[data.status] ?? "等待采集");
  put("backend",data.physics === "cuda:0" ? "CUDA PhysX" : "CPU PhysX");
  const cameras=data.cameras ?? {};
  put("cameraSizes",[["腕部",cameras.wrist_resolution],["外部",cameras.external_resolution]]
    .filter(([,size])=>size?.length===2).map(([name,size])=>`${name} ${size.join("×")}`).join(" · "));
  const n = data.collected_counts;
  const count = [1,0,-1].reduce((s,k)=>s+(n[k] ?? 0),0);
  put("done", data.planned ? `${count} / ${data.planned}` : String(count));
  put("positive",String(n[1] ?? 0));
  put("negative",String(n[0] ?? 0));
  put("noCandidates",`其中 ${data.no_legal_candidate_count ?? 0} 个无合法候选`);
  put("unknown",String(n[-1] ?? 0));
  const decision = data.matched_orientation;
  node("orientationStatus").hidden = !decision?.decision;
  if (decision?.decision) {
    const result=decision.decision==="POSE_HARD_CONFIRMED" ? "符合朝向恢复训练筛选" : "朝向困难尚未复现";
    put("orientationStatus",`${decision.object_id} · ${decision.matched_failures} 组同位置实抓对照 · ${result}`);
  }
  const coverage=Object.entries(data.object_coverage ?? {}).map(([id,r])=>{
    const success=r.success ?? 0, failed=r.executed_failure ?? 0, missing=r.no_candidate ?? 0, unknown=r.indeterminate ?? 0;
    const tested=decision?.object_id===id ? decision.decision : undefined;
    const status=data.status==="INVALID" ? "证据无效" : tested==="POSE_HARD_CONFIRMED" ? "符合资格" :
      tested==="POSE_HARD_NOT_CONFIRMED" ? "已复验，本轮跳过" :
      success===0 ? "待实抓成功" : failed ? "待同位置复验" :
      missing || unknown ? "待补执行证据" : "实测姿态均可抓，跳过";
    const row=document.createElement("tr");
    row.append(...[id,success,failed,missing,unknown,status].map(value=>{
      const cell=document.createElement("td");
      cell.textContent=value;
      return cell;
    }));
    return row;
  });
  node("coverage").hidden=!coverage.length;
  node("coverageRows").replaceChildren(...coverage);
  put("batchCount",`${data.batches.filter(b=>b.done).length} 批已保存 · 每批 ${data.worlds} 场景`);
  if (!batch) return;
  put("batchState",batch.done ? "该批物理标签已保存" : `当前处理候选 rank ${batch.rank ?? "—"} / 10`);
  if (!batch.rows.some(r=>r.slot===selectedSlot)) {
    selectedSlot=(batch.rows.find(r=>r.label===1) ?? batch.rows.find(r=>r.trials.length) ?? batch.rows[0])?.slot;
  }
  const row=batch.rows.find(r=>r.slot===selectedSlot);
  const cells=batch.rows.map(r=>{
    const button=document.createElement("button");
    button.type="button";
    button.setAttribute("aria-pressed",String(r.slot===selectedSlot));
    const title=document.createElement("strong");
    title.textContent=r.object_id;
    const text=document.createElement("small");
    text.className={1:"positive",0:"negative","-1":"unknown"}[r.label] ?? "";
    const tentative=r.trials.some(t=>t.label===1);
    const label=r.verdict==="NO_LEGAL_CANDIDATE" ? "无合法候选" :
      r.verdict==="NOT_SCHEDULED" ? "未安排验证" : labels[r.label] ?? (tentative ? "抓取通过，待入库" : "验证中");
    text.textContent=`槽 ${r.slot} · ${label} · ${r.physical_attempts} 次`;
    button.append(title,text);
    button.addEventListener("click",()=>{
      selectedSlot=r.slot;
      const success=r.trials.find(t=>t.video && t.label===1) ?? r.trials.find(t=>t.video);
      suggestedClip=success?.video ?? "";
      render();
    });
    return button;
  });
  node("cells").replaceChildren(...cells);
  const attempts=row ? actionsFor(row) : [];
  put("sample",row ? `${row.object_id} · 槽 ${row.slot}` : "—");
  selectOptions("trial",attempts.map(t=>({value:String(t.rank),title:`Rank ${t.rank} · ${t.reason}`})),
    node("trial").dataset.slot===String(selectedSlot) ? node("trial").value : "");
  node("trial").dataset.slot=String(selectedSlot);
  node("loadTrace").disabled=!attempts.length;
  selectOptions("clips",batch.clips.map(v=>({value:v.path,title:`${v.object_id} · Rank ${v.rank} · ${v.label===1 ? "成功" : "失败"}`})),
    node("clips").value || batch.clips.find(v=>v.label===1)?.path);
  setClip(suggestedClip);
  suggestedClip="";
  const key=`${data.run}/${batch.id}/${selectedSlot}/${node("trial").value}`;
  if (loaded!==key) {
    node("motion").style.display="none";
    put("traceStatus",attempts.length ? "按需读取已保存的物理轨迹" : "该场景尚无可读取的候选轨迹");
  }
  put("updated",`最近刷新 ${new Date().toLocaleTimeString()}`);
}

function paint(samples) {
  const canvas=node("motion");
  canvas.style.display="block";
  const W=canvas.clientWidth,H=canvas.clientHeight,ratio=window.devicePixelRatio||1;
  canvas.width=W*ratio;
  canvas.height=H*ratio;
  const ctx=canvas.getContext("2d");
  ctx.scale(ratio,ratio);
  ctx.font="11px monospace";
  const left=46,right=W-13,split=Math.max(left+80,Math.floor(W*.54));
  const times=samples.map(s=>s.t);
  const xs=samples.map(s=>s.xyz[0]*100),ys=samples.map(s=>s.xyz[1]*100),zs=samples.map(s=>s.xyz[2]*100);
  const fit=(a,start,end)=>{
    let lo=Math.min(...a),hi=Math.max(...a);
    const slack=Math.max((hi-lo)*.08,.02);
    lo-=slack;hi+=slack;
    return value=>start+(value-lo)/(hi-lo)*(end-start);
  };
  const bounds=(title,x1,x2)=>{
    ctx.fillStyle="#a7b8c6";
    ctx.fillText(title,x1,19);
    ctx.strokeStyle="#43525e";
    ctx.strokeRect(x1,30,x2-x1,H-61);
  };
  const line=(x,y,a,b,color)=>{
    ctx.strokeStyle=color;
    ctx.lineWidth=2;
    ctx.beginPath();
    a.forEach((v,j)=>j===0?ctx.moveTo(x(v),y(b[j])):ctx.lineTo(x(v),y(b[j])));
    ctx.stroke();
    ctx.fillStyle=color;
    for (const j of [0,a.length-1]) {
      ctx.beginPath(); ctx.arc(x(a[j]),y(b[j]),j===0?3:5,0,2*Math.PI); ctx.fill();
    }
  };
  bounds("机器人基座 XY（cm）",left,split-14);
  bounds("高度（cm） / 旋转（°）",split+13,right);
  line(fit(xs,left,split-14),fit(ys,H-31,30),xs,ys,"#76dac2");
  line(fit(times,split+13,right),fit(zs,H-31,30),times,zs,"#86aaf6");
  const angles=samples.map(s=>s.rotation_deg);
  line(fit(times,split+13,right),fit(angles,H-31,30),times,angles,"#edc986");
  ctx.fillStyle="#a7b8c6";
  ctx.fillText(`${xs[0].toFixed(1)}, ${ys[0].toFixed(1)} → ${xs.at(-1).toFixed(1)}, ${ys.at(-1).toFixed(1)}`,left,H-12);
  ctx.fillText(`${times.at(-1).toFixed(1)} s`,split+13,H-12);
}

async function loadMotion() {
  const batch=state?.selected;
  if (!batch) return;
  const rank=node("trial").value;
  const key=`${state.run}/${batch.id}/${selectedSlot}/${rank}`;
  if (loaded===key && traces) return paint(traces.samples);
  const parameters=new URLSearchParams({run:state.run,batch:batch.id,slot:selectedSlot,rank});
  put("traceStatus","正在读取选中轨迹");
  try {
    const r=await fetch("/api/collection/trace?"+parameters.toString());
    if (!r.ok) throw new Error(`轨迹接口 ${r.status}`);
    const decoded=await r.json();
    if (key!==`${state.run}/${state.selected?.id}/${selectedSlot}/${node("trial").value}`) return;
    traces=decoded;
    loaded=key;
    paint(traces.samples);
    const s=traces.samples;
    const both=s.filter(x=>x.both).length;
    const track=state.selected.rows.find(r=>r.slot===selectedSlot)?.trials.find(t=>String(t.rank)===rank);
    put("traceStatus",`${traces.physical_ticks} 个物理采样 · 末态旋转 ${s.at(-1).rotation_deg.toFixed(1)}° · 双指接触片段 ${both}`+
      (track?.height_min_m!=null ? ` · 保持最低抬升 ${(track.height_min_m*100).toFixed(2)} cm` : ""));
    if (track?.video) setClip(track.video);
  } catch(error) {
    put("traceStatus",error.message);
  }
}

async function refresh() {
  if (inFlight) return;
  inFlight=true;
  try {
    const query=new URLSearchParams({run:node("run").value||url.get("run")||"",
      batch:switchBatch ? "" : node("batch").value||url.get("batch")||""});
    const answer=await fetch("/api/collection?"+query,{cache:"no-store"});
    if (!answer.ok) throw new Error(`采集接口 ${answer.status}`);
    const incoming=await answer.json();
    switchBatch=false;
    if (!incoming.run) return put("live","等待采集");
    if (state?.run!==incoming.run || state?.selected?.id!==incoming.selected?.id) {
      selectedSlot=undefined;
      loaded=undefined;
    }
    state=incoming;
    render();
  } catch(error) {
    put("live",error.message);
  } finally {inFlight=false;}
}

node("run").addEventListener("change",()=>{switchBatch=true;refresh();});
node("batch").addEventListener("change",refresh);
node("trial").addEventListener("change",()=>{
  node("motion").style.display="none";
  put("traceStatus","按需读取已保存的物理轨迹");
});
node("loadTrace").addEventListener("click",loadMotion);
node("clips").addEventListener("change",()=>setClip());
node("video").addEventListener("error",()=>{
  const player=node("video");
  if (player.currentSrc.startsWith(location.origin+"/video/"))
    player.src=player.currentSrc.replace(location.origin+"/video/",location.origin+"/webm/");
});
window.addEventListener("resize",()=>{if (traces && node("motion").style.display==="block") paint(traces.samples);});
refresh();
setInterval(refresh,4000);
