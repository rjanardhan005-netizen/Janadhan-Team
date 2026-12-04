"use client";
import React,{useEffect,useState} from "react";
import {api,useGet,Notice,Empty,Exports,Row} from "./common";
import {label} from "./views";

const ENV_NUMERIC_FIELDS=[
 {key:"temperature_c",label:"Temperature (°C)",step:"any",min:-100,max:80,placeholder:"e.g. 24.5"},
 {key:"humidity_pct",label:"Humidity (%)",step:"any",min:0,max:100,placeholder:"e.g. 78"},
 {key:"rainfall_mm_24h",label:"24h Rainfall (mm)",step:"any",min:0,max:5000,placeholder:"e.g. 12.0"},
 {key:"soil_moisture_vwc_pct",label:"Soil moisture VWC (%)",step:"any",min:0,max:100,placeholder:"e.g. 34"},
 {key:"ph",label:"Soil pH",step:"any",min:0,max:14,placeholder:"e.g. 6.4"},
 {key:"n_mg_kg",label:"Nitrogen (mg/kg)",step:"any",min:0,placeholder:"e.g. 42"},
 {key:"p_mg_kg",label:"Phosphorus (mg/kg)",step:"any",min:0,placeholder:"e.g. 28"},
 {key:"k_mg_kg",label:"Potassium (mg/kg)",step:"any",min:0,placeholder:"e.g. 165"}
];

const SCENARIO_COLORS=["#31583d","#c1873c","#2e6f95","#8c4a6b","#6b705c"];

function renderMgmtItem(x:any,i:number){
 if(typeof x==="string")return <li key={i}>{x}</li>;
 if(x&&typeof x==="object"){
  return (
   <li key={x.id||i}>
    {x.url?<a href={x.url} target="_blank" rel="noreferrer"><strong>{x.title||x.topic||"Reference"} ↗</strong></a>:<strong>{x.title||x.topic||"Guidance"}</strong>}
    {x.body&&<span>: {x.body}</span>}
    {x.source&&<small> ({x.source})</small>}
   </li>
  );
 }
 return <li key={i}>{String(x)}</li>;
}

function DpsmChart({dpsm}:{dpsm:any}){
 const scenarios={...(dpsm?.scenarios||{})};
 if(Array.isArray(dpsm?.persistence_fallback?.expected_severity_fraction)&&!scenarios.persistence_fallback){
  scenarios.persistence_fallback=dpsm.persistence_fallback;
 }
 const entries=Object.entries(scenarios).filter(([,s]:any)=>Array.isArray(s?.expected_severity_fraction)&&s.expected_severity_fraction.length>0);
 if(!entries.length)return <Empty s="No DPSM trajectory data available."/>;

 const primary=(scenarios.no_intervention||entries[0][1]) as any;
 const bands=primary?.uncertainty_bands;
 const steps:number[]=primary?.time_steps||primary.expected_severity_fraction.map((_:any,i:number)=>i);
 const n=Math.max(steps.length-1,1);

 let lo=0,hi=1;
 const allVals=entries.flatMap(([,s]:any)=>s.expected_severity_fraction as number[]);
 if(bands?.upper_95)allVals.push(...bands.upper_95);
 if(bands?.lower_95)allVals.push(...bands.lower_95);
 if(allVals.length){
  lo=Math.max(0,Math.min(0,...allVals));
  hi=Math.min(1,Math.max(0.25,...allVals));
  if(hi<=lo)hi=lo+0.25;
 }
 const xOf=(i:number)=>12+(576*i)/n;
 const yOf=(v:number)=>150-(130*(v-lo))/(hi-lo);

 let bandPoints="";
 if(Array.isArray(bands?.lower_95)&&Array.isArray(bands?.upper_95)&&bands.lower_95.length===steps.length){
  const upper=bands.upper_95.map((v:number,i:number)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`);
  const lower=bands.lower_95.map((v:number,i:number)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).reverse();
  bandPoints=[...upper,...lower].join(" ");
 }

 return (
  <figure>
   <svg viewBox="0 0 600 170" role="img" aria-label="DPSM disease severity scenario comparison chart with 95% uncertainty band">
    <path d="M12 150H588 M12 85H588 M12 20H588" stroke="currentColor" opacity=".16"/>
    {bandPoints&&<polygon points={bandPoints} fill="#31583d" opacity=".14"/>}
    {entries.map(([name,s]:any,idx:number)=>(
     <polyline
      key={name}
      fill="none"
      stroke={SCENARIO_COLORS[idx%SCENARIO_COLORS.length]}
      strokeWidth={idx===0?"3":"2.2"}
      strokeDasharray={idx>0?"6 3":undefined}
      points={(s.expected_severity_fraction as number[]).map((v:number,i:number)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ")}
     />
    ))}
   </svg>
   <figcaption>
    <div className="legendRow">
     {entries.map(([name,s]:any,idx:number)=>{
      const arr=s.expected_severity_fraction as number[];
      const endVal=arr[arr.length-1]??0;
      return (
       <span key={name} className="legendItem">
        <span className="swatch" style={{background:SCENARIO_COLORS[idx%SCENARIO_COLORS.length]}}/>
        <strong>{label(name)}</strong>: {(endVal*100).toFixed(1)}% at day {steps[steps.length-1]}
       </span>
      );
     })}
     {bandPoints&&<span className="legendItem"><span className="swatch band"/>95% uncertainty band (primary)</span>}
    </div>
    <div>Scale: {(lo*100).toFixed(0)}%–{(hi*100).toFixed(0)}% expected severity fraction over {dpsm.days} days</div>
   </figcaption>
  </figure>
 );
}

export function DiagnosisPipeline(){
 const health=useGet("health");
 const fields=useGet("records/fields");
 const scans=useGet("records/scans?limit=50");
 const history=useGet("records/risk_assessments?limit=25");

 const [mode,setMode]=useState<"upload"|"scan">("upload");
 const [file,setFile]=useState<File|null>(null);
 const [previewUrl,setPreviewUrl]=useState<string>("");
 const [scanId,setScanId]=useState<string>("");
 const [fieldId,setFieldId]=useState<string>("");
 const [cropBox,setCropBox]=useState<string>("");
 const [days,setDays]=useState<string>("14");
 const [fetchWeather,setFetchWeather]=useState<boolean>(false);
 const [envValues,setEnvValues]=useState<Record<string,string>>({
  temperature_c:"",humidity_pct:"",rainfall_mm_24h:"",soil_moisture_vwc_pct:"",
  ph:"",n_mg_kg:"",p_mg_kg:"",k_mg_kg:"",region:"",season:""
 });

 const [busy,setBusy]=useState<boolean>(false);
 const [err,setErr]=useState<string>("");
 const [result,setResult]=useState<any>(null);
 const [selectedHistory,setSelectedHistory]=useState<Row|null>(null);

 useEffect(()=>{
  if(typeof window==="undefined")return;
  const sp=new URLSearchParams(window.location.search);
  const qScan=sp.get("scan");
  if(qScan){setMode("scan");setScanId(qScan);}
 },[]);

 useEffect(()=>{
  if(!file){setPreviewUrl("");return;}
  const url=URL.createObjectURL(file);
  setPreviewUrl(url);
  return ()=>URL.revokeObjectURL(url);
 },[file]);

 const moduleStatuses=health.data?.modules||health.data?.engines||null;
 const cvddmReady=moduleStatuses?.cvddm?Boolean(moduleStatuses.cvddm.available):(health.data?.inference==="enabled");
 const inferenceEnabled=health.data?.inference==="enabled"&&cvddmReady;
 const llmDisabled=health.data?health.data.llm==="disabled"&&health.data.akm_available===false:true;

 async function runDiagnosis(e:React.FormEvent){
  e.preventDefault();
  setErr("");
  if(mode==="upload"&&!file){setErr("Select or drop a leaf image (PNG, JPEG, or WEBP) first.");return;}
  if(mode==="scan"&&!scanId){setErr("Select an existing field scan first.");return;}

  setBusy(true);
  try{
   const fd=new FormData();
   if(mode==="upload"&&file)fd.append("file",file);
   if(mode==="scan"&&scanId)fd.append("scan_id",scanId);
   if(fieldId)fd.append("field_id",fieldId);
   if(cropBox.trim())fd.append("crop_box",cropBox.trim());
   fd.append("days",days||"14");
   fd.append("fetch_weather",fetchWeather?"true":"false");

   const envPayload:Record<string,any>={};
   for(const f of ENV_NUMERIC_FIELDS){
    const raw=envValues[f.key]?.trim();
    if(raw!==""&&raw!==undefined)envPayload[f.key]=Number(raw);
   }
   if(envValues.region.trim())envPayload.region=envValues.region.trim();
   if(envValues.season.trim())envPayload.season=envValues.season.trim();
   if(Object.keys(envPayload).length>0)fd.append("env",JSON.stringify(envPayload));

   const out=await api("pipeline/diagnose","POST",fd);
   setResult(out);
   setSelectedHistory(null);
   scans.refresh();
   history.refresh();
  }catch(ex:any){
   setErr(ex.message||"Diagnosis failed.");
  }finally{
   setBusy(false);
  }
 }

 const mcceEntries=Object.entries(result?.mcce?.causal_posteriors||{}).sort((a:any,b:any)=>Number(b[1])-Number(a[1]));

 return (
  <div className="pipelineStack">
   <section className="panel" aria-label="Pipeline engine status">
    <div className="bar">
     <div>
      <p className="eyebrow">NON-LLM DETERMINISTIC + VISION PIPELINE</p>
      <h2>End-to-end plant health diagnosis</h2>
     </div>
     <div className="tools">
      <span className="badge" data-testid="pipeline-mode-badge">
       {health.data?(inferenceEnabled?"Vision + MCCE + DPSM ready":"CPU-only mode (PyTorch unavailable)"):"Checking engine…"}
      </span>
      <span className="badge badgeMuted" data-testid="llm-disabled-badge">
       {llmDisabled?"LLM / AKM: Disabled (unavailable)":"LLM status unknown"}
      </span>
     </div>
    </div>
    <p>Upload a leaf specimen or select a saved scan, optionally add soil/weather measurements (missing fields are never fabricated), and run CVDDM classification, severity grading, MCCE probable-cause analysis, verified management citations, and DPSM progression projection.</p>
    {moduleStatuses&&(
     <div className="tools" aria-label="Per-module health status">
      {Object.entries(moduleStatuses).map(([mod,info]:any)=>{
       const ok=typeof info==="object"?Boolean(info?.available):info==="enabled"||info==="ready";
       const st=typeof info==="object"?(info?.status||(ok?"ready":"unavailable")):String(info);
       return <span className={"badge"+(ok?"":" badgeMuted")} key={mod}>{mod.toUpperCase()}: {st}</span>;
      })}
     </div>
    )}
    <p><small>Coverage note: CVDDM vision supports 108 trained disease classes across 13 crops; the reference catalog indexes 114 crop-disease pairs. Unmatched pairs are explicitly flagged as unavailable or partial.</small></p>
   </section>

   <section className="panel">
    <h2>1. Image &amp; optional environmental context</h2>
    <form onSubmit={runDiagnosis}>
     <div className="tools" role="group" aria-label="Image source mode">
      <button type="button" className={mode==="upload"?"":"secondary"} onClick={()=>setMode("upload")}>Upload image</button>
      <button type="button" className={mode==="scan"?"":"secondary"} onClick={()=>setMode("scan")}>Use existing scan</button>
     </div>

     <div className="formgrid">
      {mode==="upload"?(
       <label>
        Leaf specimen image (PNG, JPEG, WEBP)
        <input
         type="file"
         accept="image/png,image/jpeg,image/webp"
         onChange={e=>setFile(e.target.files?.[0]||null)}
        />
       </label>
      ):(
       <label>
        Saved scan
        <select value={scanId} onChange={e=>setScanId(e.target.value)}>
         <option value="">Select a saved scan</option>
         {scans.data?.map((s:Row)=><option key={s.id} value={s.id}>{s.title} ({s.created?.slice(0,10)})</option>)}
        </select>
       </label>
      )}
      <label>
       Field (optional — auto-assigned if omitted)
       <select value={fieldId} onChange={e=>setFieldId(e.target.value)}>
        <option value="">Auto-assign default field</option>
        {fields.data?.map((f:Row)=><option key={f.id} value={f.id}>{f.title}</option>)}
       </select>
      </label>
      <label>
       DPSM projection horizon (days, 1–365)
       <input type="number" min={1} max={365} value={days} onChange={e=>setDays(e.target.value)}/>
      </label>
      <label>
       Optional crop box (x,y,width,height)
       <input type="text" placeholder="e.g. 0,0,224,224" value={cropBox} onChange={e=>setCropBox(e.target.value)}/>
      </label>
     </div>

     {(previewUrl||(mode==="scan"&&scanId))&&(
      <div className="previewBox">
       <img
        className="thumb"
        alt={mode==="upload"?(file?.name||"Selected leaf specimen"):"Selected scan specimen"}
        src={mode==="upload"?previewUrl:("/api/image/"+scanId)}
       />
      </div>
     )}

     <details open>
      <summary><strong>2. Optional environmental &amp; soil measurements (leave blank if unobserved)</strong></summary>
      <div className="formgrid" style={{marginTop:"10px"}}>
       {ENV_NUMERIC_FIELDS.map(f=>(
        <label key={f.key}>
         {f.label}
         <input
          type="number"
          step={f.step}
          min={f.min}
          max={f.max}
          placeholder={f.placeholder}
          value={envValues[f.key]}
          onChange={e=>setEnvValues(v=>({...v,[f.key]:e.target.value}))}
         />
        </label>
       ))}
       <label>
        Region (optional)
        <input type="text" placeholder="e.g. temperate" value={envValues.region} onChange={e=>setEnvValues(v=>({...v,region:e.target.value}))}/>
       </label>
       <label>
        Season (optional)
        <input type="text" placeholder="e.g. summer" value={envValues.season} onChange={e=>setEnvValues(v=>({...v,season:e.target.value}))}/>
       </label>
      </div>
      <label style={{flexDirection:"row",alignItems:"center",marginTop:"10px"}}>
       <input type="checkbox" checked={fetchWeather} onChange={e=>setFetchWeather(e.target.checked)}/>
       Attempt live weather lookup when coordinates/environment are missing
      </label>
     </details>

     <div className="tools">
      <button type="submit" disabled={busy}>
       {busy?"Running non-LLM pipeline…":"Run non-LLM diagnosis"}
      </button>
      {busy&&<span aria-busy="true">Running CVDDM, MCCE, treatment retrieval, and DPSM…</span>}
     </div>
    </form>
    <Notice s={err}/>
   </section>

   {result&&(
    <>
     <section className="panel" aria-label="Vision classification and severity">
      <div className="bar">
       <div>
        <p className="eyebrow">CVDDM VISION &amp; SEVERITY</p>
        <h2>{label(result.vision.crop)} — {label(result.vision.disease)}</h2>
       </div>
       <div className="tools">
        <span className="badge">LLM used: {String(result.llm_used)}</span>
        <span className="badge">AKM: {result.akm?.status||"unavailable"}</span>
       </div>
      </div>

      {result.vision.abstained&&(
       <div className="notice" role="alert">
        <strong>Low-confidence abstention:</strong> {result.vision.uncertainty_reason||"Prediction confidence or margin fell below threshold."}
       </div>
      )}

      {result.vision.severity_note&&(
       <div className="notice" role="status">
        <strong>Severity note{result.vision.severity_reliable===false?" (low reliability)":""}:</strong> {result.vision.severity_note}
       </div>
      )}

      <div className="stats">
       <div>
        <small>Predicted crop</small>
        <strong style={{fontSize:"22px"}}>{label(result.vision.crop)}</strong>
       </div>
       <div>
        <small>Predicted disease</small>
        <strong style={{fontSize:"22px"}}>{label(result.vision.disease)}</strong>
       </div>
       <div>
        <small>Confidence (margin {(result.vision.top2_margin*100).toFixed(1)}%)</small>
        <strong>{(result.vision.confidence*100).toFixed(1)}%</strong>
       </div>
       <div>
        <small>{result.vision.severity_reliable ? "Severity" : "Unverified raw grade"}</small>
        <strong style={{fontSize:"22px"}}>{result.vision.severity_stage}</strong>
       </div>
      </div>

      <div className="cards">
       <article className="reference">
        <h3>Top-3 class candidates</h3>
        {(result.vision.top3||[]).map((t:any,i:number)=>(
         <div className="metric" key={i}>
          <span>{label(t.crop||"")} · {label(t.disease||t.label||"")}</span>
          <meter value={Number(t.confidence||t.prob||0)} min={0} max={1}/>
          <strong>{((Number(t.confidence||t.prob||0))*100).toFixed(1)}%</strong>
         </div>
        ))}
       </article>
       <article className="reference">
        <h3>Raw severity probabilities (0–4)</h3>
        <small>Head: {label(result.vision.severity_source || "unknown")}</small>
        {(result.vision.severity_stage_probs||[]).map((p:number,idx:number)=>(
         <div className="metric" key={idx}>
          <span>Stage {idx}</span>
          <meter value={p} min={0} max={1}/>
          <strong>{(p*100).toFixed(1)}%</strong>
         </div>
        ))}
       </article>
       <article className="reference">
        <h3>Pipeline provenance &amp; timings</h3>
        <p>Total: {result.timings_ms?.total} ms (CVDDM {result.timings_ms?.cvddm} ms · MCCE {result.timings_ms?.mcce} ms · Treatment {result.timings_ms?.treatment} ms · DPSM {result.timings_ms?.dpsm} ms)</p>
        <p>Vision used environment: {result.vision.used_environment?"Yes":"No (image-only)"}</p>
        <p>Missing env fields: {result.environment?.missing_fields?.length?result.environment.missing_fields.join(", "):"None (all provided)"} · Fabricated: {String(result.environment?.provenance?.fabricated??false)}</p>
       </article>
      </div>
     </section>

     <section className="panel" aria-label="MCCE probable causes">
      <div className="bar">
       <div>
        <p className="eyebrow">BAYESIAN MCCE CAUSE ANALYSIS</p>
        <h2>Probable contributing factors</h2>
       </div>
       <div className="tools">
        <span className="badge">Env risk: {(Number(result.mcce.environmental_risk||0)*100).toFixed(1)}%</span>
        <span className="badge">Entropy: {Number(result.mcce.uncertainty_entropy||0).toFixed(3)}</span>
       </div>
      </div>
      <p>{result.mcce.explanation}</p>
      <div className="cards">
       <article className="reference">
        <h3>Causal posteriors</h3>
        {mcceEntries.map(([k,v]:any)=>(
         <div className="metric" key={k}>
          <span>{label(k)}</span>
          <meter value={Number(v)} min={0} max={1}/>
          <strong>{(Number(v)*100).toFixed(1)}%</strong>
         </div>
        ))}
       </article>
       <article className="reference">
        <h3>Top &amp; contributing factors</h3>
        {result.mcce.top_factors?.length?(
         <ul>
          {result.mcce.top_factors.map((f:any,i:number)=><li key={i}>{typeof f==="string"?f:`${label(f.factor||f.name||"factor")}: ${f.score??f.probability??JSON.stringify(f)}`}</li>)}
         </ul>
        ):<p>No dominant environmental factor identified.</p>}
        {result.mcce.missing_features?.length>0&&(
         <p><small>Unobserved features (masked, not fabricated): {result.mcce.missing_features.join(", ")}</small></p>
        )}
       </article>
      </div>
      <div className="notice">{result.mcce.disclaimer}</div>
     </section>

     <section className="panel" aria-label="Treatment, prevention and citations">
      <div className="bar">
       <div>
        <p className="eyebrow">VERIFIED MANAGEMENT &amp; CITATIONS</p>
        <h2>Treatment &amp; prevention guidance</h2>
       </div>
       <span className="badge">Status: {label(result.treatment.status)} · {result.treatment.citations?.length||0} citations</span>
      </div>

      <div className="notice">
       <strong>Zero-dosage-fabrication policy:</strong> {result.treatment.dosage_policy?.note}
      </div>

      <p><strong>Summary:</strong> {result.treatment.management?.summary}</p>
      {result.treatment.management?.severity_guidance&&(
       <p><strong>Severity guidance:</strong> {result.treatment.management.severity_guidance}</p>
      )}

      <div className="cards">
       <article className="reference">
        <h3>Treatment options</h3>
        {result.treatment.management?.treatment_options?.length?(
         <ul>{result.treatment.management.treatment_options.map((x:any,i:number)=>renderMgmtItem(x,i))}</ul>
        ):<p>No specific treatment options required or available.</p>}
       </article>
       <article className="reference">
        <h3>Prevention &amp; cultural practices</h3>
        {result.treatment.management?.prevention_and_cultural?.length?(
         <ul>{result.treatment.management.prevention_and_cultural.map((x:any,i:number)=>renderMgmtItem(x,i))}</ul>
        ):<p>No prevention records matched.</p>}
       </article>
       <article className="reference">
        <h3>Monitoring &amp; environmental notes</h3>
        {[...(result.treatment.management?.diagnosis_and_monitoring||[]),...(result.treatment.management?.cultural_and_environmental_notes||[])].length?(
         <ul>{[...(result.treatment.management?.diagnosis_and_monitoring||[]),...(result.treatment.management?.cultural_and_environmental_notes||[])].map((x:any,i:number)=>renderMgmtItem(x,i))}</ul>
        ):<p>No additional monitoring notes.</p>}
       </article>
      </div>

      <h3>Source citations</h3>
      {result.treatment.citations?.length?(
       result.treatment.citations.map((c:any,i:number)=>(
        <article className="reference" key={c.id||i}>
         <div className="eyebrow">{c.crop} / {label(c.topic||"Reference")}</div>
         <h4><a href={c.url} target="_blank" rel="noreferrer">{c.title} ↗</a></h4>
         <p>{c.body}</p>
         <small>{c.source} · {c.publication} · {c.license}</small>
        </article>
       ))
      ):<Empty s="No exact verified citations matched for this crop/disease pair."/>}
     </section>

     <section className="panel" aria-label="DPSM scenario comparison">
      {result.dpsm.status==="withheld" ? <h2>Forecast withheld</h2> : <>
      <div className="bar">
       <div>
        <p className="eyebrow">CONTEXT MARKOV DPSM PROJECTION</p>
        <h2>Scenario comparison &amp; uncertainty ({result.dpsm.days} days)</h2>
       </div>
       <div className="tools">
        <span className="badge">Initial expected severity: {(Number(result.dpsm.initial_expected_severity||0)*100).toFixed(1)}%</span>
        {result.dpsm.recommended_mode&&(
         <span className="badge badgeMuted">Mode: {label(result.dpsm.recommended_mode)}{result.dpsm.fallback_used?" (fallback active)":""}</span>
        )}
       </div>
      </div>
      <DpsmChart dpsm={result.dpsm}/>
      {result.dpsm.persistence_fallback&&(
       <p><small><strong>Persistence fallback:</strong> {Array.isArray(result.dpsm.persistence_fallback?.expected_severity_fraction)?`Constant ${(Number(result.dpsm.persistence_fallback.expected_severity_fraction[0]||0)*100).toFixed(1)}% expected severity over ${result.dpsm.days} days`:typeof result.dpsm.persistence_fallback==="string"?result.dpsm.persistence_fallback:JSON.stringify(result.dpsm.persistence_fallback)}</small></p>
      )}
      {result.dpsm.persistence_baseline&&(
       <p><small><strong>Persistence baseline reference:</strong> {typeof result.dpsm.persistence_baseline==="string"?result.dpsm.persistence_baseline:JSON.stringify(result.dpsm.persistence_baseline)}</small></p>
      )}
      </>}
      <div className="notice">{result.dpsm.limitations_disclaimer}</div>
     </section>
    </>
   )}

   <section className="panel" aria-label="Diagnosis history">
    <div className="bar">
     <div>
      <p className="eyebrow">SAVED ASSESSMENTS</p>
      <h2>Diagnosis history</h2>
     </div>
     <div className="tools">
      <Exports kind="risk_assessments"/>
      <button type="button" className="chip" onClick={()=>history.refresh()}>Refresh history</button>
     </div>
    </div>
    {history.data?.length?(
     <div className="scroll">
      <table>
       <thead>
        <tr>
         <th>Diagnosis</th>
         <th>Confidence</th>
         <th>Env risk</th>
         <th>Treatment</th>
         <th>Recorded (UTC)</th>
         <th>Actions</th>
        </tr>
       </thead>
       <tbody>
        {history.data.map((r:Row)=>{
         const v=r.payload?.vision;
         const m=r.payload?.mcce;
         const t=r.payload?.treatment;
         return (
          <tr key={r.id}>
           <td>{r.title}</td>
           <td>{v?.confidence!=null?`${(Number(v.confidence)*100).toFixed(1)}%`:"—"}</td>
           <td>{m?.environmental_risk!=null?`${(Number(m.environmental_risk)*100).toFixed(1)}%`:"—"}</td>
           <td>{t?.status?`${t.status} (${t.citation_count??0} refs)`:"—"}</td>
           <td>{r.created?.slice(0,16).replace("T"," ")}</td>
           <td>
            <div className="tools">
             <button type="button" className="link" onClick={()=>setSelectedHistory(selectedHistory?.id===r.id?null:r)}>
              {selectedHistory?.id===r.id?"Hide":"Inspect"}
             </button>
             {r.payload?.scan_id&&(
              <button type="button" className="link" onClick={()=>{setMode("scan");setScanId(r.payload.scan_id);window.scrollTo({top:0,behavior:"smooth"});}}>
               Load scan
              </button>
             )}
            </div>
           </td>
          </tr>
         );
        })}
       </tbody>
      </table>
     </div>
    ):<Empty s="No diagnosis records saved yet. Run a diagnosis above to record the first assessment."/>}
    {selectedHistory&&(
     <article className="reference" style={{marginTop:"12px"}}>
      <h3>Saved record: {selectedHistory.title}</h3>
      <pre>{JSON.stringify(selectedHistory.payload,null,2)}</pre>
     </article>
    )}
   </section>
  </div>
 );
}
