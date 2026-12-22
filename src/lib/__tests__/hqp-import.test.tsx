// @vitest-environment jsdom
import {expect,it,vi} from "vitest";
import {render} from "solid-js/web";
import {newBands,newRouting} from "../hqp";
import {readRoutingXml,suggestGroups,fillRoutes,assignRoute,outputPlan} from "../hqp-import";
import HqpImport from "../../components/HqpImport";
const draft=()=>({...newRouting([{id:"a",name:"Bass"},{id:"b",name:"Mid"},{id:"c",name:"Top"}]),outputs:12});
const pipeline=(ch:number,src:number,name="",gain=0)=>`<pipeline channel="${ch}" source="${src}" mixdown="${ch}" gain="${gain}" process="${name?'delay:t=0.001,&quot;/set/export/'+name+'_96000_8192_Blackman.wav&quot;':''}"/>`;
const matrix=pipeline(0,1,'Mid')+pipeline(1,0,'Mid')+pipeline(2,0)+pipeline(3,1,'Old',-200)+pipeline(4,0,'Bass')+pipeline(5,1,'Bass')+pipeline(6,0,'Top')+pipeline(7,1,'Top');
const xml=`<hqplayer><engine channels="8"><matrix name="Room" enabled="1">${matrix}</matrix><matrix_profile name="Room">${matrix.replaceAll('set/export/Top','earlier/export/Top')}</matrix_profile></engine></hqplayer>`;
it("uses explicit L/R sources, keeps equal names distinct and never imports DSP or reference",()=>{
  const plan=readRoutingXml(xml),d=draft(),p=plan.profiles[0];
  expect(p.different).toEqual([7,8]);
  expect(plan.profiles[1].groups.at(-1)?.lines[0].folder).toBe("earlier");
  expect(p.skipped).toEqual([4]);
  expect(p.groups[0].lines[0].delayMs).toBe(1);
  const picks=suggestGroups(p,d);
  expect(picks).toEqual([1,-1,0,2]);
  const out=fillRoutes(d,p);
  expect(out.outputs).toBe(12);
  for(const outputs of [0,6,8.1,129])expect(()=>outputPlan({...out,outputs})).toThrow();
  expect(fillRoutes({...d,outputs:0},p).rows).toEqual(out.rows);
  expect(out.rows.map(r=>[r.left,r.right])).toEqual([["5","6"],["2","1"],["7","8"]]);
  expect(out.reference).toBe(0);expect(out.rows[0].hp).toBe(0);expect(out.gain).toBe(-20);
  expect(JSON.stringify(out)).not.toContain(".wav");
  expect(d).toEqual(draft());
  expect(suggestGroups(p,newRouting(newBands(3)))).toEqual([1,-1,0,-1]);
});
it("refuses ambiguous or invalid sources and does not treat channel number as a band",()=>{
  for(const bad of ["<notxml", "<other/>",xml.replace('channels="8"','channels="0"'),'<!DOCTYPE hqplayer>'+xml])expect(()=>readRoutingXml(bad)).toThrow();
  for(const bad of [xml.replace('mixdown="0"','mixdown="1"'),xml.replace('channel="1"','channel="0"')]){
    const p=readRoutingXml(bad).profiles[0],d=draft();
    expect(p.reason).toBeTruthy();expect(fillRoutes(d,p)).toBe(d);
  }
});
it("round trips only a passive map with stable ids and refuses duplicate outputs",async()=>{
  const {outputPlan,recallPlan}=await import("../hqp-import");
  const d=draft();
  d.outputs=8;d.rows[0].left="1 3";d.rows[1].right="2";
  const plan=outputPlan(d);
  expect(Object.keys(plan)).toEqual(["outputs","rows"]);
  expect(plan.rows[0]).toEqual({id:"a",label:"Bass",left:[1,3],right:[]});
  const reordered=draft();reordered.rows.reverse();
  const restored=recallPlan(reordered,plan);
  expect(restored.rows[2].left).toBe("1 3");
  expect(restored.reference).toBe(0);
  expect(restored.rows[2].hp).toBe(0);
  d.rows[2].left="3";expect(()=>outputPlan(d)).toThrow();
  reordered.rows.pop();expect(()=>recallPlan(reordered,plan)).toThrow();
});
it("matches the complete three-driver set, not arbitrary sizes, channel positions or empty pipelines",()=>{
  const d=newRouting(newBands(3));
  const named=xml.replaceAll('Bass_', '10x4_').replaceAll('Mid_', '6.5mWALL-2_').replaceAll('Top_', '1.3_');
  const profile=readRoutingXml(named).profiles[0];
  expect(suggestGroups(profile,d)).toEqual([1,-1,0,2]);
  expect(suggestGroups(readRoutingXml(named.replaceAll("1.3_", "1.4_")).profiles[0],d)).toEqual([-1,-1,-1,-1]);
  const out=fillRoutes(d,profile);
  expect(out.rows.map(r=>[r.left,r.right])).toEqual([["5","6"],["2","1"],["7","8"]]);
  const update=assignRoute(out,profile.groups[0],2);
  expect(update.rows.map(r=>[r.left,r.right])).toEqual([["5","6"],["",""],["7 2","8 1"]]);
});
it("fills the form on file selection, preserves corrections and lets the user undo just the assignments",async()=>{
  const {createSignal}=await import("solid-js");
  const [d,change]=createSignal({...draft(),outputs:0});
  const host=document.createElement("div"),review=vi.fn();
  const dispose=render(()=><HqpImport draft={d()} apply={change} review={review}/>,host);
  document.body.append(host);
  try{
    const input=host.querySelector<HTMLInputElement>('input[type="file"]')!;
    Object.defineProperty(input,"files",{value:[{name:"offline.xml",size:xml.length,text:async()=>xml}]});
    input.dispatchEvent(new Event("change",{bubbles:true}));
    await vi.waitFor(()=>expect(d().rows[0].left).toBe("5"));
    expect(review).toHaveBeenLastCalledWith(false);
    expect(host.querySelector("details")!.open).toBe(false);
    expect(host.querySelectorAll(".route-grid select")).toHaveLength(0);
    const table=host.querySelector<HTMLTableElement>("table.route-grid")!;
    expect(table.tHead!.rows[0].cells.length).toBe(4);
    expect(Array.from(table.tBodies[0].rows).map(row=>row.cells[3].textContent)).toEqual(["1","—","1","1"]);
    const original=d().rows;
    for(const outputs of [1,16,6,0,8]){
      change({...d(),outputs});
      expect(d().rows).toBe(original);
      expect(host.querySelector("table")).toBe(table);
    }
    const profile=host.querySelector<HTMLSelectElement>(".route-review select")!;
    profile.value="1";profile.dispatchEvent(new Event("change",{bubbles:true}));
    expect(host.textContent).toContain("earlier");
    change({...d(),outputs:10,gain:-25});
    host.querySelector<HTMLButtonElement>(".route-review .tb-btn")!.click();
    expect(d().rows).toEqual(draft().rows);
    expect(d().outputs).toBe(10);expect(d().gain).toBe(-25);
  }finally{dispose();host.remove()}
});

it("reads the PCM default and checks only the selected matrix's active WAVs",()=>{
  const settings='<defaults samplerate="176400" bitrate="11289600"/>';
  const withRate=xml.replace('<matrix ',settings+'<matrix ').replaceAll("_96000_","_176400_");
  const differentPreset=withRate.replace('earlier/export/Top_176400_', 'earlier/export/Top_352800_');
  const [main,other]=readRoutingXml(differentPreset).profiles;
  expect(main.rate).toBe(176400);
  expect(other.rate).toBeUndefined();expect(other.rateIssue).toBeTruthy();
  for(const s of ["",settings+settings,'<defaults bitrate="176400"/>','<defaults samplerate="123"/>',
    '<defaults samplerate="176400.1"/>','<defaults samplerate="96000"/>','<nested>'+settings+'</nested>']){
    const profile=readRoutingXml(withRate.replace(settings,s)).profiles[0];
    expect(profile.rate).toBeUndefined();expect(profile.rateIssue).toBeTruthy();
  }
  expect(readRoutingXml(withRate.replace('enabled="1"','enabled="0"')).profiles[0].rate).toBeUndefined();
});

it("restores the previous WAV rate on undo and preserves explicit choices across profile changes",async()=>{
  const {createSignal}=await import("solid-js");
  const [d,change]=createSignal(draft());
  const [wave,setWave]=createSignal<import("../setup-draft").WaveRate>({rate:48000});
  const source={name:"test.xml",xml:xml.replace('<matrix ','<defaults samplerate="96000"/><matrix ')};
  const host=document.createElement("div");document.body.append(host);
  const dispose=render(()=><HqpImport draft={d()} apply={change} wave={wave()} setWave={setWave} template={source}/>,host);
  const load=()=>host.querySelectorAll<HTMLButtonElement>(".studio-actions button")[1].click();
  const undo=()=>host.querySelector<HTMLButtonElement>(".route-review button")!.click();
  try{
    load();await vi.waitFor(()=>expect(wave()).toEqual({rate:96000,rateSource:"xml"}));
    undo();expect(wave()).toEqual({rate:48000});
    setWave({rate:192000,rateSource:"manual"});
    load();await vi.waitFor(()=>expect(host.querySelector(".route-review")).toBeTruthy());
    const profile=host.querySelector<HTMLSelectElement>(".route-review select")!;
    profile.value="1";profile.dispatchEvent(new Event("change",{bubbles:true}));
    expect(wave()).toEqual({rate:192000,rateSource:"manual"});
    expect(d().outputs).toBe(12);
    host.querySelectorAll<HTMLButtonElement>(".route-review button")[1].click();
    expect(wave().rate).toBe(96000);
    setWave({rate:88200,rateSource:"manual"});undo();
    expect(wave().rate).toBe(88200);
  }finally{dispose();host.remove()}
});
