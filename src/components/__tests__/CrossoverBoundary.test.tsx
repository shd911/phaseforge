import {it,expect,vi} from "vitest";
import {render} from "solid-js/web";
import {BandFilterBlock} from "../ControlPanel";
import * as B from "../../stores/bands";
import * as H from "../../stores/history";
import {toasts} from "../../lib/toast";

vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn(async()=>null)}));

it("warns before linking or crossing a neighbour in either real editor and restores the displayed value",()=>{
  const [a,b]=[B.createBand(1),B.createBand(2)];
  const f=(freq_hz:number)=>({filter_type:"Custom" as const,order:4,q:.707,shape:null,linear_phase:true,freq_hz});
  a.target.high_pass=f(500);a.target.low_pass=f(3000);
  b.target.high_pass=f(1000);b.target.low_pass=f(2000);
  B.resetAppState({bands:[a,b],activeBandId:a.id,nextBandNum:3,showPhase:true,showMag:true,showTarget:true});
  const root=document.createElement("div");document.body.append(root);
  const dispose=render(()=><><BandFilterBlock bandId={a.id} side="lp"/><BandFilterBlock bandId={b.id} side="hp"/></>,root);
  try{
    const refused=(action:()=>void)=>{
      B.setIsDirty(false);H.clearHistory();
      const before=JSON.stringify(B.appState),n=toasts().length;
      action();
      expect(toasts()).toHaveLength(n+1);
      expect(toasts().at(-1)?.kind).toBe("warn");
      expect(JSON.stringify(B.appState)).toBe(before);
      expect(H.canUndo()).toBe(false);expect(B.isDirty()).toBe(false);
    };
    const toggle=()=>root.querySelector<HTMLButtonElement>(".fb-link-btn")!.click();
    refused(toggle);
    B.setBandLowPass(a.id,f(1000));toggle();
    expect(B.appState.bands[0].linkedToNext).toBe(true);
    for(const [i,v] of [[0,2000],[1,500]]){
      const input=root.querySelectorAll(".filter-block")[i].querySelector<HTMLInputElement>("input.num-field")!;
      refused(()=>{input.focus();input.value=String(v);input.blur()});
      expect(input.value).toBe("1000");
    }
  } finally {dispose();root.remove()}
});

it.each([0,1])("keeps a partial link editable and restores the current crossover from side %i",i=>{
  const [a,b]=[B.createBand(1),B.createBand(2)];
  const f=(freq_hz:number)=>({filter_type:"Custom" as const,order:4,q:.6,shape:null,linear_phase:true,freq_hz});
  a.target.high_pass=f(500);a.target.low_pass={...f(1000),complementary:i===1};
  b.target.high_pass={...f(1000),complementary:i===0};b.target.low_pass=f(2000);
  a.linkedToNext=true;
  B.resetAppState({bands:[a,b],activeBandId:a.id,nextBandNum:3,showPhase:true,showMag:true,showTarget:true});
  const root=document.createElement("div");document.body.append(root);
  const dispose=render(()=><><BandFilterBlock bandId={a.id} side="lp"/><BandFilterBlock bandId={b.id} side="hp"/></>,root);
  const pair=()=>[B.appState.bands[0].target.low_pass,B.appState.bands[1].target.high_pass];
  const block=(j:number)=>root.querySelectorAll(".filter-block")[j];
  const toggle=(j:number)=>block(j).querySelector<HTMLButtonElement>(".fb-toggle")!.click();
  const edit=(j:number,hz:number)=>{
    const field=block(j).querySelector<HTMLInputElement>("input.num-field")!;
    field.focus();field.value=String(hz);field.blur();return field.value;
  };
  try{
    toggle(1-i);H.clearHistory();B.setIsDirty(false);
    edit(i,1200);
    expect(pair()[i]?.freq_hz).toBe(1200);expect(pair()[1-i]).toBeNull();
    expect(H.canUndo()).toBe(true);expect(B.isDirty()).toBe(true);
    H.clearHistory();B.setIsDirty(false);
    const before=JSON.stringify(B.appState),n=toasts().length;
    expect(edit(i,i===0?2000:500)).toBe("1200");
    expect(toasts()).toHaveLength(n+1);expect(toasts().at(-1)?.kind).toBe("warn");
    expect(JSON.stringify(B.appState)).toBe(before);
    expect(H.canUndo()).toBe(false);expect(B.isDirty()).toBe(false);
    toggle(1-i);
    for(const s of pair())expect(s).toMatchObject({freq_hz:1200,q:.6,linear_phase:true,complementary:false});
    toggle(i);edit(1-i,1300);
    expect(pair()[i]).toBeNull();expect(pair()[1-i]?.freq_hz).toBe(1300);
    toggle(i);expect(pair()[i]?.freq_hz).toBe(1300);
    toggle(1-i);expect(pair()[1-i]).toBeNull();expect(B.appState.bands[0].linkedToNext).toBe(true);
  }finally{dispose();root.remove()}
});
