import {it,expect,vi} from "vitest";
import {render} from "solid-js/web";
import {ask} from "@tauri-apps/plugin-dialog";
import ComplementWarning from "../ComplementWarning";
import BandTabs from "../BandTabs";
import * as B from "../../stores/bands";
import * as H from "../../stores/history";
vi.mock("@tauri-apps/plugin-dialog",()=>({ask:vi.fn()}));
it("shows loaded issues without editing, allows decline, repair, undo, and confirms the upper HP before deletion",async()=>{
  const bands=[1,2,3].map(B.createBand);
  const f=(freq_hz:number)=>({freq_hz,filter_type:"LinkwitzRiley" as const,order:4,linear_phase:true,shape:null,q:null});
  bands[0].target.low_pass={...f(300),complementary:true};bands[1].target.high_pass=f(300);
  bands[1].target.low_pass=f(3000);bands[2].target.high_pass=f(3000);
  bands[0].linkedToNext=bands[1].linkedToNext=true;
  const root=document.createElement("div");document.body.append(root);
  const dispose=render(()=><><BandTabs/><ComplementWarning/></>,root);
  try{
    B.resetAppState({bands,activeBandId:bands[1].id,nextBandNum:4,showMag:true,showPhase:true,showTarget:true});
    H.clearHistory();B.setIsDirty(false);
    const alert=()=>root.querySelector('[role="alert"]');
    const click=async(ok:boolean)=>{vi.mocked(ask).mockResolvedValueOnce(ok);alert()!.querySelector("button")!.click();await Promise.resolve()};
    expect(alert()?.textContent).toContain("1 − H");
    await click(false);expect(B.isDirty()).toBe(false);expect(H.canUndo()).toBe(false);
    await click(true);expect(alert()).toBeNull();
    H.undo();expect(alert()).toBeTruthy();H.redo();
    vi.mocked(ask).mockResolvedValueOnce(true);
    root.querySelectorAll<HTMLButtonElement>(".band-tab-close")[1].click();await Promise.resolve();
    expect(vi.mocked(ask).mock.calls.at(-1)?.[0]).toContain("LP 300 / HP 3000 → LP = HP 3000 Hz");
    expect(B.appState.bands[0].target.low_pass?.freq_hz).toBe(3000);
  }finally{dispose();root.remove()}
});
