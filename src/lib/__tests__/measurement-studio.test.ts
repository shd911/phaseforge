import {expect,it,vi} from "vitest";
import {assignModel,modelKey,recommendations} from "../driver-model";
import {hint,sweepIssue,verifySweep} from "../measurement-sweep";
import {newRouting} from "../hqp";
import type {CaptureConfig} from "../rew-capture";
import {invoke} from "@tauri-apps/api/core";
vi.mock("@tauri-apps/api/core",()=>({invoke:vi.fn()}));

const unit={maker:"EX",model:"M",diameter_mm:170,protection:{hp:160,slope:24,source:"test"}};
const d={band_id:"A",x_mm:50,y_mm:200,z_mm:0,unit,diameter_mm:170};
it("keeps individual measurements and clears the previous inherited diameter",()=>{
  expect(modelKey(unit)).toBe(modelKey({...unit,maker:" ex  "}));
  expect(modelKey(unit)).not.toBe(modelKey({...unit,variant:"v2"}));
  expect(assignModel(d,{maker:"B",model:"M"}).diameter_mm).toBeUndefined();
  expect(assignModel({...d,diameter_custom:true,diameter_mm:172},{maker:"B",model:"M"})).toMatchObject({diameter_mm:172,x_mm:50,y_mm:200});
});
it("considers every driver on both physical outputs, leaves a manual value unchanged",()=>{
  const q=newRouting([{id:"A",name:"A"}]);q.rows[0].left="1";q.reference=1;q.rows[0].hp=120;
  const r={...d,unit:{...unit,protection:{...unit.protection,hp:210}}};
  const a={side:"R" as const,drivers:[d,d,d,d],other:{side:"L" as const,drivers:[r]}};
  expect(recommendations(a,q)[0]).toMatchObject({heads:5,value:{hp:210,slope:24}});
  expect(recommendations({...a,other:undefined},q)[0].value).toBeUndefined();
  expect(recommendations({...a,drivers:[d,{...d,unit:undefined}]},q)[0].value).toBeUndefined();
  expect(q.rows[0].hp).toBe(120);
});
it("requires matching bytes, sample rate and sweep channel for the REW file",async()=>{
  const s={name:"L_refR.wav",rate:176400,sweep:"L" as const,sha:"a".repeat(64)};
  expect(hint(s.name)).toBe("L");expect(hint("R_refL.wav")).toBe("R");expect(hint("stereo.wav")).toBeUndefined();
  expect(sweepIssue(s,192000,"L")).toBeTruthy();expect(sweepIssue(s,176400,"R")).toBeTruthy();
  const c={rate:s.rate,reference:"Acoustic",playback:"From file",wav:"/different/L_refR.wav"} as CaptureConfig;
  vi.mocked(invoke).mockResolvedValue(s);
  await expect(verifySweep("/test",c,176400,"L")).resolves.toEqual(s);
  await expect(verifySweep("/test",{...c,rate:48000},176400)).rejects.toThrow();
  vi.mocked(invoke).mockResolvedValueOnce(s).mockResolvedValueOnce({...s,sha:"0".repeat(64)});
  await expect(verifySweep("/test",c,176400)).rejects.toThrow();
});

it("routes the same WAV to the other speaker, swaps only the physical reference, preserves split outputs",async()=>{
  const {withSpeaker,routing}=await import("../hqp");
  const plan=newRouting([{id:"A",name:"Low"},{id:"B",name:"Mid"},{id:"C",name:"High"}]);
  plan.outputs=8;plan.reference=7;plan.sweep="R";
  plan.rows.forEach((r,i)=>Object.assign(r,{left:["5 3","1","7"][i],right:["6 4","2","8"][i],hp:[30,200,2500][i]}));
  const l=withSpeaker(plan,"L");
  expect(routing(l,176400)).toMatchObject({side:"L",reference:8,reference_hp:2500,sweep:"R"});
  expect(routing(l,176400).rows[0].left).toEqual([5,3]);
  expect(withSpeaker(l,"R").reference).toBe(7);
  l.rows[2].left="7 9";
  expect(withSpeaker(l,"R").reference).toBe(0);
  expect(withSpeaker({...plan,outputs:10,reference:10},"L").reference).toBe(10);
});
