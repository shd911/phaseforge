import {it,expect,vi} from "vitest";
const state=vi.hoisted(()=>({receipt:{} as any,invoke:vi.fn()}));
vi.mock("@tauri-apps/api/core",()=>({invoke:state.invoke}));
vi.mock("../lib/project-io",()=>({currentProjectPath:()=>"/fixture/test.pfproj",projectDir:()=>"/fixture"}));
vi.mock("../lib/measurement-package",()=>({currentPackage:()=>state.receipt}));
vi.mock("../stores/bands",()=>({exportSampleRate:()=>48000,appState:{bands:[{}],hqp:{reference:1,rows:[{left:[1],right:[2],hp:300}]}}}));
vi.mock("../lib/rew",()=>({}));
vi.mock("../lib/hqp-import",()=>({}));
vi.mock("../lib/hqp",()=>({}));
import {filesReport} from "./assets";
it.each(["complete","xmlOnly","unavailable","missing","extra","badLength","badRate","badDigest","unknownTiming","invalidTiming","legacyLengths","combined"])("receipt %s",async kind=>{
  const names=["settings-with-profiles.xml","protection/ref.wav","protection/01.wav"];
  const sha="e".repeat(64);
  const hashes=Object.fromEntries(names.map(n=>[n,sha]));
  if(kind==="xmlOnly"){delete hashes[names[1]];delete hashes[names[2]]}
  if(kind==="extra")hashes["unrelated.wav"]=sha;
  state.receipt={folder:"/fixture/PF",channels:[[2]],hashes,wavTiming:["unknownTiming","legacyLengths"].includes(kind)?undefined:{rateHz:48000,taps:kind==="invalidTiming"?2048:4096,padding:"end"}};
  const files=names.map(n=>({file_id:n,relative:"HQPlayer/PF/"+n}));
  state.invoke.mockImplementation(async(cmd,{fileId})=>{
    if(!fileId)return {files:files.filter((_,i)=>i!==1||!["missing","unavailable"].includes(kind)),unavailable:kind==="unavailable"?[files[1]]:[]};
    return {...files.find(f=>f.file_id===fileId),sha256:["badDigest","combined"].includes(kind)?"a".repeat(64):sha,wav:fileId.endsWith("wav")?
      {channels:kind==="combined"?2:1,rate_hz:["badRate","combined"].includes(kind)?44100:48000,
        frames:kind==="badLength"||kind==="combined"||(["legacyLengths","invalidTiming"].includes(kind)&&fileId===names[1])?2048:4096}:undefined};
  });
  const result=await filesReport();
  expect(result.verified).toBe(kind==="complete");
  if(kind==="missing"||kind==="unavailable")expect(result.files[1].status).toBe(kind);
  if(kind==="xmlOnly")expect(result.complete).toBe(false);
  expect(result.hashes_match).toBe(["complete","unknownTiming","badRate","badLength","invalidTiming","legacyLengths"].includes(kind));
  if(kind==="combined")expect(result.files[1].issues).toEqual(["hash mismatch","not mono","rate mismatch","length mismatch"]);
  if(kind==="legacyLengths"){
    expect(result.timing_status).toBe("missing");
    expect(result.equal_length).toBe(false);
    expect(result.files[1].issues).toContain("unequal lengths");
  }
  if(kind==="invalidTiming"){
    expect(result.timing_status).toBe("invalid");
    expect(result.receipt).toBeNull();
    expect(result.files[1].issues).toContain("timing invalid");
  }
  if(kind==="badLength")expect(result.files[1].status).toBe("length mismatch");
  if(kind==="badRate")expect(result.files[1].status).toBe("format mismatch");
});
