import {it,vi,expect,beforeEach} from "vitest";
import {remoteSession} from "./remote-capture";
const mocks=vi.hoisted(()=>({host:"player-a",send:vi.fn(),invoke:vi.fn(),check:vi.fn(),profile:"LF",transport:"playAcknowledged"}));
vi.mock("@tauri-apps/api/core",()=>({invoke:mocks.invoke}));
vi.mock("../stores/bands",()=>({exportSampleRate:()=>48000}));
vi.mock("./player-link",()=>({inspectMac:mocks.send,sshHost:()=>mocks.host,
  playerMac:()=>({token:"one",report:{transport:mocks.transport}}),agentBusy:()=>false,agentError:()=>"",reportedVolume:()=>-30}));
vi.mock("./measurement-package",()=>({currentPackage:()=>({token:"one",folder:"fixture",names:["mute","LF"],sweepSha:"sha",sweep:1}),
  verifiedPackage:()=>({active:mocks.profile,sweepHash:"sha"}),checkPackage:mocks.check}));
beforeEach(()=>{
  vi.resetAllMocks();mocks.host="player-a";mocks.transport="playAcknowledged";mocks.profile="LF";
  mocks.invoke.mockResolvedValue({token:"one",report:{transport:"stopped"}});
  mocks.check.mockImplementation(async(index?:number)=>{if(index===0)mocks.profile="mute";return true});
});
it("lost Play acknowledgement cannot suppress or redirect Stop",async()=>{
  mocks.send.mockRejectedValue(Error("ack lost"));
  const s=remoteSession("LF",-30,"sha");
  await expect(s.play()).rejects.toThrow("ack lost");
  mocks.host="player-b";
  const first=s.finish(true),second=s.finish(true);
  expect(second).toBe(first);
  await expect(first).rejects.toThrow();
  expect(mocks.invoke).toHaveBeenCalledTimes(1);
  expect(mocks.invoke).toHaveBeenCalledWith("hqp_agent",expect.objectContaining({host:"player-a",expected:"one",request:expect.objectContaining({action:"stop"})}));
  await expect(s.play()).rejects.toThrow();
  expect(mocks.send).toHaveBeenCalledTimes(1);
  expect(mocks.check).not.toHaveBeenCalled();
});
it("waits for delayed Play and confirms MUTE without a duplicate command",async()=>{
  let release!:()=>void;
  mocks.send.mockImplementation(()=>new Promise<void>(r=>{release=r}));
  const s=remoteSession("LF",-30,"sha");
  const play=expect(s.play()).rejects.toThrow();
  const finished=s.finish(true);
  release();await play;await finished;
  expect(mocks.profile).toBe("mute");
  expect(mocks.invoke).toHaveBeenCalledTimes(1);
  expect(mocks.send).toHaveBeenCalledTimes(1);
});
it("fails on a stale gain or missing sweep",()=>{
  expect(()=>remoteSession("LF",-20,"sha")).toThrow();
  expect(()=>remoteSession("LF",-30,"old")).toThrow();
});

it("a cancellation during final verification upgrades finish and stops exactly once",async()=>{
  mocks.send.mockResolvedValue(undefined);
  const s=remoteSession("LF",-30,"sha");
  await s.play();
  mocks.check.mockImplementationOnce(async()=>{void s.finish(true);return true});
  await s.finish(false);
  expect(mocks.invoke).toHaveBeenCalledTimes(1);
  expect(mocks.profile).toBe("mute");
});

it("stops after an ambiguous resolved Play even when the caller finishes normally",async()=>{
  mocks.send.mockResolvedValue(undefined);
  mocks.transport="unknown";
  const s=remoteSession("LF",-30,"sha");
  await expect(s.play()).rejects.toThrow("Play unconfirmed");
  await s.finish(false);
  expect(mocks.send).toHaveBeenCalledTimes(1);
  expect(mocks.invoke).toHaveBeenCalledTimes(1);
  expect(mocks.profile).toBe("mute");
});
it("preserves both verification and Stop errors",async()=>{
  mocks.send.mockResolvedValue(undefined);
  const s=remoteSession("LF",-30,"sha");
  await s.play();
  mocks.check.mockResolvedValueOnce(false);
  mocks.invoke.mockResolvedValueOnce({token:"one",report:{transport:"unknown"}});
  await expect(s.finish(false)).rejects.toThrow(/Профиль не подтверждён.*Stop unconfirmed/);
  expect(mocks.invoke).toHaveBeenCalledTimes(1);
});
