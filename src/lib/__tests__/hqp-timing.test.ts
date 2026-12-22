// @vitest-environment jsdom
import {describe,expect,it} from "vitest";
import {commonWavTiming,wavTimingPreview} from "../hqp-timing";
import type {BandState} from "../../stores/bands";

const rate=176400;
function sample(hp:number,delay:number,peak:number,extra:Record<string,unknown>={}){
  const protection={hp,ref_hp:2500,rate,profile:"PF-20260101-235900-000000-R-01",...extra};
  const info={delay,timeOfIRPeakSeconds:peak,cumulativeIRShiftSeconds:4e-6,
    studioCapture:{route:"hqp",reference:"Acoustic",rate,protection}};
  return {id:String(hp),rew:[{role:"primary",uuid:"test",info,ir:{sampleRate:rate,timingReference:"Acoustic reference"}}]} as unknown as BandState;
}
describe("protection WAV timing",()=>{
  it("estimates signed offsets only from the captured profile, without applying them",()=>{
    const bands=[sample(30,.724562817,.724741938),sample(200,.074100864,.074135954),sample(2500,-.007248094,-.007236671)];
    const before=JSON.stringify(bands);
    const rows=wavTimingPreview(bands);
    expect(rows.map(r=>r.taps)).toEqual([131072,16384,2048]);
    expect(rows.map(r=>r.refTaps)).toEqual([2048,2048,2048]);
    expect(rows.map(r=>r.lengthDeltaMs)).toEqual([129024000/rate,14336000/rate,0]);
    expect(rows[0].estimatedMs-rows[2].estimatedMs).toBeCloseTo(.38234,5);
    expect(rows[1].estimatedPeakMs!-rows[2].estimatedPeakMs!).toBeCloseTo(.102784,5);
    expect(rows.every(r=>r.source==="legacyEstimate"&&!r.applied)).toBe(true);
    expect(JSON.stringify(bands)).toBe(before);
    expect(wavTimingPreview([sample(2500,0,0,{ref_hp:30})])[0].lengthDeltaMs).toBe(-129024000/rate);
  });
  it("reports REW clock and sub-sample alignment without applying either twice",()=>{
    const b=sample(2500,-.007,-.006);
    b.rew![0].info.clockAdjustmentPPM=2.7;
    expect(wavTimingPreview([b])[0]).toMatchObject({clockAdjustmentPPM:2.7,irShiftUs:4,estimatedMs:-7,estimatedPeakMs:-6});
    delete b.rew![0].info.cumulativeIRShiftSeconds;
    b.rew![0].info.clockAdjustmentPPM=NaN;
    expect(wavTimingPreview([b])[0]).toMatchObject({clockAdjustmentPPM:null,irShiftUs:null});
  });
  it("keeps equal-length estimates unchanged and rejects invalid provenance",()=>{
    const wavTiming={taps:131072,rateHz:rate,padding:"end" as const};
    const [r]=wavTimingPreview([sample(30,-.006,-.005,{wavTiming})]);
    expect(r).toMatchObject({measuredMs:-6,estimatedMs:-6,estimatedPeakMs:-5,lengthDeltaMs:0,source:"receipt"});
    const q={rows:[{hp:30,left:[5],right:[6]},{hp:2500,left:[7],right:[8]}],reference:7,reference_hp:10} as import("../hqp").Routing;
    expect(commonWavTiming(wavTiming,rate,q)).toEqual(wavTiming);
    expect(commonWavTiming(wavTiming,48000,q)).toBeNull();
    expect(commonWavTiming(wavTiming,rate,{...q,reference:4})).toBeNull();
    expect(commonWavTiming({...wavTiming,taps:524288},rate,{...q,reference:4})?.taps).toBe(524288);
    for(const taps of [0,1024,12345,131073,262144,1048576]){
      expect(commonWavTiming({...wavTiming,taps},rate,q)).toBeNull();
    }
    for(const taps of [0,1024,12345,131073,2097152]){
      expect(wavTimingPreview([sample(30,0,0,{wavTiming:{...wavTiming,taps}})])).toEqual([]);
    }
    expect(wavTimingPreview([sample(30,0,0,{wavTiming:null})])).toEqual([]);
    expect(wavTimingPreview([sample(2500,0,0,{wavTiming})])[0].taps).toBe(131072);
    expect(wavTimingPreview([sample(30,0,0,{wavTiming:{...wavTiming,rateHz:44100}}),
      sample(5,1,0,{profile:"custom"}),sample(30,NaN,0),sample(0,0,0),sample(30,0,0,{rate:48000})])).toEqual([]);
    const b=sample(30,0,0);
    b.rew![0].ir.timingReference="Loopback";
    expect(wavTimingPreview([b])).toEqual([]);
  });
});
