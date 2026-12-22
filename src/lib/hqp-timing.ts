import type {BandState} from "../stores/bands";
import {primary,timingKind} from "./rew";
import type {Protection,Routing} from "./hqp";

export type WavTiming = {taps:number;rateHz:number;padding:"end"};

// Only remote measurement profiles use these receipts. A full playback
// export may include an extra FIR and does not obey this power-of-two rule.
function measurementTail(rate:number,hz:number){
  if(!Number.isInteger(rate)||rate<8000||rate>768000||
     !Number.isFinite(hz)||hz<5||hz>40000||hz>=rate*.45)return null;
  const wanted=Math.max(1024,Math.ceil(16*rate/hz));
  let n=1024;
  while(n<wanted)n*=2;
  return n;
}

function validShape(raw:WavTiming|null|undefined,rate:number){
  if(!raw||raw.padding!=="end"||raw.rateHz!==rate||!Number.isInteger(raw.taps)||
    raw.taps<1024||raw.taps>(measurementTail(rate,5)??0)||(raw.taps&(raw.taps-1))!==0)return null;
  return {taps:raw.taps,rateHz:rate,padding:"end" as const};
}

export function commonWavTiming(raw:WavTiming|undefined,rate:number,q:Routing|null|undefined){
  const value=validShape(raw,rate);
  if(!value||!q?.rows.length)return null;
  const shared=q.rows.find(r=>r.left.includes(q.reference)||r.right.includes(q.reference));
  let expected=measurementTail(rate,shared?.hp??q.reference_hp);
  if(expected==null)return null;
  for(const row of q.rows){
    const n=measurementTail(rate,row.hp);
    if(n==null)return null;
    expected=Math.max(expected,n);
  }
  return value.taps===expected?value:null;
}

// Historical captures contain the two active filters, not the whole route.
// Other bands may have extended this measurement package at capture time.
function paths(p:Protection){
  const n=measurementTail(p.rate,p.hp),ref=measurementTail(p.rate,p.ref_hp);
  if(n==null||ref==null)return;
  if(p.wavTiming!==undefined){
    const t=validShape(p.wavTiming,p.rate);
    if(t&&t.taps>=Math.max(n,ref))return {source:"receipt" as const,taps:t.taps,refTaps:t.taps};
    return;
  }
  return {source:"legacyEstimate" as const,taps:n,refTaps:ref};
}

// Diagnostic only. Never shift a trace, remove acoustic flight time,
// or sum REW's existing IR shift into the delay a second time.
export function wavTimingPreview(bands:BandState[]){
  return bands.flatMap(b=>{
    const t=primary(b), c=t?.info.studioCapture, p=c?.protection;
    if(!t||!p||c?.route!=="hqp"||c.reference!=="Acoustic"||timingKind(t)!=="Acoustic"||
       p.rate!==c.rate||t.ir?.sampleRate!==c.rate||!Number.isFinite(t.info.delay)||
       typeof p.profile!=="string"||!/^PF-\d{8}-\d{6}-\d{6}-[LR]-\d{2}$/.test(p.profile))return [];
    const shape=paths(p);
    if(!shape)return [];
    const lengthDeltaMs=(shape.taps-shape.refTaps)*1000/p.rate;
    const measuredMs=t.info.delay!*1000;
    const peak=t.info.timeOfIRPeakSeconds;
    const estimatedPeakMs=peak!=null&&Number.isFinite(peak)?peak*1000-lengthDeltaMs:null;
    // REW has already accounted for these in the stored impulse.
    const {clockAdjustmentPPM:ppm,cumulativeIRShiftSeconds:shift}=t.info;
    const clockAdjustmentPPM=ppm!=null&&Number.isFinite(ppm)?ppm:null;
    const irShiftUs=shift!=null&&Number.isFinite(shift)?shift*1e6:null;
    return [{bandId:b.id,uuid:t.uuid,rateHz:p.rate,...shape,measuredMs,lengthDeltaMs,estimatedPeakMs,clockAdjustmentPPM,irShiftUs,
      estimatedMs:measuredMs-lengthDeltaMs,applied:false as const}];
  });
}
