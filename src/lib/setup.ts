import type { AppState } from "../stores/bands";
import {bandTiming,timingWarnings} from "./rew";
import {L} from "./i18n";

export function setupStatus(s:AppState){
  const g=s.geometry,bs=s.bands,n=bs.length;
  const placed=bs.filter(b=>g?.drivers.some(d=>d.band_id===b.id)).length;
  const loaded=bs.filter(b=>b.measurement).length;
  const phased=bs.filter(b=>b.measurement?.phase?.length).length;
  const removed=bs.filter(b=>b.settings?.delay_removed).length;
  const models=bs.filter(b=>b.bem).length;
  const size=!!(g?.in_wall||(g?.width_mm&&g.height_mm));
  const sources=bs.map(b=>{
    return {band_id:b.id,reference:bandTiming(b),
      phase:!!b.measurement?.phase?.length,delay_removed:!!b.settings?.delay_removed};
  });
  const warnings=timingWarnings(bs);
  if(removed)warnings.push(L("Время пролёта вычтено в полосах","Flight time removed on bands")+" · "+removed+"/"+n+
    L(". Проверьте исходную фазу до согласования.",". Verify original phase before alignment."));

  const ready=n>1&&phased===n&&bs.every(b=>b.targetEnabled)&&(!removed||removed===n);
  // Input presence is evidence, not an acoustic acceptance or an export log.
  const suggested=!size?3:placed<n||!g?.mic?4:loaded<n||warnings.length||phased<n?5:7;
  return {suggested_step:suggested,bands:n,dimensions:size,drivers:g?.drivers.length??0,
    placed_bands:placed,common_mic:!!g?.mic,measurements:loaded,phase_bands:phased,
    bem_bands:models,photo:!!(g?.photo||g?.reference_jpeg||g?.other?.photo||g?.other?.reference_jpeg),can_try_joint:ready,sources,warnings};
}
