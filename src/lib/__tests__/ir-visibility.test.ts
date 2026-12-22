import {expect,it} from "vitest";
import {irGroupToggle} from "../ir-visibility";
it.each([["Measurement", "Corrected"], ["Mid", "Σ corrected"]])("restores IR and Step after hiding both for %s", (a,b)=>{
  const entries=[a+" IR",a+" Step",b+" IR",b+" Step"].map(label=>({label,visible:true}));
  function click(s:"IR"|"Step") {
    const {indices,visible}=irGroupToggle(entries,s);
    for(const i of indices)entries[i].visible=visible;
    return entries.map(e=>e.visible);
  }
  entries[0].visible=false;
  click("IR");
  expect(click("Step")).toEqual([false,false,false,false]);
  expect(click("IR")).toEqual([true,false,true,false]);
  expect(click("Step")).toEqual([true,true,true,true]);
});
