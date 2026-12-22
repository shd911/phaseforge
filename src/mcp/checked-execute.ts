// Only imported by tests. A contract mismatch must never cause a live write to be retried.
import {execute as run, type Request} from "./bridge";
import catalog from "./tools.json";
import {expect,beforeAll,afterAll} from "vitest";
import {fixture} from "./stdio-fixture.mjs";
let client:Awaited<ReturnType<typeof fixture>>|undefined;
const mode=(globalThis as any).process.env.PF_TEST_STDIO;
if(mode){
  beforeAll(async()=>{client=await fixture(mode,run)});
  afterAll(async()=>{await client?.close()});
}
type Schema = {type?:string;enum?:unknown[];required?:string[];anyOf?:Schema[];properties?:Partial<Record<string,Schema>>;
  items?:Schema;additionalProperties?:Schema};
function check(s:Schema,v:unknown,path:string):void {
  if(s.enum&&!s.enum.includes(v))throw Error(path+" unexpected value");
  if(s.anyOf){
    const failures:string[]=[];
    if(!s.anyOf.some(option=>{
      try{check(option,v,path);return true}
      catch(e){failures.push(String(e));return false}
    }))throw Error(failures.join(" or "));
  }
  const kind=v===null?"null":Array.isArray(v)?"array":typeof v;
  if(s.type && s.type!==kind && !(s.type==="integer"&&Number.isInteger(v)))
    throw Error(path+" expected "+s.type+", received "+kind);
  if(Array.isArray(v)&&s.items)v.forEach((item,i)=>check(s.items!,item,path+"["+i+"]"));
  if(v&&typeof v==="object"&&!Array.isArray(v)){
    for(const k of s.required??[])if(!Object.hasOwn(v,k))throw Error(path+" missing "+k);
    for(const [k,x] of Object.entries(v)){
      const field=s.properties?.[k]??s.additionalProperties;
      if(field)check(field,x,path+"."+k);
    }
  }
}
export function checkOutput(name:string,result:unknown){
  const tool=catalog.find(row=>row.name===name);
  if(!tool)throw Error("Unknown command "+name);
  check(tool.outputSchema as unknown as Schema,JSON.parse(JSON.stringify(result)),name);
}
export async function execute(request:Request){
  const log=(status:string)=>{
    if(!client)return;
    const {testPath,currentTestName}=expect.getState();
    const {action,mode,sum,control,clear_distance,distance_cm,remove_photo,points,route,phase_bounds}=request.args;
    const variant=[action,mode,sum?"sum":"",control,clear_distance?"clear_distance":distance_cm!==undefined?"distance_cm":"",remove_photo?.kind,points?"points":"",route,phase_bounds?"phase":""].
      filter(v=>typeof v==="string"&&v).join("/");
    console.log("PF_CASE",JSON.stringify([request.name,status,testPath?.split("/").at(-1),currentTestName,variant]));
  };
  try{
    const result=await (client?.call??run)(request);
    checkOutput(request.name,result);
    log("ok");
    return result;
  }catch(e){log("error");throw e}
}
