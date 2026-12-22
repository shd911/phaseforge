import type {Request} from "./bridge";
export type Dispatch=(request:Request)=>Promise<any>;
export function fixture(protocol:string,run:Dispatch):Promise<{call:Dispatch;close:()=>Promise<void>}>;
