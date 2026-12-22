export function diskFixture():Promise<{root:string;digests:string[];call:(cmd:string,args:any)=>Promise<any>;close:()=>Promise<void>}>;
