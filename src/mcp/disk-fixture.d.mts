export function diskFixture():Promise<{root:string;digests:string[];spectra:number[][];call:(cmd:string,args:any)=>Promise<any>;close:()=>Promise<void>}>;
