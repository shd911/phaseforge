export function diskFixture():Promise<{root:string;digests:string[];spectra:number[][];complex:{re:number;im:number}[][];call:(cmd:string,args:any)=>Promise<any>;close:()=>Promise<void>}>;
