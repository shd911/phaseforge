// Build cargo test --lib --no-run and set PF_TEST_DISK to the resulting lib test executable.
import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
import {once} from "node:events";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
export async function diskFixture(){
  const worker=spawn(process.env.PF_TEST_DISK,["--ignored","--nocapture","--exact","stdio_disk_test::disk_round_trip"],{stdio:["pipe","pipe","inherit"]});
  const done=once(worker,"exit");
  const lines=createInterface({input:worker.stdout})[Symbol.asyncIterator]();
  const read=async()=>{
    for(;;){
      const {done,value}=await lines.next();
      if(done)throw Error("Native fixture exited");
      if(value.includes("FFDISK"))return JSON.parse(value.split("FFDISK")[1]);
    }
  };
  const root=await read();
  const digests=[], spectra=[], complex=[];
  let queue=Promise.resolve();
  return {root,digests,spectra,complex,call(cmd,args){
    return queue=queue.then(()=>invoke(cmd,args));
  },async close(){worker.stdin.end();assert.equal((await done)[0],0)}};
  async function invoke(cmd,args){
    worker.stdin.write(JSON.stringify({cmd,args})+"\n");
    const response=await read();
    if(cmd==="export_target_txt"){
      const rows=readFileSync(args.path,"utf8").trim().split("\n");
      assert.equal(rows.shift(),"* Freq(Hz)\tSPL(dB)");
      assert.equal(rows.length,512);
      rows.forEach((r,i)=>{
        const [hz,db]=r.split("\t").map(Number);
        assert.ok(Math.abs(hz-args.freq[i])<=0.000501&&Math.abs(db-args.magnitude[i])<=0.000501);
      });
      console.log("PF_DISK",cmd,rows.length);
    }
    if(cmd==="export_fir_wav"){
      const b=readFileSync(args.path);
      assert.equal(b.toString("ascii",0,4),"RIFF");
      assert.equal(b.readUInt32LE(4),b.length-8);
      assert.equal(b.toString("ascii",8,16),"WAVEfmt ");
      assert.equal(b.readUInt16LE(20),3);
      assert.equal(b.readUInt16LE(22),1);
      const rate=b.readUInt32LE(24);
      assert.equal(rate,args.sampleRate);
      assert.equal(b.readUInt16LE(34),64);
      assert.equal(b.toString("ascii",36,40),"data");
      assert.equal(b.readUInt32LE(40),args.impulse.length*8);
      assert.equal(b.length,44+args.impulse.length*8);
      for(let i=0;i<args.impulse.length;i++)assert.ok(Math.abs(b.readDoubleLE(44+i*8)-args.impulse[i])<1e-14);
      const values=[];
      complex.push(values);
      spectra.push([500,1000,8000].map(hz=>{
        let re=0,im=0;
        for(let i=0;i<args.impulse.length;i++){
          const x=b.readDoubleLE(44+i*8), w=2*Math.PI*i*hz/rate;
          re+=x*Math.cos(w); im-=x*Math.sin(w);
        }
        values.push({re,im});
        return 20*Math.log10(Math.hypot(re,im));
      }));
      const digest=createHash("sha256").update(b).digest("hex");
      assert.equal(response,digest);
      digests.push(digest);
      console.log("PF_DISK",cmd,args.impulse.length,rate,digest);
    }else if(cmd==="load_project"||cmd==="save_project")console.log("PF_DISK",cmd,createHash("sha256").update(readFileSync(args.path)).digest("hex"));
    return response;
  }
}
