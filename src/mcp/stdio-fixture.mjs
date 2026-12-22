// Run the dispatcher suites once per protocol with PF_TEST_STDIO=api or mcp.
// The test doubles only the webview boundary. Never attach a write to the user's Studio.
import {spawn} from "node:child_process";
import {mkdirSync,mkdtempSync,rmSync} from "node:fs";
import {createServer} from "node:net";
import {join,resolve} from "node:path";
import {createInterface} from "node:readline";
import {once} from "node:events";

export async function fixture(protocol,run){
  if(process.platform!=="darwin"||!["api","mcp"].includes(protocol))throw Error("macOS fixture only");
  const home=mkdtempSync("/tmp/ff-");
  const dir=join(home,"Library/Application Support/phaseforge-studio/mcp");
  mkdirSync(dir,{recursive:true,mode:0o700});
  const server=createServer();
  let child,seq=0,context;
  const called=new Set();
  const close=async()=>{
    if(child){
      child.stdin.end();
      if(child.exitCode===null)await once(child,"exit");
    }
    if(server.listening)await new Promise(done=>server.close(done));
    rmSync(home,{recursive:true,force:true});
    console.log("PF_STDIO",protocol,[...called].sort().join(" "));
  };
  try{
    server.on("connection",socket=>{
      socket.on("error",()=>{});
      const input=createInterface({input:socket});
      input.once("line",async line=>{
        try{
          const payload=JSON.parse(line);
          if(!context||payload.name!==context.name)throw Error("Unexpected test call");
          const data=await run({...context,args:payload.args,name:payload.name});
          socket.end(JSON.stringify({data})+"\n");
        }catch(e){socket.end(JSON.stringify({error:e.message})+"\n")}
      });
    });
    server.listen(join(dir,"live.sock"));
    await once(server,"listening");
    child=spawn(resolve("src-tauri/target/release/phaseforge"),["--"+protocol],{
      env:{HOME:home,PATH:"/usr/bin:/bin"},stdio:["pipe","pipe","inherit"]
    });
    await once(child,"spawn");
    const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
    const rpc=async(method,params)=>{
      const id=++seq;
      child.stdin.write(JSON.stringify({jsonrpc:"2.0",id,method,params})+"\n");
      const {value,done}=await lines.next();
      if(done)throw Error("Unexpected EOF");
      const {id:reply,result,error}=JSON.parse(value);
      if(id!==reply)throw Error("RPC response mismatch");
      if(error||result.isError)throw Error(error?.message??result.content[0].text);
      return result;
    };
    if(protocol==="mcp")await rpc("initialize",{protocolVersion:"2025-11-25",clientInfo:{name:"isolated",version:"1"}});
    const call=async req=>{
      if(context)throw Error("Concurrent dispatch in test fixture");
      context=req;
      try{
        const value=protocol==="api"?await rpc("v1/"+req.name,req.args):
          (await rpc("tools/call",{name:req.name,arguments:req.args})).structuredContent;
        called.add(req.name);
        return value;
      }finally{context=undefined}
    };
    // Only allow further calls after this process received a nonce through the isolated socket.
    const nonce=home.split("/").pop();
    const status=await call({name:"studio_status",args:{},client:"test",peer:nonce});
    if(status.peer!==nonce)throw Error("Studio fixture not isolated");
    return {call,close};
  }catch(e){await close();throw e}
}
