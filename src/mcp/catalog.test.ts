import {it,expect} from "vitest";
import {validate} from "./schema";
import {allowed,register,grant,hardware} from "./clients";
import catalog from "./tools.json";
import {checkOutput} from "./checked-execute";

it("every catalog entry has both schemas, rejects malformed payloads and respects client roles",()=>{
  const id="catalog-test";
  register(id,"local");
  expect(new Set(catalog.map(t=>t.name)).size).toBe(catalog.length);
  for(const {name,inputSchema,outputSchema,annotations:{readOnlyHint:read}} of catalog){
    expect(inputSchema.type,name).toBe("object");
    expect(outputSchema,name).toBeDefined();
    expect(()=>validate(name,{unexpectedField:true}),name).toThrow();
    expect(()=>checkOutput(name,null),name).toThrow();
    grant(id,"blocked");expect(allowed(id,name,read),name).toBe(false);
    grant(id,"observer");expect(allowed(id,name,read),name).toBe(read&&name!=="project_file_read");
    grant(id,"engineer");expect(allowed(id,name,read),name).toBe(!hardware.has(name)&&name!=="project_file_read");
    grant(id,"operator");expect(allowed(id,name,read),name).toBe(!["project_file_read","hqp_volume","rew_series_start","rew_series_resume","rew_capture_start"].includes(name));
  }
});
