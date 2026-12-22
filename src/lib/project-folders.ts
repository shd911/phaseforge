import {open} from "@tauri-apps/plugin-dialog";
import {invoke} from "@tauri-apps/api/core";
import {L} from "./i18n";
import {showToast} from "./toast";
export {default as folders} from "./project-folders.json";

export async function pickPlanFiles():Promise<string[]>{
  const picked=await open({
    title:L("Ситуационный план, фото и обмеры","Room layout, photos and survey"),
    multiple:true,
    filters:[{name:L("Материалы проекта","Project materials"),extensions:
      ["step","stp","dxf","dwg","ifc","stl","obj","pdf","png","jpg","jpeg","heic","webp","tif","tiff","csv","json","md","txt","xlsx","ods","svg"]}]
  });
  return !picked?[]:Array.isArray(picked)?picked:[picked];
}

export async function addPlanFiles(projectPath:string, files:string[]){
  const failed:string[]=[];
  for(const sourcePath of files){
    try{await invoke("add_plan_file",{projectPath,sourcePath})}
    catch(e){failed.push(sourcePath.split(/[\\/]/).pop()+" · "+String(e))}
  }
  if(failed.length)showToast(L("Не скопировано в plan/","Could not copy to plan/")+" · "+failed.join(" · "),"warn",0);
  return files.length-failed.length;
}
