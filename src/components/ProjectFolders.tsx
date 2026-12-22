import {createResource,createSignal,For,Show} from "solid-js";
import {invoke} from "@tauri-apps/api/core";
import {L} from "../lib/i18n";
import {currentProjectPath,projectDir,saveProjectAs} from "../lib/project-io";
import {folders,pickPlanFiles,addPlanFiles} from "../lib/project-folders";

export default function ProjectFolders(p:{plan:boolean}){
  const path=()=>projectDir()&&currentProjectPath();
  const [message,tell]=createSignal(""),[busy,wait]=createSignal(false);
  const [state,{refetch}]=createResource(path,async projectPath=>{
    try{return await invoke<Record<string,number|null>>("project_folder_status",{projectPath})}
    catch(e){tell(String(e));return undefined}
  });
  async function act(fn:(projectPath:string)=>Promise<unknown>){
    const projectPath=path();
    if(!projectPath||busy())return;
    wait(true);tell("");
    try{await fn(projectPath);await refetch()}catch(e){tell(String(e))}finally{wait(false)}
  }
  const add=()=>act(async projectPath=>{
    const files=await pickPlanFiles();
    if(files.length&&path()===projectPath)await addPlanFiles(projectPath,files);
  });
  const reveal=(folder="")=>act(projectPath=>invoke("reveal_project_folder",{projectPath,folder}));
  const missing=()=>folders.some(f=>state()?.[f.dir]===null);
  return <Show when={path()} fallback={<button class="tb-btn" data-next-action={L("Сохраните проект в своей папке","Save the project in its folder")} onClick={()=>void saveProjectAs()}>{L("Сохранить как…","Save As…")}</button>}>
    <fieldset class="pf-folders" disabled={busy()}>
      <div class="pf-location">{projectDir()}</div>
      <For each={folders.filter(f=>!p.plan||f.dir==="plan")}>{f=>
        <button class="pf-folder" disabled={state()?.[f.dir]===null} onClick={()=>void reveal(f.dir)}>
          <b>{f.dir}/</b><span>{L(f.ru,f.en)}</span>
          <small>{state()?.[f.dir]===null?L("Нет папки","Missing"):state()?.[f.dir]??"—"}</small>
        </button>}
      </For>
      <div class="studio-actions">
        <button class="tb-btn" onClick={()=>void add()}>{L("Добавить в план…","Add to plan…")}</button>
        <button class="tb-btn" onClick={()=>void reveal()}>{L("Открыть папку проекта","Open project folder")}</button>
        <button class="tb-btn" onClick={()=>void refetch()}>{L("Обновить","Refresh")}</button>
        <Show when={missing()}><button class="tb-btn" onClick={()=>void act(projectPath=>invoke("ensure_project_folders",{projectPath}))}>{L("Создать недостающие папки","Create missing folders")}</button></Show>
      </div>
      <Show when={message()}><p class="studio-warning" role="alert">{message()}</p></Show>
    </fieldset>
  </Show>
}
