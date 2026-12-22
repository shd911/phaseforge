import {createSignal,onMount,onCleanup,Show} from "solid-js";
import {L} from "../lib/i18n";

// A field declares its own next action. The first available one in reading
// order wins. The locator only scrolls: it never confirms or invokes a control.
export default function NextAction(){
  let bar!:HTMLDivElement;
  let target:HTMLElement|undefined;
  const [caption,setCaption]=createSignal("");
  const [outside,setOutside]=createSignal(false);
  function locate(){
    target?.scrollIntoView?.({block:"center",behavior:"instant"});
  }
  onMount(()=>{
    const dialog=bar.closest<HTMLElement>(".studio-review")!;
    const pane=dialog.querySelector<HTMLElement>(".studio-scroll")!;
    const measure=()=>{
      if(!target||!pane?.contains(target)){setOutside(false);return}
      const a=target.getBoundingClientRect(), b=pane.getBoundingClientRect();
      setOutside(a.top<b.top-1||a.bottom>b.bottom+1);
    };
    const update=()=>{
      const next=Array.from(dialog.querySelectorAll<HTMLElement>("[data-next-action]"))
        .find(el=>el.dataset.nextAction&&!el.matches(":disabled")&&!el.closest("fieldset[disabled],[hidden]"));
      if(target!==next){
        target?.classList.remove("guide-current");
        target=next;
        target?.classList.add("guide-current");
      }
      dialog.classList.toggle("guide-focus",!!target);
      setCaption(target?.dataset.nextAction??"");
      measure();
    };
    const observer=new MutationObserver(update);
    observer.observe(dialog,{subtree:true,childList:true,attributes:true,attributeFilter:["data-next-action","disabled","open","hidden"]});
    pane?.addEventListener("scroll",measure,{passive:true});
    window.addEventListener("resize",measure);
    const resize=typeof ResizeObserver==="undefined"?null:new ResizeObserver(measure);
    if(pane)resize?.observe(pane);
    update();
    onCleanup(()=>{
      observer.disconnect();resize?.disconnect();
      pane?.removeEventListener("scroll",measure);window.removeEventListener("resize",measure);
    });
  });
  return <div ref={bar} class="guide-hint" hidden={!caption()}>
    <strong>{L("Сейчас","Next")}</strong><span role="status">{caption()}</span>
    <Show when={outside()}><button type="button" class="tb-btn" onClick={locate}>{L("Показать","Show")}</button></Show>
  </div>;
}
