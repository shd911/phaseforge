import { L } from "./i18n";

// Millimetres, as seen facing the speaker. Geometry is independent of the
// signal path. A referenced measurement already includes propagation.
export interface Point {
  x_mm: number;
  y_mm: number;
  z_mm: number;
}
export interface DriverModel {
  maker:string; model:string; variant?:string; diameter_mm?:number;
  protection?:{hp:number;slope:number;source:string};
}
export interface Driver extends Point {
  unit?:DriverModel;
  diameter_custom?:boolean;
  band_id: string;
  diameter_mm?: number;
}
export type SpeakerSide="L"|"R";
// A zero-based physical driver row. An unbound datum keeps the frame when its
// band is removed. corner_mm locates the origin in a calibrated baffle frame.
export interface Datum {row?:number; floor_mm?:number; corner_mm?:Point}
export interface Geometry {
  side?:SpeakerSide;
  other?:Geometry;
  in_wall?:boolean;
  datum?:Datum;
  reference_jpeg?:string;
  photo?: import("./face-photo").FacePhoto;
  width_mm?: number;
  height_mm?: number;
  depth_mm?: number;
  mic?: Point;
  drivers: Driver[];
}
export const maxDrivers = 64;
const limit = 100000;
const inBounds = (n:number, min:number, max=limit) => Number.isFinite(n) && n>=min && n<=max;
const positive = (x:number) => inBounds(x,0.000001);

export function emptyGeometry(g:Geometry) {
  return !g.in_wall && !g.datum && !g.photo && !g.reference_jpeg && !g.drivers.length && !g.mic && [g.width_mm,g.height_mm,g.depth_mm].every(v=>v===undefined);
}
export function validateGeometry(g:Geometry, ids:string[]) {
  if (emptyGeometry(g) || [g.width_mm,g.height_mm,g.depth_mm].some(v=>v!==undefined&&!positive(v)))
    throw Error(L("Проверьте габариты в мм.","Check cabinet dimensions in mm."));
  const bad=()=>new Error(L("Проверьте сторону и ноль координат.","Check side and coordinate origin."));
  if(g.side!==undefined&&g.side!=="R"&&g.side!=="L")throw bad();
  if(g.other){
    if(!g.side||!g.other.side||g.side===g.other.side||g.other.other)throw bad();
    validateGeometry(g.other,ids);
  }
  const a=g.datum;
  if(a?.row!==undefined){
    const d=g.drivers[a.row];
    if(!Number.isInteger(a.row)||!d||d.x_mm!==0||d.y_mm!==0||d.z_mm!==0)throw bad();
  }
  if(a?.corner_mm&&!withinFace(g,{x_mm:0,y_mm:0,z_mm:0}))throw bad();
  if(g.photo&&a&&!a.corner_mm)throw bad();
  if(a?.floor_mm!==undefined){
    if(!positive(a.floor_mm))throw Error(L("Укажите положительное расстояние до пола в мм.","Enter positive floor distance in mm."));
    if(g.drivers.some(d=>d.y_mm>a.floor_mm!)||(g.mic&&g.mic.y_mm>a.floor_mm))
      throw Error(L("Центр или микрофон ниже пола. Проверьте Y.","Driver or mic below the floor. Check Y."));
  }
  const m=g.mic;
  if (m && !(inBounds(m.x_mm,-limit)&&inBounds(m.y_mm,-limit)&&positive(m.z_mm)))
    throw Error(L("Для микрофона задайте X, Y и расстояние Z перед щитом.","Set mic X, Y and a positive Z in front of the baffle."));
  if (g.drivers.length>maxDrivers) throw Error(L("До 64 динамиков.","Up to 64 drivers."));
  g.drivers.forEach((d,i)=>{
    if(d.unit){
      const u=d.unit,h=u.protection;
      if([u.maker,u.model,...(u.variant?[u.variant]:[])].some(x=>!x?.trim()||x.length>120||/[\x00-\x1f\x7f]/.test(x))
        ||(u.diameter_mm!==undefined&&!positive(u.diameter_mm))
        ||(!d.diameter_custom&&d.diameter_mm!==u.diameter_mm)
        ||(h&&(!(h.hp>=5&&h.hp<=40000)||![12,24,48].includes(h.slope)||!h.source.trim()||h.source.length>240)))
        throw Error("№"+(i+1)+" · "+L("Проверьте модель, размер и источник ФВЧ.","Check model, size and protection source."));
    }
    if (ids.filter(k=>k===d.band_id).length!==1) throw Error(L("Проверьте полосу","Check band")+" №"+(i+1));
    if (!withinFace(g,d))
      throw Error("№"+(i+1)+" · "+L("Укажите X и Y центра в пределах щита.","Specify X and Y on the baffle."));
    if (!inBounds(d.z_mm,-limit) || (d.diameter_mm!==undefined&&!positive(d.diameter_mm)))
      throw Error("№"+(i+1)+" · "+L("Проверьте Z и диаметр.","Check Z and diameter."));
  });
}
export function hasDriverData(g?:Geometry|null):boolean{
  return !!(g&&(g.reference_jpeg||g.drivers.some(d=>d.unit)||hasDriverData(g.other)));
}
export function modernGeometry(g?:Geometry|null){
  return hasDriverData(g)||!!(g?.datum||g?.in_wall||g?.side||g?.other);
}
export function cabinetReady(g?:Geometry|null){return !!(g?.in_wall||(g?.width_mm&&g.height_mm))}
export function heightMetres(g:Geometry|undefined,p:Point|undefined) {
  const h=g?.datum?.floor_mm;
  return h===undefined||!p?undefined:Math.round((h-p.y_mm)*1e6)/1e9;
}
export function facePoint(g:Geometry,p:Point):Point {
  const o=g.datum?.corner_mm;
  return o?{x_mm:p.x_mm+o.x_mm,y_mm:p.y_mm+o.y_mm,z_mm:p.z_mm+o.z_mm}:p;
}
export function framed(g:Geometry){return !g.in_wall&&(!g.datum||!!g.datum.corner_mm)}
function withinFace(g:Geometry,p:Point){
  const q=facePoint(g,p);
  return inBounds(p.x_mm,-limit)&&inBounds(p.y_mm,-limit)&&inBounds(q.z_mm,-limit)
    &&(framed(g)?inBounds(q.x_mm,0,g.width_mm)&&inBounds(q.y_mm,0,g.height_mm)
       :inBounds(q.x_mm,-limit)&&inBounds(q.y_mm,-limit));
}
export function shiftOrigin(g:Geometry,index:number):Geometry {
  const d=g.drivers[index];
  if(!d)throw Error(L("Выберите центр ВЧ.","Select the tweeter centre."));
  const move=<T extends Point>(p:T):T=>({...p,x_mm:p.x_mm-d.x_mm,y_mm:p.y_mm-d.y_mm,z_mm:p.z_mm-d.z_mm});
  const floor=g.datum?.floor_mm;
  const original=facePoint(g,d);
  return {...g,datum:{row:index,floor_mm:floor===undefined?undefined:floor-d.y_mm,
    corner_mm:!g.datum||g.datum.corner_mm?{x_mm:original.x_mm,y_mm:original.y_mm,z_mm:original.z_mm}:undefined},
    drivers:g.drivers.map(move),mic:g.mic?move(g.mic):undefined};
}
export function omitDrivers(g:Geometry,remove:(d:Driver,i:number)=>boolean):Geometry {
  const i=g.datum?.row,rest=g.drivers.filter((d,k)=>!remove(d,k));
  const out={...g,drivers:rest};
  if(g.datum&&i!==undefined){
    const row=rest.indexOf(g.drivers[i]);
    out.datum={...g.datum,row:row<0?undefined:row};
  }
  return out;
}
export function withoutBand(g:Geometry,id:string):Geometry|undefined {
  const next=omitDrivers(g,d=>d.band_id===id);
  if(g.other)next.other=withoutBand(g.other,id);
  return emptyGeometry(next)?next.other:next;
}
export type Direction = "up"|"down"|"left"|"right";
export function placeAt(a:Pick<Point,"x_mm"|"y_mm">, spacing:number, direction:Direction) {
  if (!inBounds(a.x_mm,-limit)||!inBounds(a.y_mm,-limit)||!positive(spacing))
    throw Error(L("Введите координаты исходного центра и расстояние больше нуля.","Set the base centre and positive spacing."));
  return {
    x_mm:a.x_mm+(direction==="left"?-spacing:direction==="right"?spacing:0),
    y_mm:a.y_mm+(direction==="up"?-spacing:direction==="down"?spacing:0),
  };
}
const distance = (a:Point,b:Point) => Math.hypot(b.x_mm-a.x_mm,b.y_mm-a.y_mm,b.z_mm-a.z_mm);

// Index numbers are 1-based and follow physical rows, not crossover order.
// A geometry-derived path difference is not a recommended host delay.
export function geometryReport(g:Geometry) {
  const mic=g.mic;
  const paths_mm=mic?g.drivers.map(d=>distance(d,mic)):null;
  const pairs=[];
  const edges:number[]=[];
  for(const [i,a] of g.drivers.entries()){
    const p=facePoint(g,a);
    if (framed(g) && a.diameter_mm && Math.min(p.x_mm,p.y_mm,(g.width_mm??Infinity)-p.x_mm,
        (g.height_mm??Infinity)-p.y_mm)<a.diameter_mm/2) edges.push(i+1);
    for(let j=i+1;j<g.drivers.length;j++){
      const b=g.drivers[j];
      const planar_mm=Math.hypot(b.x_mm-a.x_mm,b.y_mm-a.y_mm);
      const delta=paths_mm?paths_mm[j]-paths_mm[i]:null;
      pairs.push({
        from:i+1,to:j+1,planar_mm,spatial_mm:distance(a,b),
        path_delta_mm:delta,path_delta_us:delta===null?null:delta*1000/343,
        projected_overlap:!!(a.diameter_mm && b.diameter_mm && planar_mm<(a.diameter_mm+b.diameter_mm)/2),
      });
    }
  }
  return {speed_m_s:343,paths_mm,pairs,over_edge:edges};
}


// Do not expose the embedded JPEG through project_get or previews.
export function geometryPublic(g?:Geometry|null):Geometry|null {
  if(!g)return null;
  const {photo,reference_jpeg,other,...rest}=g;
  if(!other)return rest;
  const {photo:otherPhoto,reference_jpeg:otherJpeg,...safe}=other;
  return {...rest,other:safe};
}
