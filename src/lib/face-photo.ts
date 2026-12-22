import { L } from "./i18n";

export type UV = [number, number];
export interface FacePhoto { jpeg:string; corners:UV[] }

// Map the physical unit square to a perspective view of the front baffle.
// No estimate of absolute scale, depth, or acoustic centres is made here.
export function calibration(corners:UV[]) {
  if(corners.length!==4 || !corners.every((a,i)=>{
    const b=corners[(i+1)%4],c=corners[(i+2)%4];
    return a.every(v=>v>=0&&v<=1) &&
      (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])>0.0001;
  })) throw Error(L("Отметьте четыре разных угла по часовой стрелке, начиная с левого верхнего.","Mark four distinct corners clockwise starting at top left."));
  const [[x,y],[u,v],[s,t],[w,z]]=corners;
  const dx=x-u+s-w,dy=y-v+t-z;
  const det=(u-s)*(z-t)-(w-s)*(v-t);
  const g=(dx*(z-t)-(w-s)*dy)/det, h=((u-s)*dy-(v-t)*dx)/det;
  const A=u*(1+g)-x,B=w*(1+h)-x,C=v*(1+g)-y,D=z*(1+h)-y;
  return {
    image(a:number,b:number):UV {
      const k=1+g*a+h*b;
      return [(A*a+B*b+x)/k,(C*a+D*b+y)/k];
    },
    face([p,q]:UV):UV {
      const a=A-p*g,b=B-p*h,c=C-q*g,d=D-q*h;
      const k=a*d-b*c;
      const X=((p-x)*d-(q-y)*b)/k,Y=(a*(q-y)-c*(p-x))/k;
      if(![X,Y].every(n=>n>=-1e-8&&n<=1+1e-8))
        throw Error(L("Выберите точку внутри размеченного щита.","Choose a point inside the baffle."));
      return [Math.min(1,Math.max(0,X)),Math.min(1,Math.max(0,Y))];
    },
  };
}

// Only materialize pixels from a locally selected raster. Re-encode a bounded
// copy for the project and leave the original (and its EXIF) on disk.
export async function readFace(file:File):Promise<string> {
  if(!file.size || file.size>20*1024*1024)throw Error(L("Фото до 20 МБ.","Photo limit 20 MB."));
  const b=new Uint8Array(await file.slice(0,8).arrayBuffer());
  const type=b[0]===255&&b[1]===216&&b[2]===255?"image/jpeg":
    [137,80,78,71,13,10,26,10].every((x,i)=>b[i]===x)?"image/png":null;
  if(!type)throw Error(L("Выберите фото JPEG или PNG.","Choose JPEG or PNG."));
  const url=URL.createObjectURL(file.slice(0,file.size,type));
  try {
    const img=new Image();img.src=url;
    await img.decode();
    if(!img.naturalWidth||!img.naturalHeight||img.naturalWidth*img.naturalHeight>64000000)
      throw Error(L("Проверьте размер фото. Максимум 64 Мп.","Check photo dimensions. Maximum 64 MP."));
    const scale=Math.min(1,1600/Math.max(img.naturalWidth,img.naturalHeight));
    const canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(img.naturalWidth*scale));canvas.height=Math.max(1,Math.round(img.naturalHeight*scale));
    const ctx=canvas.getContext("2d")!;
    ctx.fillStyle="white";ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(img,0,0,canvas.width,canvas.height);
    for(const quality of [.9,.75,.55]){
      const data=canvas.toDataURL("image/jpeg",quality);
      if(data.startsWith("data:image/jpeg;base64,")&&data.length<=3000023)return data.split(",")[1];
    }
    throw Error(L("Уменьшите размер фотографии.","Reduce photo size."));
  } finally {URL.revokeObjectURL(url)}
}
