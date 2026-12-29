const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require("node:assert"),fs=require("fs");
(async()=>{
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH||undefined});
try{
let page=await browser.newPage({viewport:{width:1320,height:1050}});
page.on('pageerror',e=>{console.error(e);process.exitCode=1});
await page.goto(pathToFileURL(__dirname+'/BossPaths.html').href);
await page.waitForFunction(()=>ready,null,{timeout:5000});

const {spawn}=require('child_process'),{once}=require('events');
const proc=spawn('ffmpeg',['-loglevel','error','-y','-framerate','24','-f','image2pipe','-vcodec','mjpeg','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','BossPaths.mp4'],{stdio:['pipe','inherit','inherit']})
const completed=once(proc,'close')
await page.evaluate(()=>{
 const out=document.createElement('canvas');out.width=1440;out.height=900;
 const g=out.getContext('2d');
 function label(text,x,y,size,color=white,align='left',weight=550){
  g.fillStyle=color;g.font=weight+' '+size+'px system-ui';g.textAlign=align;g.fillText(text,x,y)
 }
 window.film=(k,finish)=>{
  seek(k);g.fillStyle='#080f17';g.fillRect(0,0,1440,900);
  label(mode?'Archived wave 20   /   Monk + Gargoyle':'Wave 20   /   Predator + Invoker',36,52,33);
  label('Replay guide    ·    ½ speed',1404,52,24,'#b7cce0','right');
  label(mode?'Watch the orange arrows. Each moving ring expands toward the faint circles.':'Watch P lock the red dash. The orange circles from I activate in place.',36,91,22,'#b7cce0');
  label((k/24).toFixed(2)+' / 90 s',1404,91,22,white,'right');
  for(let i=0;i<2;i++){
   const x=36+i*696,ui=board[i],fs=tracks[i],f=fs[Math.min(k,fs.length-1)];
   g.fillStyle='#122131';g.fillRect(x,123,672,631);
   label(models[i],x+18,163,26,colors[i]);
   label(ui.hp.textContent,x+653,163,25,colors[i],'right');
   g.fillStyle=colors[i];g.fillRect(x,179,672*f.hp/f.cap,5);
   g.drawImage(ui.c.canvas,x,184,672,504);
   label(ui.bosses.textContent,x+18,728,20,'#e5eaf5');
  }
  label(mode?'The earlier simulation used the wrong pair of bosses for wave 20.':'The dashed pink arrow shows Invoker’s direction of movement. It can change.',720,809,24,'#b7cce0','center');
  label('DOTS ARENA     /     SIMULATION     /     1.54M DODGE + 1M SHOP     /     SEED 6039',720,863,18,'#98acbf','center');
  return out.toDataURL('image/jpeg',.94).split(',')[1]
 }
});
for(const [m,start,final,hold] of [[0,373,450,400],[1,980,1045,1004]]){
 await page.evaluate(async m=>await choose(m,19,0),m);
 for(let k=start;k<=final;k++){
  const bytes=Buffer.from(await page.evaluate(k=>window.film(k),k),'base64');
  const n=k===hold?33:2;
  for(let j=0;j<n;j++)if(!proc.stdin.write(bytes))await once(proc.stdin,'drain')
 }
 console.log('Recorded',m,final)
}
proc.stdin.end();assert.equal((await completed)[0],0);
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1})
