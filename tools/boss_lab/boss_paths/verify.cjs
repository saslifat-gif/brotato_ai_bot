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
await page.screenshot({path:'preview.png',fullPage:true})
assert(await page.evaluate(()=>t===400&&idx===19&&tracks.every(fs=>fs[t].w.length===10&&fs[t].w.every(q=>!q[5]&&!q[6]))))
console.log('locked lanes',await page.evaluate(()=>tracks.map(fs=>{
 let errs=[]
 for(let j=0;j<fs.length;j++){
  let e=fs[j].e.find(p=>p[3]===4);if(!e||e[8]!==1||e[9]!==5)continue;
  let end=fs[j+30-e[9]]?.e.find(p=>p[3]===4);if(!end)continue
  let [dx,dy]=projection(e);
  let [x,y]=dashPath(e[0],e[1],dx,dy).at(-1);
  let err=Math.hypot(x-end[0],y-end[1]);
  if(!(err<=.02))throw Error('dash error at tick '+j+' = '+err);
  errs.push([j,err])
 }
 if(errs.length!==27)throw Error('expected 27 dashes per side');
 return [errs.length,Math.max(...errs.map(p=>p[1]))]
})))
await page.click('#paths');assert(await page.evaluate(()=>!showPaths));await page.click('#paths')
await page.click('#dash');assert(await page.evaluate(()=>t>400&&dashes.includes(t)))
await page.click('#old');await page.waitForFunction(()=>ready&&mode===1)
await page.screenshot({path:'ring.png',fullPage:true})
console.log('moving ring',await page.evaluate(()=>tracks.map(fs=>{
 const ws=fs[t].w.filter(q=>q[3]>0&&(q[5]||q[6]));
 if(ws.length!==20)throw Error('ring missing');
 const err=Math.max(...ws.map(q=>Math.min(...fs[t+1].w.map(p=>Math.hypot(p[0]-q[0]-q[5]/24,p[1]-q[1]-q[6]/24)))))
 if(!(err<=.02))throw Error('ring error = '+err);
 return [ws.length,err]
})))
await page.click('#payday');await page.waitForFunction(()=>ready&&idx===7)
await page.click('#boss');await page.waitForFunction(()=>ready&&idx===19&&mode===0)
await page.click('#play');await page.waitForFunction(()=>t>=404);await page.click('#play')
await page.setViewportSize({width:390,height:846})
await page.screenshot({path:'mobile.png',fullPage:true})
console.log('mobile width',await page.evaluate(()=>document.documentElement.scrollWidth))
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1})
