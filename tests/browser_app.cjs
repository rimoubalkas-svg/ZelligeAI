// Contrôle local facultatif avec Edge et Node 24, sans bibliothèque externe.
const fs=require('fs'),path=require('path'),{spawn}=require('child_process');
const tmp=path.resolve('.cache'), wait=ms=>new Promise(r=>setTimeout(r,ms));
const browser=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
 ['--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--disable-sync','--remote-debugging-pipe','--user-data-dir='+path.join(tmp,'edge-zellige'),'about:blank'],
 {stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
let buf='',id=0,sessionId;const pending=new Map();
browser.stdio[4].setEncoding('utf8').on('data',s=>{
 const parts=(buf+s).split('\0');buf=parts.pop();
 for(const part of parts){let m=JSON.parse(part);if(pending.has(m.id)){pending.get(m.id)(m);pending.delete(m.id)}}
});
function cmd(method,params={},sess=sessionId){
 return new Promise((resolve,reject)=>{pending.set(++id,m=>m.error?reject(Error(m.error.message)):resolve(m.result));
 browser.stdio[3].write(JSON.stringify({id,method,params,sessionId:sess})+'\0')})
}
async function js(expression){return (await cmd('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})).result.value}
async function shot(n){
 let r=await cmd('Page.captureScreenshot',{format:'jpeg',quality:84});
 fs.writeFileSync(path.join(tmp,'ui'+n+'.jpg'),Buffer.from(r.data,'base64'));
 console.log(n,await js('document.body.innerText.slice(0,210)'))
}
async function click(label){
 if(!await js(`(()=>{const b=[...document.querySelectorAll('button')].find(b=>b.innerText.includes(${JSON.stringify(label)}));if(!b)return false;b.click();return true})()`))throw Error(label);
 await wait(1900)
}
(async()=>{
 const {targetId}=await cmd('Target.createTarget',{url:'about:blank'});
 sessionId=(await cmd('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 await cmd('Emulation.setDeviceMetricsOverride',{width:1320,height:900,deviceScaleFactor:1,mobile:false});
 await cmd('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:path.join(tmp,'ui-downloads')},undefined).catch(()=>{});
 await cmd('Page.navigate',{url:'http://127.0.0.1:'+(process.argv[2]||8503)});
 await wait(4500);await shot(0);
 for(const [i,label] of ['Découvrir le générateur','Comparaison avant/après','Expérimentations','Dataset'].entries()){
   await click(label);
   if(i===0){
     await js("document.querySelector('details summary')?.click()");
     await wait(900);
     await click('Télécharger les paramètres')
   }
   if(i===2)await wait(6500);
   if(i===3)await wait(3500);
   await shot(i+1);
   if(i===1)await click('Télécharger en PNG')
 }
 await click('Accueil');
 await cmd('Emulation.setDeviceMetricsOverride',{width:395,height:820,deviceScaleFactor:1,mobile:true});
 await wait(1200);await shot('mobile');
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>cmd('Browser.close',{},undefined).catch(()=>browser.kill()));
setTimeout(()=>browser.kill(),55000).unref()
