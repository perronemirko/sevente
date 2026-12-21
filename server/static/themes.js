/* themes.js: temi e palette dei log, condivisi da chat, dashboard e log.
   Le scelte stanno in localStorage ("q4theme") e si propagano da sole alle altre pagine e schede aperte.
   "Predefinito" non applica nulla: resta il tema scuro/chiaro automatico di ogni pagina. */
(()=>{
"use strict";
const K="q4theme";
// id, nome, gruppo, modo, sfondo, pannello, rilievo, testo, testo attenuato, linee, accento, secondo accento, avviso, errore, testo sull'accento
const T=[["carta", "Carta", "Chiari", "light", "#F5F0E6", "#FFFDF8", "#EDE6D6", "#2B2620", "#6B604F", "#DED5C2", "#A8480F", "#1F6A8C", "#8A5A00", "#B3261E", "#FFFFFF"], ["menta", "Menta", "Chiari", "light", "#EEF7F3", "#FFFFFF", "#E1F0E9", "#15302A", "#4C6D63", "#CFE5DB", "#0B7A5A", "#1F6CAB", "#8A5A00", "#B3261E", "#FFFFFF"], ["lavanda", "Lavanda", "Chiari", "light", "#F4F1FA", "#FFFFFF", "#EAE5F5", "#231F33", "#625A7C", "#DDD6EE", "#5B3CB8", "#1F5FC0", "#8A5A00", "#B3203F", "#FFFFFF"], ["cielo", "Cielo", "Chiari", "light", "#EAF3FB", "#FFFFFF", "#DDEAF6", "#0F2538", "#486683", "#C9DCEE", "#0F5DB8", "#0A7478", "#8A5A00", "#B3261E", "#FFFFFF"], ["rosa", "Rosa", "Chiari", "light", "#FBF1F1", "#FFFFFF", "#F5E3E3", "#331F22", "#745459", "#EBD3D5", "#A8245F", "#2F5FA8", "#8A5A00", "#B3261E", "#FFFFFF"], ["carbone", "Carbone", "Scuri", "dark", "#121212", "#1C1C1E", "#26262A", "#EDEDED", "#A0A0A8", "#2E2E33", "#FF9F43", "#6CB6FF", "#F6C445", "#FF6B6B", "#1A0F00"], ["oceano", "Oceano", "Scuri", "dark", "#07161E", "#0E2430", "#14313F", "#E3F2F7", "#86A9B9", "#1B3A4A", "#38BDF8", "#A78BFA", "#FBBF24", "#FB7185", "#031018"], ["foresta", "Foresta", "Scuri", "dark", "#0C1510", "#142019", "#1B2D23", "#E4F1E8", "#8AA796", "#223A2B", "#7BD88F", "#E3C567", "#F2B84B", "#FF7A70", "#04140A"], ["prugna", "Prugna", "Scuri", "dark", "#14101C", "#1D1729", "#271F38", "#EFE9FA", "#A296BE", "#32284A", "#C792FF", "#7DD3FC", "#F9C74F", "#FF6B81", "#170B26"], ["amoled", "AMOLED", "Scuri", "dark", "#000000", "#0B0B0B", "#161616", "#F2F2F2", "#929292", "#262626", "#A3E635", "#60A5FA", "#FACC15", "#F87171", "#0A1200"], ["cb-chiaro", "Daltonici chiaro", "Daltonici", "light", "#FAFAF7", "#FFFFFF", "#EEEEEA", "#111111", "#555555", "#D8D8D2", "#13245C", "#057468", "#6C690C", "#5A0712", "#FFFFFF"], ["cb-scuro", "Daltonici scuro", "Daltonici", "dark", "#0F1318", "#171C23", "#212832", "#F0F0F0", "#A0A8B3", "#2A323D", "#6580F6", "#3EF5F2", "#ECDE15", "#F1484E", "#001522"]];
// id, nome, sfondo, testo, attenuato, data e ora, tag, tag [app], chiave, numero, stringa, percorso, avviso, errore
const P=[["monokai", "Monokai", "#272822", "#F8F8F2", "#75715E", "#75715E", "#66D9EF", "#A6E22E", "#FD971F", "#AE81FF", "#E6DB74", "#A1EFE4", "#FD971F", "#F92672"], ["tango", "Tango", "#2E3436", "#D3D7CF", "#888A85", "#888A85", "#729FCF", "#8AE234", "#AD7FA8", "#FCE94F", "#E9B96E", "#34E2E2", "#F57900", "#EF2929"], ["solarized-dark", "Solarized scuro", "#002B36", "#839496", "#6B8890", "#6B8890", "#268BD2", "#859900", "#B58900", "#D33682", "#2AA198", "#6C71C4", "#CB4B16", "#DC322F"], ["solarized-light", "Solarized chiaro", "#FDF6E3", "#586E75", "#7F8F90", "#7F8F90", "#268BD2", "#6F7F00", "#9A7300", "#C02C74", "#1F8A83", "#5B60B0", "#CB4B16", "#DC322F"], ["dracula", "Dracula", "#282A36", "#F8F8F2", "#6272A4", "#6272A4", "#8BE9FD", "#50FA7B", "#FF79C6", "#BD93F9", "#F1FA8C", "#FFB86C", "#FFB86C", "#FF5555"], ["nord", "Nord", "#2E3440", "#D8DEE9", "#616E88", "#7B88A1", "#81A1C1", "#A3BE8C", "#88C0D0", "#B48EAD", "#EBCB8B", "#8FBCBB", "#D08770", "#BF616A"], ["gruvbox", "Gruvbox", "#282828", "#EBDBB2", "#928374", "#928374", "#83A598", "#B8BB26", "#FE8019", "#D3869B", "#FABD2F", "#8EC07C", "#FE8019", "#FB4934"], ["one-dark", "One Dark", "#282C34", "#ABB2BF", "#5C6370", "#7F848E", "#61AFEF", "#98C379", "#C678DD", "#D19A66", "#E5C07B", "#56B6C2", "#D19A66", "#E06C75"], ["tomorrow-night", "Tomorrow Night", "#1D1F21", "#C5C8C6", "#969896", "#969896", "#81A2BE", "#B5BD68", "#B294BB", "#DE935F", "#F0C674", "#8ABEB7", "#DE935F", "#CC6666"], ["colorize", "Colorize", "#0B0B0F", "#E8E8F0", "#5A5A6E", "#8080A8", "#00E5FF", "#00FF9C", "#FF4DFF", "#FFD400", "#FF9E00", "#6EA8FF", "#FFB300", "#FF3860"]];
const R=document.documentElement;
const VARS=["--bg","--panel","--raise","--ink","--dim","--line","--acc","--acc2","--acc-ink","--a","--b","--w","--h","--err","--user","--code"];
const LV=["--lg-bg","--lg-fg","--lg-dim","--lg-ts","--lg-tag","--lg-app","--lg-key","--lg-num","--lg-str","--lg-path","--lg-warn","--lg-err"];
const read=()=>{try{return JSON.parse(localStorage.getItem(K))||{}}catch{return{}}};
const write=v=>{try{localStorage.setItem(K,JSON.stringify(v))}catch{}};
function apply(){
  const c=read(),s=R.style,t=T.find(x=>x[0]===c.theme),p=P.find(x=>x[0]===c.logpal);
  for(const v of VARS.concat(LV))s.removeProperty(v);
  if(t){
    const m={"--bg":t[4],"--panel":t[5],"--raise":t[6],"--ink":t[7],"--dim":t[8],"--line":t[9],"--acc":t[10],"--acc2":t[11],"--w":t[12],"--err":t[13],"--acc-ink":t[14]};
    for(const k in m)s.setProperty(k,m[k]);
    s.setProperty("--a",t[10]);s.setProperty("--b",t[11]);s.setProperty("--h",t[13]);
    s.setProperty("--user","color-mix(in oklab,"+t[11]+" 14%,"+t[5]+")");
    s.setProperty("--code","color-mix(in oklab,"+t[4]+" 55%,"+t[6]+")");
    s.colorScheme=t[3];R.dataset.theme=t[0];
  }else{s.removeProperty("color-scheme");delete R.dataset.theme}
  if(p)LV.forEach((v,i)=>s.setProperty(v,p[i+2]));
}
function sync(){
  const c=read();
  document.querySelectorAll("select[data-q4]").forEach(e=>{e.value=c[e.dataset.q4==="theme"?"theme":"logpal"]||""});
}
function fill(){
  const G=[["Chiari","Chiari"],["Scuri","Scuri"],["Daltonici","Per daltonici"]];
  document.querySelectorAll("select[data-q4=theme]").forEach(e=>{
    if(e.options.length)return;
    e.add(new Option("Predefinito (automatico)",""));
    for(const[g,l]of G){
      const o=document.createElement("optgroup");o.label=l;
      T.filter(t=>t[2]===g).forEach(t=>o.append(new Option(t[1],t[0])));
      e.append(o);
    }
  });
  document.querySelectorAll("select[data-q4=logpal]").forEach(e=>{
    if(e.options.length)return;
    e.add(new Option("Segui il tema",""));
    P.forEach(p=>e.add(new Option(p[1],p[0])));
  });
  sync();
}
document.addEventListener("change",e=>{
  const k=e.target.dataset&&e.target.dataset.q4;
  if(!k)return;
  const c=read();
  if(e.target.value)c[k==="theme"?"theme":"logpal"]=e.target.value;else delete c[k==="theme"?"theme":"logpal"];
  write(c);apply();sync();
});
addEventListener("storage",e=>{if(e.key===K){apply();sync()}});
document.addEventListener("DOMContentLoaded",fill);
apply();
window.Q4Theme={themes:T,palettes:P,apply,fill};
})();
