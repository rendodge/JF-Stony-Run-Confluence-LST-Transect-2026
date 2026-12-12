// Run in a browser console (CORS allowed from arcgis.com pages). Computes per-stop land-cover pixel counts
// from the Chesapeake Bay Program 1 m LULC 2021/22 (T3, 2024 edition) ImageServer via computeHistograms.
// S = [stop, x, y] in ESRI:102039 (USA Contiguous Albers, USGS); see data/derived/stops_air_vs_thermal_20260701.csv.
const base='https://cicgis.org/arcgis/rest/services/Imagery/CBW_LULC_T3_2024_Edition_2/ImageServer/computeHistograms';
const R=[10,25,50,100];
function circ(x,y,r){const p=[];for(let i=0;i<=64;i++){const a=2*Math.PI*i/64;p.push([x+r*Math.cos(a),y+r*Math.sin(a)]);}return {rings:[p],spatialReference:{wkid:102039}};}
async function run(S){const out=[];for(const [s,x,y] of S){for(const r of R){
  const body=new URLSearchParams({geometry:JSON.stringify(circ(x,y,r)),geometryType:'esriGeometryPolygon',pixelSize:JSON.stringify({x:1,y:1,spatialReference:{wkid:102039}}),f:'json'});
  const h=(await fetch(base,{method:'POST',body}).then(q=>q.json())).histograms[0];
  const nz={}; h.counts.forEach((c,i)=>{if(c>0)nz[Math.round(h.min+i*(h.max-h.min)/h.size)]=c;}); out.push([s,r,nz]);}}
  return out;}
// Grouping: water 10-14; impervious 20,21,22,32 (bldg = 21,24); canopy 23,24,25,26,40,41,53,54; everything else = low veg / other pervious.
