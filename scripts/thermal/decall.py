import sys, glob, os, json, subprocess
sys.path.insert(0,"/tmp/gh/thermal_parser")
import numpy as np, thermal_parser.thermal as T
orig=T.get_default_filepaths
T.get_default_filepaths=lambda: [f.replace('dji_thermal_sdk_v1.7_20241205','dji_thermal_sdk_v1.4_20220929') for f in orig()[:3]]+[orig()[3]]
t=T.Thermal(dtype=np.float32)
out={}
for f in sorted(glob.glob(sys.argv[1]+'/*.JPG')):
    a=t.parse_dirp2(f,object_distance=25.0,relative_humidity=50.0,emissivity=0.95,reflected_apparent_temperature=36.0)
    b=t.parse_dirp2(f)  # SDK defaults, for comparison
    m=json.loads(subprocess.run(['exiftool','-j','-n','-GPSLatitude','-GPSLongitude','-RelativeAltitude','-AbsoluteAltitude','-GimbalYawDegree','-GimbalPitchDegree','-FlightYawDegree','-DateTimeOriginal',f],capture_output=True,text=True).stdout)[0]
    k=os.path.basename(f).split('_T')[0]
    np.save(f'/tmp/work/{k}.npy',a)
    m['tmin'],m['tmed'],m['tmax']=[round(float(x),1) for x in (a.min(),np.median(a),a.max())]
    m['tmed_default']=round(float(np.median(b)),1)
    out[k]=m; print(k,m['DateTimeOriginal'],m['RelativeAltitude'],m['GimbalYawDegree'],m['GimbalPitchDegree'],m['tmin'],m['tmed'],m['tmax'],'default med',m['tmed_default'])
json.dump(out,open('/tmp/work/meta.json','w'),indent=1)
