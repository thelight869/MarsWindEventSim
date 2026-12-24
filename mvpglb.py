from mvp01 import *
import struct
tex=asf(srgb_to_linear(np.asarray(Image.open('assets/mvp_scan_boulder/rock_dark_diffuse.jpg').convert('RGB'))))
lib.init(ptr(tex),tex.shape[1],tex.shape[0]);terrain();lib.commit();scree();scan()
doc=dict(asset=dict(version='2.0',generator='MarsWindEventSim fixed camera MVP 01',copyright='Main rock: Rico Cilliers / Poly Haven, boulder_01 CC0'),scenes=[dict(nodes=[0,1,2,3])],scene=0,nodes=[],meshes=[],materials=[],accessors=[],bufferViews=[],buffers=[],images=[],textures=[])
data=bytearray()
def store(b):
 view=dict(buffer=0,byteOffset=len(data),byteLength=len(b))
 data.extend(b);data.extend(bytes((-len(b))%4))
 doc['bufferViews'].append(view)
 return len(doc['bufferViews'])-1
def acc(a,pos=False):
 a=np.ascontiguousarray(a)
 obj=dict(bufferView=store(a.tobytes()),componentType={'f':5126,'I':5125,'B':5121}[a.dtype.char],count=len(a),type='SCALAR' if a.ndim==1 else 'VEC'+str(a.shape[1]))
 if a.dtype.char=='B':obj.update(normalized=True)
 if pos:obj.update(min=a.min(0).tolist(),max=a.max(0).tolist())
 doc['accessors'].append(obj)
 return len(doc['accessors'])-1
def axis(v):return asf(np.column_stack([v[:,0],v[:,2],-v[:,1]]))
for i,(p,f,a,n) in enumerate(keep):
 name=['Regolith and ridge','Basalt gravel','Boulder 01'][i]
 assert f.max()<len(p) and np.isfinite(p).all()
 attributes=dict(POSITION=acc(axis(p),True))
 if n is not None:attributes['NORMAL']=acc(axis(n))
 mat=dict(roughnessFactor=.95,metallicFactor=0.)
 if i==2:
    attributes['TEXCOORD_0']=acc(asf(np.c_[a[:,0],1-a[:,1]]))
    doc['images'].append(dict(bufferView=store(Path('assets/mvp_scan_boulder/rock_dark_diffuse.jpg').read_bytes()),mimeType='image/jpeg'))
    doc['textures'].append(dict(source=0));mat['baseColorTexture']={'index':0}
 else:
    if i==0:
        patch=np.empty(len(p),'f');lib.patches(ptr(p),ptr(patch),len(p))
        a=np.array([.258,.118,.067])+np.clip(.55-.42*patch,0,1)[:,None]*[.221,.127,.061]
    attributes['COLOR_0']=acc(np.c_[np.clip(255*a,0,255),np.full(len(a),255)].astype('u1'))
 doc['materials'].append(dict(name=name,doubleSided=True,pbrMetallicRoughness=mat))
 doc['meshes'].append(dict(name=name,primitives=[dict(attributes=attributes,indices=acc(f.ravel()),material=i)]))
 doc['nodes'].append(dict(name=name,mesh=i))
pose=np.eye(4);pose[:3,:3]=axis(cam[1:]).T;pose[:3,2]*=-1;pose[:3,3]=axis(cam[:1])[0]
assert np.isclose(np.linalg.det(pose),1)
doc['cameras']=[dict(name='Lab 88 degrees horizontal',type='perspective',perspective=dict(aspectRatio=16/9,yfov=2*np.arctan(np.tan(np.deg2rad(44))*9/16),znear=.01,zfar=4000))]
doc['nodes'].append(dict(camera=0,name='Fixed view',matrix=pose.T.ravel().tolist()))
doc['buffers']=[dict(byteLength=len(data))]
js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
dest=Path('../../outputs/Mars-MVP-01.glb')
with dest.open('wb') as f:
 f.write(struct.pack('<4sIIII',b'glTF',2,28+len(js)+len(data),len(js),0x4e4f534a));f.write(js)
 f.write(struct.pack('<II',len(data),0x004e4942));f.write(data)
with dest.open('rb') as f:
 magic,ver,size,l,typ=struct.unpack('<4sIIII',f.read(20));assert size==dest.stat().st_size
 d=json.loads(f.read(l));assert d['buffers'][0]['byteLength']==len(data)
 assert all(b['byteOffset']+b['byteLength']<=len(data) and b['byteOffset']%4==0 for b in d['bufferViews'])
 print('glb OK',size)
