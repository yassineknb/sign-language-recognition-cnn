"""Adaptation du CNN RGB sur les prises personnelles, sans modifier le modèle source."""
import os,sys,zipfile,json
from pathlib import Path
os.environ['TF_NUM_INTRAOP_THREADS']='4'
os.environ['TF_NUM_INTEROP_THREADS']='1'
import cv2,numpy as np
from tensorflow import keras
root=Path(__file__).resolve().parent
folder=root/'models'
classes=np.load(folder/'classes.npy',allow_pickle=False)
keras.utils.set_random_seed(37)
rng=np.random.default_rng(37)
train,val,test=[],[],[]
with zipfile.ZipFile(sys.argv[1]) as z:
    for k,c in enumerate(classes):
        names=sorted(n for n in z.namelist() if Path(n).parent.name==c and n.endswith('.png'))
        if not names and c=='nothing':continue
        assert len(names)>=20,c
        for j,n in enumerate(names):
            im=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
            assert im is not None and im.shape==(64,64,3),n
            item=(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),k)
            pos=j/len(names)
            if pos<.68:train.append(item)
            elif .70<=pos<.80:val.append(item)
            elif pos>=.82:test.append(item)
print('train val test',len(train),len(val),len(test),flush=True)
def background():
    color=rng.uniform(40,225,(1,1,3))
    grid=rng.normal(0,20,(4,4,1))+color
    return np.clip(cv2.resize(grid,(64,64))+rng.normal(0,4,(64,64,1)),0,255).astype('uint8')

def variant(img):
    # Varier l'arrière-plan clair de collecte sans recolorer les doigts.
    x=img.astype('float32')
    if rng.random()<.65:
        mask=np.clip((x.min(2)-130)/55,0,1)*np.clip((45-np.ptp(x,axis=2))/24,0,1)
        alpha=cv2.GaussianBlur(mask,(5,5),1)[:,:,None]
        x=x*(1-alpha)+background()*alpha
    m=cv2.getRotationMatrix2D((31.5,31.5),rng.uniform(-12,12),rng.uniform(.72,1.12))
    m[:,2]+=rng.uniform(-6,6,2)
    x=cv2.warpAffine(x,m,(64,64),borderMode=cv2.BORDER_REPLICATE)
    x=x*rng.uniform(.65,1.22)+rng.uniform(-24,24,(1,1,3))
    return np.clip(x,0,255).astype('uint8')

model=keras.models.load_model(folder/'modele_final_perso3.keras',compile=False)
flat=next(l for l in model.layers if isinstance(l,keras.layers.Flatten))
extract=keras.Model(model.inputs,flat.output)
head=keras.Sequential([keras.Input((int(flat.output.shape[-1]),)),*model.layers[-3:]])
def features(data,aug=False):
    x=np.stack([variant(a) if aug else a for a,k in data])
    return extract.predict(x,batch_size=48,verbose=0),np.array([k for a,k in data])
def join(pairs):
    return tuple(np.concatenate(xs) for xs in zip(*pairs))
nothing=int(np.where(classes=='nothing')[0][0])
def blanks(n):return features([(background(),nothing) for _ in range(n)])
valid=join([features(val),features(val,True),features(val,True),blanks(40)])
tests={'original':features(test),'variations':features(test,True),'synthetic_empty':blanks(100)}
def measure():
    report={}
    for name,(x,y) in tests.items():
        preds=head.predict(x,verbose=0).argmax(1)
        report[name]={str(c):[int(((preds==y)&(y==k)).sum()),int((y==k).sum())] for k,c in enumerate(classes) if np.any(y==k)}
        print(name,int((preds==y).sum()),len(y),flush=True)
    return report
print('before')
before=measure()
parts=[features(train)]
for i in range(3):
    print('Augmentation',i+1,flush=True)
    parts.append(features(train,True))
parts.append(blanks(360))
x,y=join(parts)
head.compile(keras.optimizers.Adam(.00025),'sparse_categorical_crossentropy',metrics=['accuracy'])
records=[]
best=(-1,-1e10)
for epoch in range(10):
    rec={k:float(v[0]) for k,v in head.fit(x,y,batch_size=96,epochs=1,validation_data=valid,verbose=0).history.items()}
    records.append(rec)
    print(epoch+1,rec,flush=True)
    metric=(rec['val_accuracy'],-rec['val_loss'])
    if metric>best:
        best=metric
        weights=head.get_weights()
        chosen=epoch+1
head.set_weights(weights)
print('after',chosen)
after=measure()
target=folder/'asl_personnel_rgb.keras'
model.save(target)
reload=keras.models.load_model(target,compile=False)
sample=np.stack([a for a,k in test[::20]])
np.testing.assert_allclose(reload(sample,training=False).numpy(),head(tests['original'][0][::20],training=False).numpy(),atol=1e-4)
(root/'evaluation_rgb.json').write_text(json.dumps(dict(train=len(train),validation=len(val),test=len(test),epoch=chosen,history=records,before=before,after=after),indent=2))
print('Reload OK')
