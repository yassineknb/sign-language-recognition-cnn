import sys, zipfile, json
from commun import *
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
train, test = [], []
with zipfile.ZipFile(sys.argv[1]) as z:
    for i,c in enumerate(LETTERS):
        files = sorted(n for n in z.namelist() if n.endswith('.png') and Path(n).parent.name==c)
        if len(files)<20:
            raise ValueError('Images insuffisantes pour '+c)
        for j,n in enumerate(files):
            img = cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
            if img is None or img.shape!=(64,64,3):
                raise ValueError(n)
            if j<int(.75*len(files)):
                train.append((img,i))
            elif j>=int(.8*len(files)):
                test.append((img,i))
print('train/test',len(train),len(test))
def augment(img):
    m = cv2.getRotationMatrix2D((31.5,31.5),rng.uniform(-9,9),rng.uniform(.84,1.12))
    m[:,2] += rng.uniform(-5,5,2)
    a = cv2.warpAffine(img,m,(64,64),borderMode=cv2.BORDER_REPLICATE)
    if rng.random()<.25:
        a = cv2.GaussianBlur(a,(5,5),1)
    x = prepare(a)
    x[:,:,1] *= rng.choice([0.,.6,1.,1.,1.])
    return x

model = keras.Sequential([L.Input((40,40,2))])
for filters in (16,32,64):
    model.add(L.Conv2D(filters,3,padding='same',use_bias=False))
    model.add(L.BatchNormalization(momentum=.85))
    model.add(L.Activation('relu'))
    model.add(L.MaxPooling2D())
model.add(L.Flatten())
model.add(L.Dense(96,activation='relu'))
model.add(L.Dropout(.3))
model.add(L.Dense(26,activation='softmax'))
model.compile(keras.optimizers.Adam(.002),'sparse_categorical_crossentropy',metrics=['accuracy'])
y = np.array([i for _,i in train])
for epoch in range(20):
    if epoch==14:
        model.optimizer.learning_rate.assign(.0005)
    x = np.stack([augment(a) for a,_ in train])
    hist = model.fit(x,y,batch_size=64,verbose=0)
    print(epoch+1,hist.history['accuracy'][0])
MODEL.parent.mkdir(exist_ok=True)
model.save(MODEL)
truth = np.array([i for _,i in test])
report = dict(classes=LETTERS,train=len(train),test=len(test))
for key,fn in [('original',prepare),('augmented',augment)]:
    scores = model.predict(np.stack([fn(a) for a,_ in test]),verbose=0)
    pred = scores.argmax(1)
    cm = tf.math.confusion_matrix(truth,pred,num_classes=26).numpy()
    report[key] = dict(correct=int((truth==pred).sum()),matrix=cm.tolist())
    print(key,report[key]['correct'],[(LETTERS[i],LETTERS[j],int(cm[i,j])) for i,j in zip(*np.nonzero(cm)) if i!=j])
(ROOT/'evaluation.json').write_text(json.dumps(report,indent=1))
