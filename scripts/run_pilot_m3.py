"""Protocol v1.1: pilot only, seed 42, fold 0; no Test images."""
import argparse, csv, hashlib, json, time, traceback, platform
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import joblib

SEED = 42
LABELS = ['Black rot', 'Esca', 'Healthy', 'Leaf blight']

def load_image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((128,128), Image.Resampling.BILINEAR))

def features(img):
    # HSV: 3 x (16 histogram bins + mean + std)
    hsv = rgb2hsv(img)
    result = []
    for channel in hsv.transpose(2,0,1):
        hist = np.histogram(channel, bins=16, range=(0,1))[0]
        result.extend(hist / hist.sum()); result.extend([channel.mean(), channel.std()])
    gray = np.rint(rgb2gray(img)*255).astype(np.uint8)
    glcm = graycomatrix(gray//8, [1,2], [0,np.pi/4,np.pi/2,3*np.pi/4], levels=32, symmetric=True, normed=True)
    for prop in ['contrast','dissimilarity','homogeneity','energy','correlation']:
        result.extend(graycoprops(glcm,prop).ravel())
    for p,r in [(8,1),(16,2)]:
        lbp = local_binary_pattern(gray,p,r,'uniform')
        hist = np.bincount(lbp.astype(int).ravel(), minlength=p+2)
        result.extend(hist/hist.sum())
    arr = np.asarray(result,dtype=np.float32)
    assert arr.shape == (122,) and np.isfinite(arr).all()
    return arr

def build_cnn(tf, name, lr):
    # Cả hai nhận RGB 0..255; chuẩn hóa ngay trong mô hình.
    k = tf.keras
    inp = k.Input((128,128,3))
    if name == 'M2':
        x = k.layers.Rescaling(1/255)(inp)
        for i,n in enumerate([32,64,128]):
            x = k.layers.Conv2D(n,3,padding='same',activation='relu',kernel_initializer='he_normal',name=f'conv{i+1}')(x)
            last = x
            x = k.layers.MaxPooling2D()(x)
        backbone = None
    else:
        backbone = k.applications.MobileNetV2(input_shape=(128,128,3),include_top=False,weights='imagenet')
        backbone.trainable = False
        x = backbone(k.layers.Rescaling(1/127.5,offset=-1)(inp),training=False)
        last = x
    x = k.layers.GlobalAveragePooling2D()(x)
    x = k.layers.Dropout(.3)(x)
    out = k.layers.Dense(4,activation='softmax')(x)
    model = k.Model(inp,out)
    model.compile(optimizer=k.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    # Grad-CAM: M3 uses final backbone activation (output of final conv block).
    cam_model = k.Model(inp,[last,out])
    return model,cam_model

def gradcam(tf, cam_model, img):
    with tf.GradientTape() as tape:
        # Watch input so frozen backbone operations are recorded as well.
        x = tf.convert_to_tensor(img[None],dtype=tf.float32); tape.watch(x)
        maps, pred = cam_model(x,training=False)
        cls = int(tf.argmax(pred[0])); score = pred[:,cls]
    grad = tape.gradient(score,maps)
    if grad is None: raise RuntimeError('Grad-CAM gradient missing')
    heat = tf.nn.relu(tf.reduce_sum(maps[0]*tf.reduce_mean(grad[0],axis=(0,1)),axis=-1))
    heat = (heat/(tf.reduce_max(heat)+1e-8)).numpy()
    assert np.isfinite(heat).all()
    return heat

def load_rows(manifest, go):
    assert json.loads(go.read_text())['decision']=='GO', 'TASK-04 not GO'
    checks = dict((line.split()[1].lstrip('*'),line.split()[0]) for line in (manifest.parent/'checksums.sha256').read_text().splitlines() if line.strip())
    expected = checks.get(manifest.name) or checks.get('manifests/'+manifest.name)
    assert expected and hashlib.sha256(manifest.read_bytes()).hexdigest()==expected, 'Manifest checksum mismatch'
    with manifest.open(newline='',encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['seed']=='42' and r['fold']=='0' and r['split'] in ('train','validation')]
    train = [r for r in rows if r['split']=='train']; val = [r for r in rows if r['split']=='validation']
    assert len(train)==2599 and len(val)==651
    for key in ['image_id','group_id','sha256']:
        assert not ({r[key] for r in train}&{r[key] for r in val}), key+' leakage'
    for part in [train,val]:
        assert len({r['image_id'] for r in part})==len(part)
        assert set(r['label'] for r in part)==set(LABELS)
    return train,val

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--manifest',type=Path,required=True); parser.add_argument('--config',type=Path,required=True); parser.add_argument('--out-dir',type=Path,required=True); parser.add_argument('--go',type=Path,default=Path('results/go_no_go.json')); args=parser.parse_args()
    out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    if (out/'pilot_log.json').exists(): raise RuntimeError('Use a fresh output directory to preserve previous runs')
    cfg=json.loads(args.config.read_text()); assert cfg['protocol']=='1.1' and cfg['C01']=={'svm_C':1,'lr':0.001,'epochs':15,'batch_size':32,'patience':5}
    log={'protocol':'1.1','seed':42,'fold':0,'development_only':True,'official_result':False,'status':'RUNNING','scope':'M3_ONLY','models':[],'platform':platform.platform()}
    def save(): (out/'pilot_log.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    save()
    try:
        import tensorflow as tf
        import shap, sklearn, skimage
        tf.keras.utils.set_random_seed(SEED)
        log['versions']={'tensorflow':tf.__version__,'shap':shap.__version__,'sklearn':sklearn.__version__,'skimage':skimage.__version__,'numpy':np.__version__}
        log['gpu']=[str(x) for x in tf.config.list_physical_devices('GPU')]
        train,val=load_rows(args.manifest,args.go)
        yt=np.array([LABELS.index(r['label']) for r in train]); yv=np.array([LABELS.index(r['label']) for r in val])
        # Chọn mẫu trước khi dự đoán, không mở holdout/Test.
        rng=np.random.default_rng(SEED)
        selected=[]
        for c in range(4):
            ids=sorted(np.flatnonzero(yv==c),key=lambda i:val[i]['image_id']); selected.extend(rng.choice(ids,3,replace=False).tolist())
        bg=rng.choice(sorted(range(len(train)),key=lambda i:train[i]['image_id']),30,replace=False)
        log['xai_ids']=[val[i]['image_id'] for i in selected]; log['shap_background_ids']=[train[i]['image_id'] for i in bg]; log['labels']=LABELS
        save()
        t=time.perf_counter(); xt=np.stack([load_image(r['path']) for r in train]); xv=np.stack([load_image(r['path']) for r in val]); log['image_load_seconds']=time.perf_counter()-t; save()
        for name in ['M3']:
            rec={'model':name,'status':'RUNNING'}; log['models'].append(rec); save(); print('Running',name,flush=True)
            try:
                tf.keras.utils.set_random_seed(SEED)
                if name=='M0':
                    t=time.perf_counter(); model=DummyClassifier(strategy='uniform',random_state=SEED).fit(np.zeros((len(yt),1)),yt); rec['fit_seconds']=time.perf_counter()-t
                    pred=model.predict(np.zeros((len(yv),1))); path=out/'M0.joblib'; joblib.dump(model,path)
                    def infer(p): return model.predict(np.zeros((1,1)))
                elif name=='M1':
                    t=time.perf_counter(); ft=np.stack([features(im) for im in xt]); rec['train_feature_seconds']=time.perf_counter()-t
                    t=time.perf_counter(); fv=np.stack([features(im) for im in xv]); rec['validation_feature_seconds']=time.perf_counter()-t
                    model=make_pipeline(StandardScaler(),SVC(C=1,gamma='scale',class_weight='balanced',decision_function_shape='ovr'))
                    t=time.perf_counter(); model.fit(ft,yt); rec['fit_seconds']=time.perf_counter()-t
                    pred=model.predict(fv); scores=model.decision_function(fv); assert scores.shape==(len(yv),4) and np.isfinite(scores).all()
                    path=out/'M1.joblib'; joblib.dump(model,path)
                    def infer(p): return model.predict(features(load_image(p))[None])
                    t=time.perf_counter(); explainer=shap.KernelExplainer(model.decision_function,ft[bg]); values=explainer.shap_values(fv[selected],nsamples=256,l1_reg='num_features(10)')
                    a=np.asarray(values); a=np.moveaxis(a,0,-1) if isinstance(values,list) else a
                    assert a.shape==(12,122,4) and np.isfinite(a).all()
                    np.save(out/'M1_shap.npy',a); rec['xai_seconds']=time.perf_counter()-t
                    rec['shap_group_mean_abs']={k:float(np.abs(a[:,s:e,:]).mean()) for k,s,e in [('HSV',0,54),('GLCM',54,94),('LBP',94,122)]}
                else:
                    tf.keras.backend.clear_session(); print('Building MobileNetV2 / loading ImageNet weights',flush=True); t=time.perf_counter(); model,cam=build_cnn(tf,name,.001); rec['build_seconds']=time.perf_counter()-t; print('Model built; training starts',flush=True)
                    rec['parameters']=model.count_params(); expected=93764 if name=='M2' else 2263108; assert rec['parameters']==expected
                    weights={i:len(yt)/(4*np.sum(yt==i)) for i in range(4)}
                    class Timer(tf.keras.callbacks.Callback):
                        def on_epoch_begin(self,epoch,logs=None): self.start=time.perf_counter()
                        def on_epoch_end(self,epoch,logs=None): rec.setdefault('epoch_seconds',[]).append(time.perf_counter()-self.start); save()
                    path=out/(name+'.keras'); callbacks=[Timer(),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True),tf.keras.callbacks.ModelCheckpoint(str(path),monitor='val_loss',save_best_only=True)]
                    t=time.perf_counter(); history=model.fit(xt,yt,validation_data=(xv,yv),batch_size=32,epochs=15,class_weight=weights,callbacks=callbacks,verbose=2); rec['fit_seconds']=time.perf_counter()-t
                    rec['epochs']=len(history.history['loss']); rec['best_epoch']=int(np.argmin(history.history['val_loss']))+1
                    (out/(name+'_history.json')).write_text(json.dumps(history.history,indent=2)); model.save(path)
                    probs=model.predict(xv,batch_size=32,verbose=0); assert probs.shape==(len(yv),4) and np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5); pred=probs.argmax(1)
                    def infer(p): return model(load_image(p)[None],training=False).numpy()
                    print('Computing Grad-CAM',flush=True); t=time.perf_counter(); heat=np.stack([gradcam(tf,cam,xv[i]) for i in selected]); np.save(out/(name+'_gradcam.npy'),heat); rec['xai_seconds']=time.perf_counter()-t
                pr,re,f1,_=precision_recall_fscore_support(yv,pred,average='macro',zero_division=0)
                rec.update(accuracy=float(accuracy_score(yv,pred)),macro_precision=float(pr),macro_recall=float(re),validation_macro_f1=float(f1),confusion_matrix=confusion_matrix(yv,pred,labels=range(4)).tolist(),model_bytes=path.stat().st_size)
                np.savez(out/(name+'_validation.npz'),image_id=[r['image_id'] for r in val],y_true=yv,y_pred=pred)
                print('Measuring inference latency',flush=True)
                for r in val[:20]: infer(r['path'])
                times=[]
                for r in val:
                    t=time.perf_counter(); infer(r['path']); times.append((time.perf_counter()-t)*1000)
                rec['latency_ms']={'median':float(np.median(times)),'p95':float(np.percentile(times,95)),'mean':float(np.mean(times)),'n':len(times)}; rec['status']='PASS'
            except Exception:
                rec['status']='ERROR'; rec['error']=traceback.format_exc(); print(rec['error'],flush=True)
            save()
        log['status']='M3_ONLY_COMPLETE' if all(r['status']=='PASS' for r in log['models']) else 'COMPLETED_WITH_ERRORS'
    except Exception:
        log['status']='ERROR'; log['error']=traceback.format_exc(); save(); raise
    save(); print(json.dumps(log,indent=2))
    if log['status'] != 'M3_ONLY_COMPLETE': raise SystemExit(1)

if __name__=='__main__': main()
