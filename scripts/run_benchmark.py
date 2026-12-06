"""Protocol Freeze v1.1. Run from repository root, with scripts/run_pilot.py.
All refits complete before any Test image is decoded. Resume via same --out-dir.
"""
import argparse, csv, hashlib, json, os, platform, sys, time, traceback, uuid
from pathlib import Path
from collections import Counter
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from run_pilot import LABELS, features, load_image, build_cnn

SEEDS = (42, 123, 2026)
MODELS = ('M0', 'M1', 'M2', 'M3')
CLASSES = np.arange(4)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(rows):
    return np.array([LABELS.index(r['label']) for r in rows])


def metrics(y, p):
    assert y.shape == p.shape and np.isin(p, CLASSES).all()
    pr, re, f1, _ = precision_recall_fscore_support(y, p, labels=CLASSES, average='macro', zero_division=0)
    _, _, each, _ = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return dict(accuracy=float(np.mean(y == p)), macro_precision=float(pr), macro_recall=float(re),
                macro_f1=float(f1), **{f'f1_{k}':float(v) for k,v in zip(LABELS,each)},
                confusion_matrix=json.dumps(confusion_matrix(y,p,labels=CLASSES).tolist()))


def macro_from_cm(cm):
    d = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1)+cm.sum(-2)
    return np.divide(2*d, den, out=np.zeros_like(d,dtype=float), where=den!=0).mean(-1)


def stats(y, groups, predictions):
    # One matrix per group: resampling keeps all images of each sampled group.
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max()+1)
    mats = {}
    for model, pred in predictions.items():
        a = np.zeros((n,4,4), dtype=np.int64)
        np.add.at(a,(g,y,pred),1); mats[model] = a
    rng = np.random.default_rng(2026)
    boot = {m:[] for m in predictions}; boot['M2-M1'] = []; missing=0
    for _ in range(2000):
        idx=rng.integers(n,size=n)
        cms={m:a[idx].sum(0) for m,a in mats.items()}
        if (cms['M1'].sum(1)==0).any():
            missing+=1; continue
        vals={m:float(macro_from_cm(cm)) for m,cm in cms.items()}
        for m,v in vals.items(): boot[m].append(v)
        boot['M2-M1'].append(vals['M2']-vals['M1'])
    obs={m:float(macro_from_cm(a.sum(0))) for m,a in mats.items()}
    obs['M2-M1']=obs['M2']-obs['M1']
    rng=np.random.default_rng(2026); exceed=0
    a,b=mats['M1'],mats['M2']
    for _ in range(5000):
        swap=rng.integers(2,size=n).astype(bool)
        ca=np.where(swap[:,None,None],b,a).sum(0)
        cb=np.where(swap[:,None,None],a,b).sum(0)
        exceed += float(macro_from_cm(cb)-macro_from_cm(ca)) >= obs['M2-M1']-1e-15
    rows=[]
    for m,v in obs.items():
        lo,hi=np.percentile(boot[m],[2.5,97.5])
        rows.append(dict(comparison=m,seed=42,estimate=v,ci_low=float(lo),ci_high=float(hi),
                         bootstrap_valid=2000-missing,bootstrap_missing_class=missing,groups=n,
                         p_one_sided=(1+exceed)/5001 if m=='M2-M1' else '',
                         practical_threshold=0.02 if m=='M2-M1' else ''))
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args(); out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    import tensorflow as tf
    import sklearn, skimage, PIL
    assert tf.config.list_physical_devices('GPU'), 'TensorFlow did not detect GPU'
    root=Path('manifests'); go=json.loads(Path('results/go_no_go.json').read_text())
    assert go['decision']=='GO' and go['validation']['status']=='PASS'
    cfg=json.loads(Path('configs/C01.json').read_text())
    assert cfg['protocol']=='1.1' and cfg['C01']=={'svm_C':1,'lr':0.001,'epochs':15,'batch_size':32,'patience':5}
    sums={line.split()[1].lstrip('*'):line.split()[0] for line in (root/'checksums.sha256').read_text().splitlines() if line.strip()}
    for name,h in sums.items():
        assert digest(root/name)==h, f'Checksum mismatch: {name}'
    environment=dict(protocol='1.1',manifest_checksums=sums,script=digest(Path(__file__)),pilot_script=digest(Path(__file__).with_name('run_pilot.py')),
                     tensorflow=tf.__version__,sklearn=sklearn.__version__,skimage=skimage.__version__,numpy=np.__version__,pillow=PIL.__version__,
                     platform=platform.platform(),gpu=[d.name for d in tf.config.list_physical_devices('GPU')],
                     gpu_details=[str(tf.config.experimental.get_device_details(d)) for d in tf.config.list_physical_devices('GPU')])
    meta=out/'environment.json'
    if meta.exists():
        assert json.loads(meta.read_text())==environment, 'Environment or source changed; use original environment or new output directory'
    else: write_json(meta,environment)
    hold=read_csv(root/'holdout.csv'); dev=[r for r in hold if r['split']=='development']; test=[r for r in hold if r['split']=='test']
    assert len(dev)==3250 and len(test)==812
    for key in ('image_id','group_id','sha256'):
        assert not ({r[key] for r in dev}&{r[key] for r in test})
    dev=sorted(dev,key=lambda r:r['image_id']); test=sorted(test,key=lambda r:r['image_id'])
    ids={r['image_id']:i for i,r in enumerate(dev)}; assert len(ids)==3250
    folds={}
    for seed in SEEDS:
        rows=read_csv(root/f'cv_seed_{seed}.csv'); coverage=[]
        for fold in range(5):
            a=[r for r in rows if r['seed']==str(seed) and r['fold']==str(fold) and r['split']=='train']
            b=[r for r in rows if r['seed']==str(seed) and r['fold']==str(fold) and r['split']=='validation']
            assert len(a)+len(b)==3250
            for key in ('image_id','group_id','sha256'):
                assert not ({r[key] for r in a}&{r[key] for r in b})
            for r in a+b:
                original=dev[ids[r['image_id']]]
                assert all(r[k]==original[k] for k in ('label','sha256','group_id','path'))
            ai=np.array([ids[r['image_id']] for r in a]); bi=np.array([ids[r['image_id']] for r in b]); assert len(set(ai)|set(bi))==3250
            coverage.extend(bi.tolist()); folds[seed,fold]=(ai,bi)
        assert Counter(coverage)==Counter(range(3250))
    print('GO: development manifests verified. Test images remain unopened.',flush=True)
    # Verify and decode Development only, cache raw features once.
    def decode(rows):
        for r in rows:
            assert digest(Path(r['path']))==r['sha256'], 'Image SHA mismatch: '+r['image_id']
        return np.stack([load_image(r['path']) for r in rows])
    t=time.perf_counter(); x=decode(dev); y=labels(dev)
    print('Development loaded:',round(time.perf_counter()-t,2),'s',flush=True)
    cache=out/'development_features.npy'; cache_meta=out/'feature_cache.json'
    if cache.exists() and cache_meta.exists():
        info=json.loads(cache_meta.read_text()); assert info['sha256']==digest(cache) and info['ids']==list(ids)
        f=np.load(cache,allow_pickle=False)
    else:
        t=time.perf_counter(); f=np.stack([features(im) for im in x]); np.save(cache,f)
        write_json(cache_meta,dict(seconds=time.perf_counter()-t,sha256=digest(cache),ids=list(ids)))
    assert f.shape==(3250,122) and np.isfinite(f).all()
    print('Raw feature cache ready',flush=True)
    runs=out/'runs'; runs.mkdir(exist_ok=True); failures=out/'failures'; failures.mkdir(exist_ok=True)
    def refresh():
        records=[json.loads(p.read_text()) for p in sorted(runs.glob('*/record.json'))]
        errors=[json.loads(p.read_text()) for p in sorted(failures.glob('*.json'))]
        write_csv(out/'benchmark.csv',records+errors)
        return records
    def run(model, c, seed, fold, epochs=None):
        phase='refit' if fold is None else 'cv'; tag=f'{model}_{c}_{seed}_{phase}_{fold}'
        d=runs/tag; d.mkdir(exist_ok=True); recfile=d/'record.json'
        path=d/('model.keras' if model in ('M2','M3') else 'model.joblib')
        if recfile.exists():
            rec=json.loads(recfile.read_text()); assert rec['status']=='PASS'
            if phase=='refit': assert path.exists() and digest(path)==rec['checkpoint_sha256']
            else: assert digest(d/'validation.npz')==rec['prediction_sha256']
            return rec
        rec=dict(run_id=tag,phase=phase,model=model,config=c,seed=seed,fold=fold,status='RUNNING')
        pending=d/'in_progress.json'
        if pending.exists():
            old=json.loads(pending.read_text()); old.update(status='INTERRUPTED',error='Previous attempt has no completed record')
            write_json(failures/(tag+'_'+uuid.uuid4().hex+'.json'),old)
        write_json(pending,rec)
        print('RUN',tag,flush=True)
        try:
            ai,bi=(np.arange(len(dev)),None) if fold is None else folds[seed,fold]
            yt=y[ai]; rec['train_n']=len(ai); rec['validation_n']=0 if bi is None else len(bi)
            tf.keras.utils.set_random_seed(seed)
            if model in ('M0','M1'):
                est=DummyClassifier(strategy='uniform',random_state=seed) if model=='M0' else make_pipeline(StandardScaler(),SVC(C=1 if c=='C01' else 10,gamma='scale',class_weight='balanced',decision_function_shape='ovr'))
                data=np.zeros((len(dev),1)) if model=='M0' else f
                t=time.perf_counter(); est.fit(data[ai],yt); rec['fit_seconds']=time.perf_counter()-t
                if bi is not None:
                    pred=est.predict(data[bi])
                    if model=='M1': assert np.isfinite(est.decision_function(data[bi])).all()
                if phase=='refit': joblib.dump(est,path)
            else:
                tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
                t=time.perf_counter(); est,_=build_cnn(tf,model,.001 if c=='C01' else .0005); rec['build_seconds']=time.perf_counter()-t
                rec['parameters']=est.count_params(); assert rec['parameters']==(93764 if model=='M2' else 2263108)
                weights={i:len(yt)/(4*np.sum(yt==i)) for i in range(4)}
                times=[]
                class Timer(tf.keras.callbacks.Callback):
                    def on_epoch_begin(self,epoch,logs=None): self.start=time.perf_counter()
                    def on_epoch_end(self,epoch,logs=None):
                        times.append(time.perf_counter()-self.start)
                        write_json(d/'epoch_progress.json',dict(epoch=epoch+1,seconds=times,logs={k:float(v) for k,v in logs.items()}))
                callbacks=[Timer()]; kwargs={}
                if bi is not None:
                    kwargs['validation_data']=(x[bi],y[bi]); callbacks.append(tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True))
                t=time.perf_counter(); hist=est.fit(x[ai],yt,batch_size=32,epochs=15 if bi is not None else epochs,class_weight=weights,callbacks=callbacks,verbose=2,**kwargs)
                rec['fit_seconds']=time.perf_counter()-t; rec['epochs']=len(hist.history['loss']); rec['epoch_seconds']=json.dumps(times)
                write_json(d/'history.json',hist.history)
                if bi is not None:
                    rec['best_epoch']=int(np.argmin(hist.history['val_loss']))+1
                    prob=est.predict(x[bi],batch_size=32,verbose=0); assert prob.shape==(len(bi),4) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
                    pred=prob.argmax(1)
                else: est.save(path)
            if bi is not None:
                rec.update(metrics(y[bi],pred)); np.savez(d/'validation.npz',image_id=np.array([dev[i]['image_id'] for i in bi]),y_true=y[bi],y_pred=pred)
                rec['prediction_sha256']=digest(d/'validation.npz')
            else: rec['checkpoint_sha256']=digest(path); rec['model_bytes']=path.stat().st_size
            rec['status']='PASS'; write_json(recfile,rec); pending.unlink(missing_ok=True); refresh(); print('PASS',tag,flush=True); return rec
        except BaseException:
            rec.update(status='ERROR',error=traceback.format_exc()); write_json(failures/(tag+'_'+uuid.uuid4().hex+'.json'),rec); pending.unlink(missing_ok=True); refresh(); raise
    selected={}; final={}; cv_summary=[]
    for model in MODELS:
        candidates=('C01',) if model=='M0' else ('C01','C02')
        scores=[]
        for c in candidates:
            records=[run(model,c,42,k) for k in range(5)]
            values=[r['macro_f1'] for r in records]
            scores.append((c,float(np.mean(values)),float(np.std(values,ddof=1)),float(np.mean([r['fit_seconds'] for r in records]))))
        c=sorted(scores,key=lambda a:(-a[1],a[2],a[3],a[0]))[0][0]
        records=[run(model,c,s,k) for s in SEEDS for k in range(5)]
        for s in SEEDS:
            values=[r['macro_f1'] for r in records if r['seed']==s]
            cv_summary.append(dict(model=model,config=c,seed=s,mean_macro_f1=float(np.mean(values)),sd_macro_f1=float(np.std(values,ddof=1))))
        epochs=int(np.median([r['best_epoch'] for r in records])) if model in ('M2','M3') else None
        selected[model]=dict(winner=c,candidates=scores,refit_epochs=epochs)
        for s in SEEDS: final[model,s]=run(model,c,s,None,epochs)
        write_json(out/'selected_configs.json',selected); write_csv(out/'cv_summary.csv',cv_summary)
        print('MODEL COMPLETE:',model,flush=True)
    if (out/'completion.json').exists():
        assert (out/'statistics.csv').exists() and (out/'benchmark.csv').exists()
        print('Already complete. Existing results preserved.',flush=True); return
    all_records=refresh(); assert len(all_records)==87 and len(final)==12
    write_json(out/'test_gate.json',dict(decision='GO',completed_fits=87,selected=selected))
    print('TEST GATE GO: all 87 fits complete. Opening Test now.',flush=True)
    tx=decode(test); ty=labels(test); t=time.perf_counter(); tftr=np.stack([features(im) for im in tx]); write_json(out/'test_feature_timing.json',dict(seconds=time.perf_counter()-t)); test_records=[]; preds={}
    for model in MODELS:
        for s in SEEDS:
            rec=final[model,s]; d=runs/rec['run_id']; path=d/('model.keras' if model in ('M2','M3') else 'model.joblib')
            if model in ('M2','M3'):
                tf.keras.backend.clear_session(); est=tf.keras.models.load_model(path,compile=False)
                prob=est.predict(tx,batch_size=32,verbose=0); assert prob.shape==(812,4) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
                pred=prob.argmax(1)
                @tf.function(input_signature=[tf.TensorSpec((1,128,128,3),tf.uint8)])
                def forward(z): return est(z,training=False)
                def infer(p): return forward(load_image(p)[None]).numpy()
            else:
                est=joblib.load(path); data=np.zeros((812,1)) if model=='M0' else tftr; pred=est.predict(data)
                def infer(p): return est.predict(np.zeros((1,1)) if model=='M0' else features(load_image(p))[None])
            for r in test[:20]: infer(r['path'])
            times=[]
            for r in test:
                t=time.perf_counter(); infer(r['path']); times.append((time.perf_counter()-t)*1000)
            result=dict(run_id=rec['run_id'],phase='test',model=model,seed=s,config=rec['config'],status='PASS',test_n=812,**metrics(ty,pred),latency_median_ms=float(np.median(times)),latency_p95_ms=float(np.percentile(times,95)),latency_mean_ms=float(np.mean(times)),model_bytes=rec['model_bytes'])
            test_records.append(result); np.savez(d/'test.npz',image_id=np.array([r['image_id'] for r in test]),y_true=ty,y_pred=pred)
            write_csv(out/'test_metrics.csv',test_records)
            if s==42: preds[model]=pred
            print('TEST PASS',model,s,result['macro_f1'],flush=True)
    write_csv(out/'statistics.csv',stats(ty,[r['group_id'] for r in test],preds))
    write_csv(out/'benchmark.csv',all_records+test_records+[json.loads(p.read_text()) for p in sorted(failures.glob('*.json'))])
    write_json(out/'completion.json',dict(status='COMPLETE',fits=87,test_evaluations=12,statistics='group bootstrap and paired permutation',xai='separate task; not executed'))
    print('COMPLETE: benchmark.csv and statistics.csv',flush=True)

if __name__=='__main__': main()
