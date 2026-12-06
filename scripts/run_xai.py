"""Protocol 1.1: explain existing seed-42 refits, never train on Test."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_pilot import LABELS, features, load_image, gradcam


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p):
    with p.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_json(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    bench, out = args.benchmark, args.out_dir
    assert json.loads((bench/'completion.json').read_text())['status'] == 'COMPLETE'
    gate = json.loads((bench/'test_gate.json').read_text())
    assert gate['decision']=='GO' and gate['completed_fits']==87
    env = json.loads((bench/'environment.json').read_text())
    assert env['protocol']=='1.1'
    assert digest(Path(__file__).with_name('run_pilot.py'))==env['pilot_script'], 'Pilot source differs from benchmark'
    for name, sha in env['manifest_checksums'].items():
        assert digest(Path('manifests')/name)==sha, name
    hold = read_csv(Path('manifests/holdout.csv'))
    dev = sorted([r for r in hold if r['split']=='development'], key=lambda r:r['image_id'])
    test = {r['image_id']:r for r in hold if r['split']=='test'}
    pool = read_csv(Path('manifests/xai_subset.csv'))
    assert len(dev)==3250 and len(test)==812 and len(pool)==160
    assert len({r['image_id'] for r in pool})==160
    rng = np.random.default_rng(2026)
    selected = []
    for label in LABELS:
        rows = sorted([r for r in pool if r['label']==label], key=lambda r:r['image_id'])
        assert len(rows)==40
        selected.extend(rows[i] for i in rng.choice(40,5,replace=False))
    for r in selected:
        assert all(r[k]==test[r['image_id']][k] for k in ('label','sha256','path','group_id'))
        assert digest(Path(r['path']))==r['sha256']
    bg = np.random.default_rng(42).choice(len(dev),30,replace=False)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'selection.json', {'sample_seed':2026,'background_seed':42,'model_seed':42,'test_ids':[r['image_id'] for r in selected],'background_ids':[dev[i]['image_id'] for i in bg]})
    x = np.stack([load_image(r['path']) for r in selected]); y=np.array([LABELS.index(r['label']) for r in selected])
    f = np.stack([features(im) for im in x])
    cache = json.loads((bench/'feature_cache.json').read_text())
    assert cache['ids']==[r['image_id'] for r in dev]
    assert digest(bench/'development_features.npy')==cache['sha256']
    raw = np.load(bench/'development_features.npy',allow_pickle=False)
    assert raw.shape==(3250,122) and np.isfinite(raw).all()
    predictions={}; timings={}; maps={}
    for name, cfg in [('M1','C02'),('M2','C01'),('M3','C01')]:
        assert gate['selected'][name]['winner']==cfg
        d=bench/'runs'/f'{name}_{cfg}_42_refit_None'
        p=d/('model.joblib' if name=='M1' else 'model.keras')
        rec=json.loads((d/'record.json').read_text())
        assert rec['status']=='PASS' and digest(p)==rec['checkpoint_sha256']
        print('Explaining',name,flush=True); start=time.perf_counter()
        if name=='M1':
            est=joblib.load(p); pred=est.predict(f)
            np.random.seed(42)
            v=shap.KernelExplainer(est.decision_function,raw[bg]).shap_values(f,nsamples=256,l1_reg='num_features(10)')
            a=np.moveaxis(np.asarray(v),0,-1) if isinstance(v,list) else np.asarray(v)
            assert a.shape==(20,122,4) and np.isfinite(a).all()
            np.save(out/'M1_shap.npy',a)
            groups=['HSV','GLCM','LBP']; bounds=[(0,54),(54,94),(94,122)]
            values=[float(np.abs(a[:,s:e,:]).mean()) for s,e in bounds]
            write_json(out/'shap_groups.json',dict(zip(groups,values)))
            plt.figure(figsize=(6,4)); plt.bar(groups,values); plt.ylabel('Mean absolute SHAP per feature'); plt.title('SVM decision scores (20 Test images)'); plt.tight_layout(); plt.savefig(out/'shap_groups.png',dpi=160); plt.close()
            # Per-feature mean absolute SHAP, across samples and outputs.
            names=[f'{g}_{i+1}' for g,(s,e) in zip(groups,bounds) for i in range(e-s)]
            imp=np.abs(a).mean(axis=(0,2)); top=np.argsort(imp)[-12:]
            plt.figure(figsize=(7,5)); plt.barh([names[i] for i in top],imp[top]); plt.xlabel('Mean absolute SHAP'); plt.tight_layout(); plt.savefig(out/'shap_top_features.png',dpi=160); plt.close()
        else:
            tf.keras.backend.clear_session(); est=tf.keras.models.load_model(p,compile=False)
            prob=est.predict(x,verbose=0); assert prob.shape==(20,4) and np.isfinite(prob).all()
            pred=prob.argmax(1)
            # For M3 the output of the frozen backbone is the final conv block activation.
            layer=est.get_layer('conv3') if name=='M2' else next(l for l in est.layers if isinstance(l,tf.keras.Model))
            if name == 'M2':
                cam = tf.keras.Model(est.inputs, [layer.output, est.output])
            else:
                # Reconnect the loaded nested backbone on a fresh outer graph.
                # Reuse the original layers and weights, without any training.
                inp = tf.keras.Input(shape=(128, 128, 3))
                z = inp
                activation = None
                for outer in est.layers:
                    if isinstance(outer, tf.keras.layers.InputLayer):
                        continue
                    if outer is layer:
                        z = outer(z, training=False)
                        activation = z
                    elif isinstance(outer, tf.keras.layers.Dropout):
                        z = outer(z, training=False)
                    else:
                        z = outer(z)
                assert activation is not None
                cam = tf.keras.Model(inp, [activation, z])
            _, cam_prob = cam(tf.convert_to_tensor(x, dtype=tf.float32), training=False)
            np.testing.assert_allclose(cam_prob.numpy(), prob, rtol=1e-4, atol=1e-5)
            heat=np.stack([gradcam(tf,cam,im) for im in x]); assert np.isfinite(heat).all()
            np.save(out/f'{name}_gradcam.npy',heat); maps[name]=heat
        with np.load(d/'test.npz',allow_pickle=False) as z:
            ref={str(i):(int(t),int(p)) for i,t,p in zip(z['image_id'],z['y_true'],z['y_pred'])}
        assert all(ref[r['image_id']]==(int(y[i]),int(pred[i])) for i,r in enumerate(selected)), 'Prediction mismatch: '+name
        predictions[name]=pred; timings[name]=time.perf_counter()-start
        print('PASS',name,flush=True)
    rows=[]
    for i,r in enumerate(selected):
        row={'image_id':r['image_id'],'true_label':LABELS[y[i]]}
        fig, axes=plt.subplots(1,3,figsize=(9,3.5))
        axes[0].imshow(x[i]); axes[0].set_title('True: '+row['true_label'])
        for ax,name in zip(axes[1:],['M2','M3']):
            from PIL import Image
            heat=np.asarray(Image.fromarray(maps[name][i].astype('float32')).resize((128,128),Image.Resampling.BILINEAR))
            ax.imshow(x[i]); ax.imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1); ax.set_title(name+': '+LABELS[predictions[name][i]])
            row[name+'_heat_max']=float(maps[name][i].max())
        for ax in axes: ax.axis('off')
        fig.tight_layout(); fig.savefig(out/f'{i+1:02d}_{r["image_id"]}.png',dpi=150); plt.close(fig)
        for name in predictions:
            row[name+'_prediction']=LABELS[predictions[name][i]]; row[name+'_correct']=bool(predictions[name][i]==y[i])
        rows.append(row)
    with (out/'xai_results.csv').open('w',newline='',encoding='utf-8') as fcsv:
        w=csv.DictWriter(fcsv,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_json(out/'completion.json',{'status':'COMPLETE','n':20,'seconds':timings,'note':'Descriptive XAI only; no retraining or quantitative localization.'})
    print('XAI COMPLETE',out,flush=True)

if __name__=='__main__':
    main()
