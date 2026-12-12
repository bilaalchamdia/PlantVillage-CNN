"""Focused read-only Cherry audit and post-hoc framing diagnostics; no split changes."""

from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
import torch
from torch.nn import functional as F

from plant_disease_cnn import CNNConfig, COURSEWORK_CLASS_NAMES
from plant_disease_cnn.research.data import inspect_manifest
from plant_disease_cnn.research.independence import camera_key
from plant_disease_cnn.research.metrics import classification_metrics
from plant_disease_cnn.research.training import make_model
from scripts.plot_v1 import plt


def main():
    root=Path('artifacts/phase5');output=root/'cherry_diagnosis'
    if (output/'analysis.json').exists():raise FileExistsError('Preserve the completed focused audit')
    metadata,digest=inspect_manifest(root/'cache');name='Cherry___Powdery_mildew'
    label=COURSEWORK_CLASS_NAMES.index(name)
    lineage=json.loads(Path(metadata['provenance']['lineage']['path']).read_text())
    selected={s:[i for i in metadata['splits'][s] if metadata['labels'][i]==label] for s in ('train','validation')}
    partitions={**metadata['splits'],'quarantine':metadata['quarantined_row_ids']}
    summary={s:{'images':sum(metadata['labels'][i]==label for i in ids),
                'components':len({metadata['group_ids'][i] for i in ids if metadata['labels'][i]==label})}
             for s,ids in partitions.items()}
    csv_path=output/'source_metadata/Cherry_Powdery_author.csv'
    raw=csv_path.read_bytes();original=raw.replace(b'\n',b'\r\n')
    blob=hashlib.sha1(b'blob '+str(len(original)).encode()+b'\0'+original).hexdigest()
    if blob!='12a98af73cb7407f3e92233cdd589eed293395fb':raise ValueError('Author CSV does not reproduce pinned Git blob')
    with csv_path.open(newline='') as stream:table=list(csv.DictReader(stream))
    csv_map={camera_key(r['File Name']):name+':::'+r['Leaf #'] for r in table}
    if len(csv_map)!=len(table):raise ValueError('Duplicate camera frames in class CSV')
    verified=0;component_leaves=defaultdict(set)
    for row,identity in enumerate(lineage['records']):
        if identity['label']!=label:continue
        ids={csv_map[s['camera_key']] for s in identity['sources']}
        if ids!=set(identity['author_leaf_ids']):raise ValueError('Compiled author map disagrees with class CSV')
        component_leaves[metadata['group_ids'][row]].update(ids);verified+=1
    if any(len(ids)!=1 for ids in component_leaves.values()):raise ValueError('Different author leaves merged within Cherry')
    # Source verification reads modelling images only, never reserved-test images.
    pixels=torch.from_file(str(root/'cache/pixels.uint8'),shared=False,
        size=len(metadata['labels'])*3*128*128,dtype=torch.uint8).reshape(-1,3,128,128)
    files={};groups={};originals={};checks=[]
    for row in selected['train']+selected['validation']:
        record=metadata['records'][row];file=record['file'];local=record['row']
        if file not in files:files[file]=pq.ParquetFile(Path('artifacts/official_dataset')/file)
        parquet=files[file];offset=0;source=None
        for group in range(parquet.num_row_groups):
            count=parquet.metadata.row_group(group).num_rows
            if offset<=local<offset+count:
                key=(file,group)
                if key not in groups:groups[key]=parquet.read_row_group(group,columns=['image','label'])
                source=groups[key].slice(local-offset,1).to_pylist()[0];break
            offset+=count
        if source is None:raise ValueError('Missing original record')
        with Image.open(BytesIO(source['image']['bytes'])) as image:rgb=image.convert('RGB')
        fresh=rgb.resize((128,128),Image.Resampling.BILINEAR)
        array=torch.frombuffer(bytearray(fresh.tobytes()),dtype=torch.uint8).reshape(128,128,3).permute(2,0,1)
        check={'row':row,'label_matches':source['label']==label,
            'original_rgb_hash_matches':hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()==record['pixel_sha256'],
            'cache_matches_fresh_bilinear_resize':torch.equal(array,pixels[row]),'original_size':list(rgb.size)}
        if not all(check[k] for k in ('label_matches','original_rgb_hash_matches','cache_matches_fresh_bilinear_resize')):
            raise ValueError('Source/preprocessing mismatch')
        checks.append(check);originals[row]=rgb.copy()
    images={s:pixels[ids].float()/255 for s,ids in selected.items()}
    crops=[]
    for row in selected['validation']:
        rgb=originals[row];w,h=rgb.size;dx=round(w*.125);dy=round(h*.125)
        cropped=rgb.crop((dx,dy,w-dx,h-dy)).resize((128,128),Image.Resampling.BILINEAR)
        crops.append(torch.frombuffer(bytearray(cropped.tobytes()),dtype=torch.uint8).reshape(128,128,3).permute(2,0,1))
    conditions={'clean':images['validation'],'centre75_source_crop':torch.stack(crops).float()/255,
                'brightness075':(images['validation']*.75).clamp(0,1),
                'brightness125':(images['validation']*1.25).clamp(0,1)}
    # Visual capture-setting descriptors, not disease relabelling or acquisition certification.
    outdoor={5851,5948,6217,6252,6463,6768}
    setting={i:'outdoor_sky' if i in outdoor else 'tabletop' for i in selected['validation']}
    cases={'baseline42':root/'baseline_seed42_extended/best.pt','baseline7':root/'baseline_seed7/best.pt',
           'baseline2026':root/'baseline_seed2026/best.pt','v1_seed42':root/'v1_seed42_extended/best.pt',
           'v1_seed42_cma':root/'v1_seed42_cma/best.pt','v1_seed7':root/'v1_seed7/best.pt',
           'v1_seed7_cma':root/'v1_seed7_cma/best.pt'}
    torch.set_num_threads(8);result_models={};records=[];saved_probabilities={}
    for case,path in cases.items():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['manifest_sha256']!=digest:raise ValueError('Wrong checkpoint split')
        model=make_model(saved['model_type'],CNNConfig.from_dict(saved['model_config'])).eval()
        model.load_state_dict(saved['model_state_dict']);before={k:v.clone() for k,v in model.named_buffers()}
        result={'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'conditions':{}}
        with torch.inference_mode():
            for condition,x in {'training_clean':images['train'],**conditions}.items():
                logits=torch.cat([model(batch) for batch in x.split(16)]);p=logits.softmax(1)
                labels=torch.full((len(p),),label,dtype=torch.long)
                metrics=classification_metrics(p,labels);metrics['loss']=F.cross_entropy(logits,labels).item()
                metric={'recall':metrics['accuracy'],'correct':metrics['correct'],'total':metrics['total'],
                        'true_class_conditional_ece':metrics['ece'],'cross_entropy':metrics['loss'],
                        'top3_accuracy':metrics['top3_accuracy'],'top5_accuracy':metrics['top5_accuracy'],
                        'predictions':dict(Counter(COURSEWORK_CLASS_NAMES[i] for i in p.argmax(1).tolist()))}
                result['conditions'][condition]=metric
                if condition=='training_clean':continue
                saved_probabilities[case+'__'+condition]=p
                rank=(logits>logits[:,label,None]).sum(1)+1
                bg=COURSEWORK_CLASS_NAMES.index('Background_without_leaves')
                for pos,row in enumerate(selected['validation']):
                    records.append({'model':case,'condition':condition,'row':row,'capture_setting_visual':setting[row],
                        'author_leaf_id':lineage['records'][row]['author_leaf_ids'][0],
                        'prediction':COURSEWORK_CLASS_NAMES[int(p[pos].argmax())],
                        'correct':int(p[pos].argmax())==label,'cherry_probability':float(p[pos,label]),
                        'maximum_probability':float(p[pos].max()),'cherry_logit_rank':int(rank[pos]),
                        'background_probability':float(p[pos,bg]),'background_minus_cherry_logit':float(logits[pos,bg]-logits[pos,label])})
                if condition=='clean':
                    metric['capture_setting_slices']={s:{'total':sum(setting[i]==s for i in selected['validation']),
                        'correct':sum(int(p[pos].argmax())==label for pos,i in enumerate(selected['validation']) if setting[i]==s)}
                        for s in ('outdoor_sky','tabletop')}
        if any(not torch.equal(v,before[k]) for k,v in model.named_buffers()):raise ValueError('Inference changed BN state')
        result['buffers_unchanged']=True;result_models[case]=result
        print(case,{k:(v['correct'],v['total']) for k,v in result['conditions'].items()},flush=True)
    with (output/'per_image_predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    torch.save({'row_ids':selected['validation'],'probabilities':saved_probabilities,'label':label,
                'manifest_sha256':digest},output/'diagnostic_probabilities.pt')
    report={'manifest_sha256':digest,'class_name':name,'class_index':label,'partition_counts':summary,
        'author_csv':{'pinned_commit':'7f7ecc7e1eaca78107e3affe7cb5abd9427e139a','git_blob_sha1':blob,
            'stored_sha256':hashlib.sha256(raw).hexdigest(),'rows':len(table),'verified_official_rows':verified,
            'author_leaves':len(component_leaves),'each_component_has_one_author_leaf':True},
        'original_source_checks':checks,'test_pixel_rows_read':0,'test_evaluated':False,
        'device':'cpu','torch_version':str(torch.__version__),'models':result_models,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'interpretation_limits':['Post-hoc development diagnosis, not new model selection or a preprocessing fix',
            'Ten validation images across eight author components; tiny support',
            'Centre crop changes scale/content/background jointly and does not isolate background causally',
            'Capture-setting descriptors are visual observations, not disease annotations or acquisition logs',
            'Supplied segmented variants alter foreground colour and retain some background; not used as input replacements',
            'Original labels, source records, training profiles and split remain unchanged']}
    (output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    by_key={(r['model'],r['condition'],r['row']):r for r in records}
    fig,axes=plt.subplots(2,5,figsize=(22,11))
    for ax,row in zip(axes.flat,selected['validation']):
        ax.imshow(pixels[row].permute(1,2,0).numpy());ax.axis('off')
        text=[f'row {row}, leaf {lineage["records"][row]["author_leaf_ids"][0].split(":::")[-1]}',setting[row]]
        for case in ('v1_seed42','v1_seed7'):
            r=by_key[case,'clean',row];short=r['prediction'].replace('Background_without_leaves','Background').replace('___',' / ')
            text.append(f'{case}: {short}')
            text.append(f'Cherry rank {r["cherry_logit_rank"]}, p={r["cherry_probability"]:.3g}')
        ax.set_title('\n'.join(text),fontsize=8)
    fig.suptitle('All ten Cherry powdery mildew validation images; fixed-checkpoint diagnosis',fontsize=14)
    fig.subplots_adjust(top=.86,bottom=.03,hspace=.8,wspace=.25);fig.savefig(output/'validation_predictions.png',dpi=140);plt.close(fig)


if __name__=='__main__':main()
