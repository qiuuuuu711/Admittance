"""Read-only static/moving residual report; requires explicit no-contact confirmation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rm65_collect.recording import load_jsonl,write_json


def summarize(wrench):
    if not len(wrench):
        return None
    return {'rows':len(wrench),'mean':wrench.mean(axis=0).tolist(),
            'rms':np.sqrt(np.mean(wrench*wrench,axis=0)).tolist(),
            'std':wrench.std(axis=0).tolist(),'abs_p95':np.percentile(np.abs(wrench),95,axis=0).tolist(),
            'abs_p99':np.percentile(np.abs(wrench),99,axis=0).tolist(),
            'abs_max':np.max(np.abs(wrench),axis=0).tolist()}


def analyze(episode,confirmed_free_space=False):
    if not confirmed_free_space:
        raise ValueError('Confirm no hand/environment contact with --free-space; mixed contact data are not noise')
    episode=Path(episode)
    metadata=json.loads((episode/'metadata.json').read_text(encoding='utf-8-sig'))
    if not metadata.get('complete'):
        raise ValueError('Analyze only a completed episode')
    rows=load_jsonl(episode/'control.jsonl')
    if len(rows)<2 or any('measured_twist' not in row for row in rows):
        raise ValueError('Need hardware control records containing measured_twist, not commanded velocity')
    wrench=np.array([row['wrench'] for row in rows],dtype=float)
    twist=np.array([row['measured_twist'] for row in rows],dtype=float)
    if wrench.shape!=(len(rows),6) or twist.shape!=wrench.shape or not np.isfinite(np.r_[wrench.ravel(),twist.ravel()]).all():
        raise ValueError('Residual and measured velocity must contain six finite values per row')
    quiet=(np.linalg.norm(twist[:,:3],axis=1)<.001)&(np.linalg.norm(twist[:,3:],axis=1)<.01)
    static=np.zeros(len(rows),dtype=bool)
    quiet_since=None
    previous=None
    for i,row in enumerate(rows):
        stamp=row['t_ns']
        if previous is not None and not 0 < stamp-previous <= 60_000_000:
            quiet_since=None
        if quiet[i]:
            if quiet_since is None:
                quiet_since=stamp
            static[i]=stamp-quiet_since>=500_000_000
        else:
            quiet_since=None
        previous=stamp
    static_stats=summarize(wrench[static])
    suggested=None
    if static.sum()>=25:
        margin=np.array([.2,.2,.2,.01,.01,.01])
        resolution=np.array([.1,.1,.1,.005,.005,.005])
        floor=np.array([.6,.6,.6,.025,.025,.025])
        suggested=(np.ceil(np.maximum(np.array(static_stats['abs_p99'])+margin,floor)/resolution)*resolution).round(6).tolist()
    return {'episode':str(episode.resolve()),'no_contact_confirmed_by_operator':True,
            'axis_order':['Fx_N','Fy_N','Fz_N','Tx_Nm','Ty_Nm','Tz_Nm'],
            'static_rule':'linear speed <1 mm/s, angular speed <0.01 rad/s, continuously quiet >=0.5 s',
            'static':static_stats,'moving':summarize(wrench[~quiet]),
            'settling_rows_excluded_from_static':int((quiet&~static).sum()),
            'suggested_deadband_static_p99_plus_margin':suggested,
            'recommendation_status':'review_static_estimate' if suggested is not None else 'insufficient_quiet_data',
            'notes':['Moving residuals include inertia, cable effects and timing/filter effects; not pure gravity-fit error.',
                     'A static deadband recommendation does not certify calibration or dynamic compensation.',
                     'No parameters, timestamps or raw force values were modified.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode')
    parser.add_argument('--free-space',action='store_true',required=True)
    parser.add_argument('--output')
    args=parser.parse_args()
    result=analyze(args.episode,args.free_space)
    if args.output:
        write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
