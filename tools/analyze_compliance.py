"""Read-only compliance diagnostics for a completed hardware/simulation episode."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rm65_collect.geometry import pose_error
from rm65_collect.recording import load_jsonl


def analyze(episode):
    episode=Path(episode)
    metadata=json.loads((episode/'metadata.json').read_text(encoding='utf-8-sig'))
    if not metadata.get('complete'):
        raise ValueError('Episode is still open or incomplete; analyze only after collection exits')
    control=load_jsonl(episode/'control.jsonl')
    active=[r for r in control if r.get('active')]
    flags=Counter(flag for row in active for flag in row.get('flags',[]))
    # Require two consecutive quiet frames; do not bridge pauses, segments or gaps.
    quiet_steps=[]
    effective_quiet_steps=[]
    quiet_clipped=0
    for row in active:
        intent=row.get('operator_twist',row['nominal_twist'])
        if np.linalg.norm(intent)<1e-9 and 'reference_clipped' in row.get('flags',[]):
            quiet_clipped+=1
    for a,b in zip(control,control[1:]):
        if (a.get('active') and b.get('active') and a['segment']==b['segment']
                and 0 < b['t_ns']-a['t_ns'] < 60_000_000
                and all(np.linalg.norm(r.get('operator_twist',r['nominal_twist']))<1e-9 for r in (a,b))):
            quiet_steps.append(float(np.linalg.norm(pose_error(b['reference'],a['reference'])[:3])))
            effective_quiet_steps.append(float(np.linalg.norm(pose_error(b.get('effective_reference',b['reference']),
                                                                          a.get('effective_reference',a['reference']))[:3])))
    c=metadata['config']['controller']
    ideal=[]
    for axis,m,b,k in zip(('x','y','z','rx','ry','rz'),c['mass'],c['damping'],c['stiffness']):
        roots=np.roots([m,b,k])
        ideal.append({'axis':axis,'M':m,'B':b,'K':k,
                      'damping_ratio':float(b/(2*np.sqrt(m*k))) if k>0 else None,
                      'virtual_velocity_time_constant_s':float(m/b),
                      'linear_poles_per_s':[{'real':float(p.real),'imag':float(p.imag)} for p in roots]})
    return {'episode':str(episode.resolve()),'outcome':metadata.get('outcome'),'reason':metadata.get('reason'),
            'control_rows':len(control),'active_rows':len(active),'flags':dict(flags),
            'max_control_force_N':max((float(np.linalg.norm(r['wrench'][:3])) for r in control),default=None),
            'max_control_torque_Nm':max((float(np.linalg.norm(r['wrench'][3:])) for r in control),default=None),
            'quiet_reference_clipped_rows':quiet_clipped,
            'max_quiet_reference_step_mm':max(quiet_steps,default=0)*1000,
            'max_quiet_effective_reference_step_mm':max(effective_quiet_steps,default=0)*1000,
            'reference_policy':metadata['config']['controller'].get('reference_policy','legacy_effective_reference'),
            'ideal_unlimited_fixed_reference_dynamics':ideal,
            'notes':['Force maxima cover control frames; between-tick peaks require the raw HEX stream.',
                     'Poles assume a fixed reference and ideal velocity tracking, without limits/delays.',
                     'Reference clipping can move the effective equilibrium even with zero mouse input.',
                     'The force dead zone acts only on measured external force, not the spring term.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode')
    args=parser.parse_args()
    print(json.dumps(analyze(args.episode),ensure_ascii=False,indent=2))
