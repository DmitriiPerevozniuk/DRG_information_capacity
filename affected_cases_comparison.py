"""Budgeted old-vs-intended-mask checks for potentially affected experiments.

This runs representative subsets of the paper's noise and recruitment maps,
the complete variable-pulse-width frequency sweep, and the exact 10 Hz
recruitment sweeps visible in the source notebook. It does not modify model.py.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/pc/Downloads/networked_DRG_model')
from model import connectivity, create_stimulation
from intended_mask_comparison import (_run_spikes_only, _legacy_iou,
    _iou_from_truth, intended_periodic_mask)

def point(args):
    (case, freq, varied, radius, spread, prob, width, bg_prob, bg_power) = args
    N=400; T=2000.; dt=.05; steps=40000; seed=0
    W=connectivity(N,radius,spread,0,seed)
    rng=np.random.RandomState(seed)
    v=np.ones(N,np.float32)*-65 + 2*(rng.random(N).astype(np.float32)-.5)*10
    rest=v.copy(); threshold=v+(0.5+rng.random(N).astype(np.float32))*25; reset=v-10
    current,noise=create_stimulation(steps,N,dt,mode='weak_periodic',neuron_interval=(70,330),
      time_interval_ms=(10,10000),power=750/width,prob=prob,freq=freq,pulse_width_ms=width,
      background_noise=True,background_prob=bg_prob,background_power=bg_power,
      return_mask=True,seed=seed)
    spikes=np.zeros((steps,N),bool)
    _run_spikes_only(steps,N,dt,220.,.22,20.,rest,threshold,reset,W,current,v,
      np.zeros(N,np.float32),np.zeros(N,np.float32),spikes,2.)
    intended=intended_periodic_mask(steps,N,dt,(70,330),(10,10000),freq,width)
    old=_legacy_iou(spikes,current-noise,75.)
    new=_iou_from_truth(spikes,intended)
    return case,freq,varied,radius,spread,prob,width,bg_prob,bg_power,old,new

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('affected_cases_comparison.npz'))
    args = parser.parse_args()
    if args.jobs < 1:
      parser.error('--jobs must be positive')
    if args.output.exists():
      parser.error(f'refusing to overwrite {args.output}')
    tasks=[]
    # Paper's Experiment 3 map: full probability axis, representative frequency rows.
    freqs=np.linspace(2,200,81)[::10]
    for f in freqs:
      for p in np.linspace(0,1,21):
       for r in [0.,3.5]: tasks.append(('recruitment_map',f,p,r,'equal',p,2.5,.25,10.))
    # Paper Experiment 2 controls: representative parameter/frequency grid.
    for f in freqs:
      for q in np.linspace(0,1,11):
       for r in [0.,3.5]: tasks.append(('noise_probability',f,q,r,'equal',.75,2.5,q,10.))
      for power in np.linspace(0,100,11):
       for r in [0.,3.5]: tasks.append(('noise_power',f,power,r,'equal',.75,2.5,.25,power))
    # Frequency experiment with the exact notebook's 10 -> 2.5 ms width schedule.
    sf=np.arange(1.,200.,2.); widths=np.linspace(10,2.5,len(sf))
    for f,w in zip(sf,widths):
      for r in [0.,3.5]: tasks.append(('variable_width_frequency',f,f,r,'equal',.75,w,.25,10.))
    # Exact 1D recruitment sweeps visible in cells 232/236, equal and Gaussian.
    for spread in ['equal','gaussian']:
      for p in np.arange(0.,1.,.02):
       for r in [0.,12.]: tasks.append((f'recruitment_10hz_{spread}',10.,p,r,spread,p,8.5,.25,10.))

    started=time.time(); rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
      for k,row in enumerate(ex.map(point,tasks,chunksize=2),1):
       rows.append(row)
       if k%100==0: print(k,'/',len(tasks),'elapsed',round(time.time()-started,1),flush=True)
    out=args.output
    # Save as simple columns, avoiding pickle/object arrays.
    names=np.array([r[0] for r in rows],dtype='U40')
    spread=np.array([r[4] for r in rows],dtype='U10')
    values=np.array([[r[1],r[2],r[3],r[5],r[6],r[7],r[8],*r[9],*r[10]] for r in rows])
    np.savez_compressed(out,case=names,spread=spread,values=values,
      columns=np.array(['freq','varied','radius','prob','width','bg_prob','bg_power',
                        'old_time','old_space','new_time','new_space']))
    print('saved',out,'rows',len(rows))

if __name__=='__main__':main()
