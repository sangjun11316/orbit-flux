# Example configuration. Copy this file into your case directory and pass its path to main.py.
diag_turbulence=True
Eturb_pot0=False#include pot0 when calculating Eturb, False by default
Eturb_dpot=True#include nonaxisymmetric perturbations (XGC1) or poloidal perturbations (XGCa)
assume_zero_orbit_potential=False # only enable for old magnetic-only orbit files
use_ff=True#should also be true
gyro_E=True
ngyro=32
rhomax=1.3E-2#0.015
nrho=8
split_nphi=8
nsteps_phi=4
diag_collision=False
diag_source=False
diag_neutral=False
diag_f0=False
diag_df0=True
xgc='xgc1'
xgc_dir='/pscratch/sd/l/lees17/works/d3d/h-mode/wilkie/xgc-es/run-011_newgrid_modified_profiles/'#directory for the XGC simulations
orbit_dir='../'#directory for the results from ion-orbit
bp_read=True  # legacy from ion-orbit?
bp_write=True # legacy from ion-orbit?
start_gstep=100
period=100
nsteps=60
nloops=60#to avoid large memory usage, nloops=nsteps for simplicity
sml_tri_psi_weighting=True
sml_grad_psitheta=True
Nr=1000
Nz=1000
qi=None # defaults to main ion charge from xgc.units.bp
mi=None # defaults to main ion mass from xgc.units.bp
sml_dt=None # defaults to physical XGC time step in seconds
gpu_mode='auto' # auto, cpu, or gpu
def configure(argv=None):
  import argparse
  import sys
  global xgc,xgc_dir,orbit_dir,start_gstep,period,nsteps,gpu_mode
  global diag_turbulence,diag_collision,diag_source,diag_neutral,diag_f0,diag_df0
  argv=sys.argv[1:] if argv is None else argv
  # Preserve the February positional batch-script interface.
  if len(argv)==10 and not argv[0].startswith('--'):
    gstep,start_gstep,period,nsteps=map(int,argv[:4])
    orbit_dir='/pscratch/sd/l/lees17/works/d3d/h-mode/wilkie/xgc-es/run-011_newgrid_modified_profiles/ion-orbit/01_psin_0.992/11_serial_gyroavg/'+f'{gstep:05d}'
    diag_turbulence,diag_collision,diag_source,diag_neutral,diag_f0,diag_df0=map(lambda x:bool(int(x)),argv[4:])
    return
  parser=argparse.ArgumentParser(description='Evaluate orbit fluxes from native XGC diagnostics')
  parser.add_argument('--xgc',choices=('xgc1','xgca'),default=xgc)
  parser.add_argument('--xgc-dir',default=xgc_dir)
  parser.add_argument('--orbit-dir',default=orbit_dir)
  parser.add_argument('--start-gstep',type=int,default=start_gstep)
  parser.add_argument('--period',type=int,default=period)
  parser.add_argument('--nsteps',type=int,default=nsteps)
  parser.add_argument('--gpu-mode',choices=('auto','cpu','gpu'),default=gpu_mode)
  parser.add_argument('--diag-turbulence',action=argparse.BooleanOptionalAction,default=diag_turbulence)
  parser.add_argument('--diag-f0',action=argparse.BooleanOptionalAction,default=diag_f0)
  parser.add_argument('--diag-df0',action=argparse.BooleanOptionalAction,default=diag_df0)
  args=parser.parse_args(argv)
  xgc,xgc_dir,orbit_dir=args.xgc,args.xgc_dir,args.orbit_dir
  start_gstep,period,nsteps=args.start_gstep,args.period,args.nsteps
  gpu_mode=args.gpu_mode
  diag_turbulence,diag_f0,diag_df0=args.diag_turbulence,args.diag_f0,args.diag_df0

def initialize(comm):
  from pathlib import Path
  from runtime import on_rank_zero,require_files,read_units
  from xgc_io import open_bp,open_step
  global mi,qi,sml_dt
  if diag_collision or diag_source or diag_neutral:
    raise ValueError('Collision, source and neutral decomposition requires source-resolved distribution output')
  if not (diag_turbulence or diag_f0 or diag_df0):
    raise ValueError('Select at least one orbit-flux diagnostic')
  if min(nsteps,nloops,period,split_nphi,nsteps_phi)<=0 or start_gstep<0:
    raise ValueError('Time steps, period, loops and plane groups must be positive')
  if xgc=='xgc1' and diag_turbulence and gyro_E and (nrho<=0 or ngyro<=0 or rhomax<=0):
    raise ValueError('Gyroaverage requires positive nrho, ngyro and rhomax')
  def preflight():
    names=['xgc.mesh.bp','xgc.equil.bp','xgc.bfield.bp','xgc.units.bp','xgc.f0.mesh.bp']
    if diag_turbulence: names.append('xgc.grad_rz.bp')
    require_files(xgc_dir,names)
    require_files(orbit_dir,['orbit.bp'])
    physical=read_units(xgc_dir,mi,qi,sml_dt)
    import numpy as np
    with open_bp(Path(xgc_dir)/'xgc.mesh.bp') as mesh:
      mesh_nodes=mesh.shape('rz')[0]
      coordinates=mesh.read('rz')
    with open_bp(Path(orbit_dir)/'orbit.bp') as orb:
      if 'reference_rz' in orb.variables:
        saved=orb.read('reference_rz')
        if saved.shape!=coordinates.shape or not np.allclose(saved,coordinates,rtol=0,atol=1e-12):
          raise ValueError('Orbit BP mesh differs from the XGC output mesh')
      attributes=orb.reader.available_attributes()
      for name,expected in zip(('mi','qi'),physical[:2]):
        if name in attributes:
          recorded=np.asarray(orb.reader.read_attribute(name)).item()
          if not np.isclose(recorded,expected,rtol=1e-3,atol=0):
            raise ValueError(f'Orbit BP {name} differs from the requested ion species')
    with open_bp(Path(xgc_dir)/'xgc.f0.mesh.bp') as f0mesh:
      nmu=f0mesh.scalar('f0_nmu')+1
      nvp=2*f0mesh.scalar('f0_nvp')+1
    nphi=None
    times=[]
    for step in range(start_gstep,start_gstep+nsteps*period,period):
      with open_step(xgc_dir,'f0',step) as f:
        shape=f.shape('i_f')
        if len(shape)==3: shape=(1,)+shape
        if len(shape)!=4 or shape[1:]!=(nmu,mesh_nodes,nvp):
          raise ValueError(f'{f.path}: i_f shape {shape} does not match the mesh')
        if nphi is None: nphi=shape[0]
        if nphi!=shape[0] or (xgc=='xgca' and nphi!=1):
          raise ValueError(f'{f.path}: unexpected distribution plane count')
        times.append(f.scalar('time') if 'time' in f.variables else None)
      if diag_turbulence:
        product='2d' if xgc=='xgca' else '3d'
        with open_step(xgc_dir,product,step,staged_product='3d') as f:
          dshape=f.shape('dpot')
          if len(dshape)==1: dshape=(1,)+dshape
          if dshape!=(nphi,mesh_nodes) or f.shape('pot0')!=(mesh_nodes,):
            raise ValueError(f'{f.path}: potential dimensions do not match i_f')
          if times[-1] is not None and 'time' in f.variables:
            if abs(f.scalar('time')-times[-1])>physical[2]*1.01:
              raise ValueError(f'{f.path}: field and distribution time differ by more than one XGC step')
    return physical,nphi,times
  (mi,qi,sml_dt),nphi,times=on_rank_zero(comm,preflight)
  if comm.Get_rank()==0:
    print(f'Validated {nsteps} native diagnostic steps, {nphi} planes, dt={sml_dt:g} s',flush=True)
  return nphi,times
