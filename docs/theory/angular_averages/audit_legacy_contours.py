"""Read-only diagnostic of the legacy angular API; does not modify solver code."""
from pathlib import Path
import sys,json,warnings
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from dpipi import angular_averages as aa,kinematics as k

class CutLog:
    def __init__(self,threshold):self.threshold=threshold
    def __call__(self,x):return self.evaluate_boundary(x,1)
    def evaluate_boundary(self,x,side=1):
        x=np.asarray(x,dtype=complex);r=1-x/self.threshold
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.where(x.imag==0,np.log(abs(r))-1j*np.pi*np.asarray(side)*(x.real>self.threshold),np.log(r))
N={'1/2':{'D0':CutLog(k.t_threshold)}}
def raw_M1(s):
    vals=[]
    for source,fn in [('N',aa.crossed_s_from_t_form_factors),('R',aa.crossed_s_from_u_form_factors)]:
        z,w,side=aa.source_contour_grid('s',source,s,200,True)
        vals.append(aa.project_s_sp(s,lambda z,side:fn(s,z,N,'1',boundary=side),z_nodes=z,z_weights=w,z_boundaries=side))
    p0=sum(v['P0'] for v in vals);pp=sum(v['Pperp'] for v in vals)
    mt=3*k.m_D1/(k.sigma_pi(s)*np.sqrt(s))*pp
    return k.m_D1**2*(3*p0/(4*np.sqrt(s))+(s+k.m_D1**2-k.m_D**2)/k.kallen(s,k.m_D1**2,k.m_D**2)*mt)
scalar=lambda c:[float(np.real(c)),float(np.imag(c))]
report={'scope':'Legacy angular_averages.hat_s/_to_new_M_basis; active BasisSystem uses its own direct polynomial projectors and bypasses these transforms.', 'test_svf':'D0_half(x)=log(1-x/sD), D0_threehalf=D1=Dtilde1=0; N=R', 'pseudothreshold':[],'critical_rim':[],'critical_end':[]}
for delta in [-1.e-4,-4e-5,-1e-5,1e-5,4e-5,1.e-4]:
    s=k.s_parent_lower+delta
    wanted=raw_M1(s);got=aa.hat_s(s,N,N,n_points=200)['0']['M1']
    report['pseudothreshold'].append({'s_minus_a_GeV2':delta,'lambda_GeV4':float(k.kallen(s,k.m_D1**2,k.m_D**2)),'raw_nonzero_lambda_projector':scalar(wanted),'legacy_public':scalar(got),'relative_difference':float(abs(got-wanted)/abs(wanted))})
for direct,source,q in [('s','N',k.s_contour_start_dpi),('t','M',k.dpi_contour_start_pipi),('t','R',k.dpi_contour_start_dpi)]:
    K,C,eta,th,qc,qa,qd=aa._contour_spec(direct,source,q)
    z,w,side=aa.source_contour_grid(direct,source,q,80,True)
    x=(C+eta*K*z)/2
    zero_moment=.5*np.sum(w*CutLog(th).evaluate_boundary(x,side))
    upper_moment=.5*np.sum(w*CutLog(th).evaluate_boundary(x,1))
    report['critical_rim'].append({'direct':direct,'source':source,'q_c':q,'returned_sides':np.unique(side).tolist(),'zero_moment_returned_side':scalar(zero_moment),'zero_moment_correct_upper_rim':scalar(upper_moment),'absolute_difference':float(abs(zero_moment-upper_moment))})
    K,C,eta,th,*_=aa._contour_spec(direct,source,qd)
    z,w,side=aa.source_contour_grid(direct,source,qd,81,True)
    x=(C+eta*K*z)/2
    with np.errstate(divide='ignore',invalid='ignore'):
        vals=CutLog(th).evaluate_boundary(x,side)
        moment=.5*np.sum(w*vals)
    report['critical_end'].append({'direct':direct,'source':source,'q_d':qd,'min_distance_to_branch_point':float(np.min(abs(x-th))),'nonfinite_log_nodes':int(np.sum(~np.isfinite(vals))),'moment_is_finite':bool(np.isfinite(moment))})
path=Path(__file__).with_suffix('.json');path.write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
