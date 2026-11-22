"""A deterministic release decision over validated, possibly partial paired scores."""
import numpy as np
from itertools import product
UNKNOWN=2
CATEGORIES=('base','miss_func','miss_param','long_context')
class Gate:
    def __init__(self,suite,groups,floor=20,loss=20,retention=True):
        self.suite=suite; self.groups=np.asarray(groups); self.n=len(groups)
        if suite=='BFCL':
            scope=[self.groups==g for g in CATEGORIES]; self.crit=scope[1]|scope[2]
            self.critical_parts=[1,2]
        else:
            scope=[np.ones(self.n,dtype=bool),self.groups=='multiple'];self.crit=scope[1]
            self.critical_parts=[1]
        self.scope=np.asarray(scope)
        if not np.all(self.scope.any(axis=1)) or not self.crit.any():raise ValueError('empty required group')
        self.floor=floor;self.loss=loss;self.retention=retention
        self.types=[0]*len(scope)+([1]*len(scope) if floor else [])+([2] if retention else [])
        self.mask=np.ascontiguousarray(np.stack(scope+ (scope if floor else []) +([self.crit] if retention else [])).astype(np.int32))
        self.lo=np.empty((3,9),np.int32);self.hi=self.lo.copy()
        for r,y in product(range(3),repeat=2):
            for h in range(3):
                fs=[(1+20*(yy-rr),100*yy-floor,loss*rr-100*rr*(1-yy))[h] for rr,yy in product(range(2),repeat=2) if r in (2,rr) and y in (2,yy)]
                self.lo[h,3*r+y]=min(fs);self.hi[h,3*r+y]=max(fs)
        self.types=np.asarray(self.types,np.int32)
    def bounds(self,r,y):
        s=3*r+y
        return (self.mask*self.lo[self.types[:,None],s]).sum(1),(self.mask*self.hi[self.types[:,None],s]).sum(1)
    def census(self,r,y):
        """Independent reference written in terms of counts rather than possible-score bounds."""
        R=self.scope@r.astype(int); C=self.scope@y.astype(int); N=self.scope.sum(1)
        ok=bool(np.all(20*(C-R)+N>=0) and np.all(100*C>=self.floor*N))
        rc=int(r[self.crit].sum()); lost=int(((r==1)&(y==0)&self.crit).sum())
        return int(ok and (not self.retention or 100*lost<=self.loss*rc))
    def decide(self,r,y,use_joint=True):
        lo,hi=self.bounds(r,y)
        if (lo>=0).all():return 1,'all_lower',lo,hi
        if (hi<0).any():return 0,'row_upper',lo,hi
        if not use_joint or not self.retention or not (r==2).any():return -1,'open',lo,hi
        # Feasibility: setting every unobserved candidate to 1 weakly helps every row.
        # Set unobserved references to 0, except as needed to recover the retention margin.
        yp=y!=0; rp=r==1
        caps=self.scope@yp.astype(int)+self.scope.sum(1)//20-self.scope@rp.astype(int)
        assert (caps>=0).all()
        possible=(r==2)&yp&self.crit
        add=self.scope@possible.astype(int)
        if self.suite=='BFCL':extra=sum(min(int(caps[j]),int(add[j])) for j in self.critical_parts)
        else:extra=min(int(caps[0]),int(caps[1]),int(add[1]))
        current=int((rp&self.crit).sum())
        lost=int((rp&self.crit&(y==0)).sum())
        if self.loss*(current+extra)<100*lost:return 0,'joint_infeasible',lo,hi
        return -1,'open',lo,hi
    def check_infeasible(self,r,y):
        """Independent general integer formulation, aggregating equivalent mask / observed pairs."""
        from scipy.optimize import milp,LinearConstraint,Bounds
        from collections import Counter
        classes=Counter((tuple(self.mask[:,i]),int(r[i]),int(y[i])) for i in range(self.n))
        cols=[];totals=[]
        for j,((mask,rr,yy),num) in enumerate(classes.items()):
            totals.append(num)
            for a,b in product((0,1),repeat=2):
                if rr not in (a,2) or yy not in (b,2):continue
                contribution=np.asarray((1+20*(b-a),100*b-self.floor,self.loss*a-100*a*(1-b)),float)
                cols.append((j,contribution[self.types]*mask,num))
        arr=np.zeros((len(classes)+len(self.mask),len(cols)))
        for i,(j,contrib,n) in enumerate(cols):arr[j,i]=1;arr[len(classes):,i]=contrib
        rhs=np.asarray(totals+[0]*len(self.mask))
        ans=milp(np.zeros(len(cols)),integrality=np.ones(len(cols)),bounds=Bounds(0,[v[2] for v in cols]),constraints=LinearConstraint(arr,rhs,totals+[np.inf]*len(self.mask)),options={'time_limit':5})
        return ans.status==2
