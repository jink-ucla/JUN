"""Preserve RadEval's dense count-nonzero operation with current sklearn; optional CPU transport."""
import inspect
import numpy as np
from scipy import sparse

def apply(cpu=False):
 import sys,radeval
 sys.modules.setdefault('RadEval',radeval)
 import sklearn.utils.sparsefuncs as sf
 original=sf.count_nonzero
 if not getattr(original,'_jun_dense_compat',False):
  def count_nonzero(X,axis=None,sample_weight=None):
   if sparse.issparse(X):return original(X,axis=axis,sample_weight=sample_weight)
   a=np.asarray(X)
   if sample_weight is None:return np.count_nonzero(a,axis=axis)
   values=(a!=0)*np.asarray(sample_weight).reshape((-1,)+(1,)*(a.ndim-1))
   return values.sum(axis=axis)
  count_nonzero._jun_dense_compat=True;sf.count_nonzero=count_nonzero
 from radeval.metrics import _chexbert_base as base
 if hasattr(base,'count_nonzero'):base.count_nonzero=sf.count_nonzero
 if cpu:
  from radeval.metrics.f1chexbert.f1chexbert import F1CheXbert
  original_init=F1CheXbert.__init__
  if not getattr(original_init,'_jun_cpu_transport',False):
   signature=inspect.signature(original_init)
   def cpu_init(self,*args,**kwargs):
    bound=signature.bind_partial(self,*args,**kwargs);bound.arguments['device']='cpu'
    return original_init(*bound.args,**bound.kwargs)
   cpu_init._jun_cpu_transport=True;F1CheXbert.__init__=cpu_init
