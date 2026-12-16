"""Optional pad-versus-calibrated-support screening, independent of grasp outcomes.

Support pose may come from RGB-D plane fitting; dimensions are calibration.
Only enabled fingertip boxes are covered, with discretely sampled closure.
"""
from __future__ import annotations
import numpy as np
from .pair_collision import PadPairScreen,swept_boxes


def support_box(normal,d,center_xy,size_xy,thickness=.04):
    n=np.asarray(normal,float);length=np.linalg.norm(n)
    if length<1e-9:raise ValueError('Invalid support normal')
    n=n/length;d=float(d)/length
    if n[2]<0:n,d=-n,-d
    if n[2]<.95:raise ValueError('Support must be nearly horizontal')
    x=np.array([1.,0.,0.]);x-=n*np.dot(x,n);x/=np.linalg.norm(x)
    y=np.cross(n,x);rotation=np.column_stack([x,y,n])
    cx,cy=center_xy;top=np.array([cx,cy,-(n[0]*cx+n[1]*cy+d)/n[2]])
    if min(*size_xy,thickness)<=0:raise ValueError('Support dimensions must be positive')
    return top-n*thickness/2,rotation,np.array([size_xy[0]/2,size_xy[1]/2,thickness/2])


class SupportSurfaceScreen:
    def __init__(self,model,boxes,margin=.001,pregrasp_offset=.1):
        if not boxes:raise ValueError('Support geometry required')
        self.pads=PadPairScreen(model,margin=margin,pregrasp_offset=pregrasp_offset,closing_policy='estimated_width')
        self.boxes=boxes;self.margin=margin;self.offset=pregrasp_offset;self.cache={}

    def single(self,grasp,side):
        key=(side,np.asarray(grasp.pos).tobytes(),np.asarray(grasp.rot).tobytes(),float(grasp.width))
        if key in self.cache:return self.cache[key]
        states=self.pads._world(grasp,side)
        displacement=self.offset*grasp.rot[:,2]
        for pad in states[0]:
            start=(pad[0]-displacement,pad[1],pad[2])
            if any(swept_boxes(start,box,displacement,margin=self.margin) for box in self.boxes):
                result=dict(accepted=False,stage='support_open_approach');self.cache[key]=result;return result
        for i,state in enumerate(states):
            if any(swept_boxes(pad,box,margin=self.margin) for pad in state for box in self.boxes):
                result=dict(accepted=False,stage='support_closing_grid',theta=float(self.pads.angles[i]));self.cache[key]=result;return result
        result=dict(accepted=True,stage='support_clear_on_checked_geometry');self.cache[key]=result;return result

    def check(self,left,right):
        for side,grasp in (('left',left),('right',right)):
            result=self.single(grasp,side)
            if not result['accepted']:return dict(result,side=side)
        return dict(accepted=True,stage='support_clear_on_checked_geometry')
