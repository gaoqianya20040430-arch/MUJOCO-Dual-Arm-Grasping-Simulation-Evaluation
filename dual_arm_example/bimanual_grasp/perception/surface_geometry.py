"""Multi-scale observed-cloud descriptors for geometric analysis and learned grasp ranking.

These are measured PCA features, not semantic labels or pretrained embeddings.
No ground-truth mesh, contact label, or simulator state is used.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def multiscale_geometry(points, normals, scales=(16,32,64)):
    points, normals = np.asarray(points,float), np.asarray(normals,float)
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape or len(points)<3:
        raise ValueError('Expected at least three finite points/normals with shape (N,3)')
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError('Geometry descriptors require finite inputs')
    tree=cKDTree(points)
    features=[];names=[]
    for scale in scales:
        k=min(scale,len(points))
        distances,ids=tree.query(points,k=k)
        neighbours=points[ids]
        centered=neighbours-neighbours.mean(axis=1,keepdims=True)
        covariance=np.einsum('nki,nkj->nij',centered,centered)/k
        eigen=np.maximum(np.linalg.eigvalsh(covariance),0)[:,::-1]
        e1,e2,e3=eigen.T
        denom=np.maximum(e1,1e-15)
        coherence=np.linalg.norm(normals[ids].mean(axis=1),axis=1)
        values=np.column_stack([(e1-e2)/denom,(e2-e3)/denom,e3/denom,
                                e3/np.maximum(eigen.sum(axis=1),1e-15),coherence,distances[:,-1]])
        features.append(values)
        names.extend(f'k{scale}_{name}' for name in
                     ('linearity','planarity','scattering','surface_variation','normal_coherence','radius_m'))
    return np.hstack(features).astype(np.float32),names


def pair_geometry_features(points,normals,descriptors,left_p,left_R,right_p,right_R):
    """Fixed-size features from a candidate and observed local surfaces; excludes candidate ID/label."""
    lo,hi=points.min(0),points.max(0)
    center=points.mean(0);extent=hi-lo
    tree=cKDTree(points)
    features=list(extent)+[float(np.linalg.norm(left_p-right_p)),float(left_R[:,2]@right_R[:,2])]
    for p,R in ((left_p,left_R),(right_p,right_R)):
        distance,ids=tree.query(p,k=min(32,len(points)))
        # Pool multi-scale local geometry, plus metric gravity/approach/jaw context.
        features.extend(descriptors[ids].mean(0))
        features.extend((p-center)/np.maximum(extent,.001))
        features.extend([p[2]-lo[2],float(distance[0]),float(distance[-1])])
        features.extend(R[:,2]);features.extend(R[:,1])
        features.append(abs(float(normals[ids].mean(0)@R[:,2])))
    return np.asarray(features,dtype=np.float32)
