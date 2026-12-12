"""Project public camera-frame world points into the matching high-resolution image."""
import numpy as np


def project_world(points, metadata, image_shape):
    points=np.asarray(points,dtype=float)
    if points.shape[-1]!=3:
        raise ValueError("World points must have three coordinates")
    height,width=image_shape[:2]
    intrinsic=np.asarray(metadata["intrinsic_K"],dtype=float).copy()
    intrinsic[0]*=width/metadata["width"]
    intrinsic[1]*=height/metadata["height"]
    transform=np.linalg.inv(np.asarray(metadata["extrinsic_cam2world"],dtype=float))
    camera=points@transform[:3,:3].T+transform[:3,3]
    projected=camera@intrinsic.T
    valid=np.isfinite(camera).all(axis=-1)&(camera[...,2]>0)
    with np.errstate(divide="ignore",invalid="ignore"):
        cols=projected[...,0]/projected[...,2]
        rows=projected[...,1]/projected[...,2]
    return np.stack([rows,cols],axis=-1),valid


def candidate_regions(world_map, source_center, eef_position, *, radius_m=.08):
    """Return public-depth neighborhoods for an old source and current hand.

    Neighborhood membership proposes where to look. It carries no target identity.
    """
    world=np.asarray(world_map,dtype=float)
    source=np.asarray(source_center,dtype=float)
    hand=np.asarray(eef_position,dtype=float)
    if radius_m<=0 or not np.isfinite(radius_m):
        raise ValueError("Search radius must be positive and finite")
    if source.shape!=(3,) or hand.shape!=(3,) or not np.isfinite([source,hand]).all():
        raise ValueError("Candidate centers must be finite three-dimensional points")
    valid=np.isfinite(world).all(axis=-1)
    return {
        "source":valid&(np.linalg.norm(world-source,axis=-1)<=radius_m),
        "hand":valid&(np.linalg.norm(world-hand,axis=-1)<=radius_m),
    }
