"""Fresh RGB-D localization with no access to simulator cube truth."""
import numpy as np

from geometry import intrinsics, depth_to_cloud
from localization import segment_cube, estimate_centers
from scene import CAMERA, HEIGHT, WIDTH, capture_rgbd


def observe(model,data,renderer,options,method):
    if method not in ("bbox","top_mean"):
        raise ValueError("Unknown localization method")
    rgb,depth=capture_rgbd(renderer,data,options)
    cam=model.camera(CAMERA).id
    K=intrinsics(WIDTH,HEIGHT,model.cam_fovy[cam])
    near=model.vis.map.znear*model.stat.extent
    far=model.vis.map.zfar*model.stat.extent
    valid=np.isfinite(depth)&(depth>=near)&(depth<.999*far)
    cloud,pixels=depth_to_cloud(rgb,depth,valid,K,data.cam_xpos[cam],data.cam_xmat[cam].reshape(3,3))
    cube,mask=segment_cube(cloud)
    centers,top=estimate_centers(cube)
    image_mask=np.zeros(depth.shape,dtype=bool)
    uv=pixels[mask]
    image_mask[uv[:,1],uv[:,0]]=True
    return centers[method],rgb,image_mask,len(cube),len(top)
