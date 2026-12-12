"""Track pixels inside a caller-bound object mask using bidirectional optical flow."""
import cv2
import numpy as np


def track_target(before_rgb, after_rgb, mask):
    if before_rgb.shape != after_rgb.shape or mask.shape != before_rgb.shape[:2]:
        return {"status":"unknown","reason":"incompatible camera images"}
    before=cv2.cvtColor(before_rgb,cv2.COLOR_RGB2GRAY)
    after=cv2.cvtColor(after_rgb,cv2.COLOR_RGB2GRAY)
    eroded=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))
    points=cv2.goodFeaturesToTrack(before,100,.02,5,mask=eroded)
    if points is None or len(points)<8:
        return {"status":"unknown","reason":"insufficient object texture"}
    options=dict(winSize=(31,31),maxLevel=5,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.01))
    predicted,status,_=cv2.calcOpticalFlowPyrLK(before,after,points,None,**options)
    if predicted is None:
        return {"status":"unknown","reason":"forward flow missing"}
    returned,back_status,_=cv2.calcOpticalFlowPyrLK(after,before,predicted,None,**options)
    if returned is None:
        return {"status":"unknown","reason":"backward flow missing"}
    good=(status.ravel()>0)&(back_status.ravel()>0)&(np.linalg.norm(returned-points,axis=2).ravel()<1.5)
    source=points.reshape(-1,2)[good]
    dest=predicted.reshape(-1,2)[good]
    base=dict(features=len(points),consistent_features=len(source))
    if len(source)<8 or len(source)/len(points)<.5:
        return {**base,"status":"unknown","reason":"insufficient bidirectional correspondences"}
    matrix,inliers=cv2.estimateAffinePartial2D(source,dest,method=cv2.RANSAC,ransacReprojThreshold=2)
    if matrix is None or inliers is None or int(inliers.sum())<8:
        return {**base,"status":"unknown","reason":"object motion inconsistent"}
    kept=dest[inliers.ravel()>0]
    center=np.median(kept,axis=0)
    return {**base,"status":"candidate","point_rc":[int(round(center[1])),int(round(center[0]))],
            "inliers":int(inliers.sum()),"source_xy":source.tolist(),"destination_xy":dest.tolist(),
            "reason":"pixel correspondence candidate; semantic identity and occlusion still require validation"}


def match_target(before_rgb, after_rgb, mask):
    """Propose a target location using SIFT descriptors with mutual correspondence."""
    before=cv2.cvtColor(before_rgb,cv2.COLOR_RGB2GRAY)
    after=cv2.cvtColor(after_rgb,cv2.COLOR_RGB2GRAY)
    sift=cv2.SIFT_create()
    key_before,desc_before=sift.detectAndCompute(before,mask.astype(np.uint8)*255)
    key_after,desc_after=sift.detectAndCompute(after,None)
    if desc_before is None or desc_after is None or len(desc_after)<2:
        return {"status":"unknown","reason":"missing target descriptors"}
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    pairs=matcher.knnMatch(desc_before,desc_after,k=2)
    reverse=matcher.match(desc_after,desc_before)
    mutual={pair.queryIdx:pair.trainIdx for pair in reverse}
    good=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.7*pair[1].distance
          and mutual.get(pair[0].trainIdx)==pair[0].queryIdx]
    if len(good)<8:
        return {"status":"unknown","reason":"insufficient mutual descriptor matches","matches":len(good)}
    source=np.float32([key_before[p.queryIdx].pt for p in good])
    dest=np.float32([key_after[p.trainIdx].pt for p in good])
    matrix,inliers=cv2.estimateAffinePartial2D(source,dest,method=cv2.RANSAC,ransacReprojThreshold=2)
    if matrix is None or inliers is None or int(inliers.sum())<8:
        return {"status":"unknown","reason":"inconsistent descriptor geometry","matches":len(good)}
    point=np.median(dest[inliers.ravel()>0],axis=0)
    return {"status":"candidate","point_rc":[int(round(point[1])),int(round(point[0]))],
            "matches":len(good),"inliers":int(inliers.sum()),
            "reason":"descriptor correspondence candidate; semantic identity still requires validation"}
