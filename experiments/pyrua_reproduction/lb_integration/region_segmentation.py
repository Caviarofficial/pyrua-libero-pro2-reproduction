"""Run native segmentation on a public-depth candidate region without moving the robot."""
import base64
import io
import numpy as np
from PIL import Image


def segment_region(rgb, region, query, segment, *, min_pixels=64, margin=16):
    rows,cols=np.nonzero(region)
    if len(rows)<min_pixels:
        return {"found":False,"reason":"insufficient visible candidate surface","crop":None},None
    height,width=rgb.shape[:2]
    top=max(0,int(rows.min())-margin)
    left=max(0,int(cols.min())-margin)
    bottom=min(height,int(rows.max())+margin+1)
    right=min(width,int(cols.max())+margin+1)
    buffer=io.BytesIO()
    Image.fromarray(rgb[top:bottom,left:right]).save(buffer,format="PNG")
    result=segment(base64.b64encode(buffer.getvalue()).decode(),text_prompt=query,min_score=.2)
    metadata={k:v for k,v in result.items() if k!="mask_png_base64"}
    metadata["crop"]=[top,left,bottom,right]
    metadata["identity_verified"]=False
    if not result.get("mask_png_base64"):
        return metadata,None
    local=np.array(Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"]))))>0
    if local.shape!=(bottom-top,right-left):
        return {**metadata,"found":False,"reason":"mask geometry mismatch"},None
    mask=np.zeros((height,width),dtype=bool)
    mask[top:bottom,left:right]=local
    metadata["region_overlap"]=float(np.count_nonzero(mask&region)/max(np.count_nonzero(mask),1))
    return metadata,mask
