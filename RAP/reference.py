"""Independent audit formulas: edge-distance boxes and scalar-time interpolation."""
import math
import numpy as np

def clearance(points, centres, yaw, kind, size, robot_radius, pedestrian_radius):
    delta=np.asarray(points)-np.asarray(centres)
    if kind==1:
        return np.sqrt(np.sum(delta*delta,axis=-1))-robot_radius-pedestrian_radius
    cosine,sine=np.cos(yaw),np.sin(yaw)
    local=np.stack((cosine*delta[...,0]+sine*delta[...,1],
                    -sine*delta[...,0]+cosine*delta[...,1]),axis=-1)
    a,b=float(size[1])/2,float(size[0])/2
    corners=np.array([[-a,-b],[a,-b],[a,b],[-a,b]])
    best=np.full(local.shape[:-1],np.inf)
    for i in range(4):
        start,end=corners[i],corners[(i+1)%4]
        edge=end-start
        fraction=np.clip(((local-start)*edge).sum(axis=-1)/np.dot(edge,edge),0,1)
        nearest=start+fraction[...,None]*edge
        best=np.minimum(best,np.sqrt(((local-nearest)**2).sum(axis=-1)))
    inside=(np.abs(local[...,0])<=a)&(np.abs(local[...,1])<=b)
    return np.where(inside,-best,best)-robot_radius

def pose(state, command, times):
    times=np.asarray(times,float)
    v,w=command
    theta=state[2]+w*times
    if abs(w)<1e-10:
        x=state[0]+v*times*math.cos(state[2])
        y=state[1]+v*times*math.sin(state[2])
    else:
        x=state[0]+v/w*(np.sin(theta)-math.sin(state[2]))
        y=state[1]+v/w*(math.cos(state[2])-np.cos(theta))
    return np.stack((x,y,(theta+np.pi)%(2*np.pi)-np.pi),axis=-1)

def risk(points, offsets, prediction, current, yaw, kinds, sizes, radius, config, method, age=0):
    points=np.asarray(points,float)
    times=np.broadcast_to(offsets,points.shape[:-1]).reshape(-1)+age
    flat=points.reshape(-1,2)
    no_event=np.ones(len(flat))
    forecast=np.asarray(prediction["trajectories_scene_xy"])
    probabilities=np.asarray(prediction["mode_probabilities"])
    stamps=np.r_[0,prediction["future_offsets_s"]]
    for n in range(len(current)):
        modes=[int(probabilities[n].argmax())] if method=="top1" else range(6) if method=="multimodal" else [0]
        aggregate=np.zeros(len(flat))
        for m in modes:
            path=np.vstack([current[n],forecast[n,m]]) if method!="current" else np.broadcast_to(current[n],(len(stamps),2))
            angle=[float(yaw[n])]
            for step in range(1,len(path)):
                displacement=path[step]-path[step-1]
                angle.append(float(np.arctan2(displacement[1],displacement[0])) if np.linalg.norm(displacement)>1e-6 else angle[-1])
            centre=np.column_stack([np.interp(times,stamps,path[:,coordinate]) for coordinate in (0,1)])
            orientation=np.interp(times,stamps,np.unwrap(angle))
            gap=clearance(flat,centre,orientation,int(kinds[n]),sizes[n],radius,config.pedestrian_radius_m)
            width=config.buffer_base_m+config.buffer_growth_m_per_s*times
            mode_value=np.exp(-np.maximum(gap,0)**2/(2*width**2))
            aggregate+=mode_value*(probabilities[n,m] if method=="multimodal" else 1)
        no_event*=1-aggregate
    return np.clip(1-no_event,0,1).reshape(points.shape[:-1])
