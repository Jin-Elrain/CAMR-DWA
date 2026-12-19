"""Stateful left/right waypoints built exclusively from current footprints."""
from collections import deque
import numpy as np
from RAP.geometry import footprint_clearance
from .safety import current_gaps

class LocalGuide:
    def __init__(self, config, policy):
        self.config,self.policy = config,policy
        self.reset()

    def reset(self):
        self.history = deque()
        self.route = []
        self.side = None
        self.blocker_id = None
        self.updated_at = -np.inf
        self.clear_since = None
        self.trigger_count = self.switch_count = self.failure_count = 0
        self.last_time = None

    def segment_gaps(self, a, b, observation):
        length = float(np.linalg.norm(np.asarray(b)-a))
        count = max(1,int(np.ceil(length/self.policy.guide_segment_spacing_m)))
        points = np.asarray(a)+np.linspace(0,1,count+1)[:,None]*(np.asarray(b)-a)
        error = length/count/2
        gaps = np.array([float(footprint_clearance(points,centre,yaw,kind,size,
                   self.config.robot_radius_m,self.config.pedestrian_radius_m).min())-error
                   for centre,yaw,kind,size in zip(observation.current_scene_xy,
                   observation.current_yaw_rad,observation.agent_type,observation.target_size_wlh)])
        x0,x1,y0,y1 = self.config.workspace
        # Workspace is convex: straight segment extrema are its endpoints.
        wall = float(np.minimum.reduce((points[[0,-1],0]-x0,x1-points[[0,-1],0],
                points[[0,-1],1]-y0,y1-points[[0,-1],1])).min())-self.config.robot_radius_m
        return gaps,wall

    def valid_route(self, start, route, observation):
        thresholds = np.full(len(observation.target_ids),self.config.safety_margin_m)
        initial = current_gaps(start,observation,self.config)
        if self.policy.margin_recovery:
            thresholds[(initial>1e-9)&(initial<self.config.safety_margin_m)] = 1e-9
        point = np.asarray(start)
        for next_point in route:
            gaps,wall = self.segment_gaps(point,next_point,observation)
            if wall<0 or np.any(gaps<thresholds): return False
            point = next_point
        return True

    def nominal_route(self, state, chain):
        """Acceleration-limited distance along a polyline; never an executed control."""
        times = np.linspace(0, self.config.horizon_s,
                            round(self.config.horizon_s/self.config.rollout_dt_s)+1)
        speed, accel, maximum = float(state[3]), self.config.linear_acceleration_m_s2, self.config.max_speed_m_s
        ramp = np.minimum(times, max(0., (maximum-speed)/accel))
        distance = speed*ramp + .5*accel*ramp*ramp + maximum*(times-ramp)
        lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
        accumulated = np.r_[0., np.cumsum(lengths)]
        # Repeated points must not create an ambiguous interpolation segment.
        keep = np.r_[True, np.diff(accumulated) > 1e-12]
        points = np.column_stack([np.interp(distance, accumulated[keep], chain[keep, dim]) for dim in range(2)])
        return points, times

    def update(self, state, goal, observation, risk_field=None, weights=None):
        now = observation.time_s
        if self.last_time is not None and now < self.last_time-1e-9: self.reset()
        self.last_time = now
        start,goal = np.asarray(state)[:2],np.asarray(goal)
        distance = float(np.linalg.norm(goal-start))
        if not self.history or now>self.history[-1][0]+1e-9:
            self.history.append((now,distance))
        while len(self.history)>1 and self.history[1][0]<=now-self.policy.guide_stall_window_s+1e-9:
            self.history.popleft()
        stalled = bool(self.history and now-self.history[0][0]>=self.policy.guide_stall_window_s-1e-9
                       and self.history[0][1]-distance<self.policy.guide_stall_progress_m)
        gaps,_ = self.segment_gaps(start,goal,observation)
        blocked = gaps < self.config.safety_margin_m
        if not blocked.any():
            if self.clear_since is None: self.clear_since=now
            if now-self.clear_since>=self.policy.guide_clear_release_s-1e-9:
                self.route=[]; self.side=None; self.blocker_id=None
        else: self.clear_since=None
        while self.route and np.linalg.norm(self.route[0]-start)<=self.policy.guide_reached_m:
            self.route.pop(0)
        route_valid = not self.route or self.valid_route(start,[*self.route,goal],observation)
        reason = "tracking" if self.route else "inactive"
        route_scores = []
        if distance>=self.policy.guide_goal_disable_m and (now-self.updated_at>=self.policy.guide_update_s-1e-9 or not route_valid):
            e = (goal-start)/distance
            projection = (observation.current_scene_xy-start)@e
            nearby = np.linalg.norm(observation.current_scene_xy-start,axis=1)<self.policy.guide_neighbor_m
            related = (blocked | (stalled & nearby & (gaps<self.policy.guide_line_clearance_m))) & (projection>0) & (projection<distance)
            ids = np.flatnonzero(related)
            if len(ids):
                index = min(ids,key=lambda j:(projection[j],str(observation.target_ids[j])))
                centre = observation.current_scene_xy[index]
                normal = np.array([-e[1],e[0]])
                if observation.agent_type[index]==1:
                    along=across=self.config.pedestrian_radius_m
                else:
                    yaw=observation.current_yaw_rad[index]
                    axis=np.array([np.cos(yaw),np.sin(yaw)])
                    lateral=np.array([-axis[1],axis[0]])
                    length,width=observation.target_size_wlh[index,[1,0]]/2
                    along=length*abs(axis@e)+width*abs(lateral@e)
                    across=length*abs(axis@normal)+width*abs(lateral@normal)
                extra=self.config.robot_radius_m+self.config.safety_margin_m+self.policy.guide_extra_margin_m
                candidates=[]
                for side,sign in (("left",1),("right",-1)):
                    entry=centre-e*(along+extra)+sign*normal*(across+extra)
                    exit=centre+e*(along+extra)+sign*normal*(across+extra)
                    route=[entry,exit]
                    # Skip an already reached entry, but never an unchecked segment.
                    if np.linalg.norm(entry-start)<=self.policy.guide_reached_m: route=[exit]
                    if not self.valid_route(start,[*route,goal],observation): continue
                    chain=np.vstack([start,*route,goal])
                    length=float(np.linalg.norm(np.diff(chain,axis=0),axis=1).sum())
                    switch = self.policy.guide_switch_penalty_m if self.side is not None and side!=self.side else 0.
                    cost = length + switch
                    if self.policy.prediction_risk_guide and risk_field is not None:
                        if weights is None: raise ValueError("Prediction guide requires frozen cost weights")
                        points, offsets = self.nominal_route(state, chain)
                        scored = risk_field.score_trajectories(points[None], offsets)
                        mean = float(scored["mean_risk"][0])
                        length_cost = weights.goal*length/(self.config.horizon_s*self.config.max_speed_m_s)
                        switch_cost = weights.goal*switch/(self.config.horizon_s*self.config.max_speed_m_s)
                        risk_cost = weights.risk*mean
                        cost = length_cost + switch_cost + risk_cost
                        route_scores.append(dict(side=side,length_m=length,mean_risk=mean,
                            length_cost=length_cost,switch_cost=switch_cost,risk_cost=risk_cost,total=cost,
                            nominal_scene_xy=points.tolist(),offsets_s=offsets.tolist(),route_scene_xy=[p.tolist() for p in route]))
                    candidates.append((cost,0 if side=="left" else 1,side,route))
                previous_side=self.side
                self.updated_at=now
                if candidates:
                    _,_,side,route=min(candidates,key=lambda x:(x[0],x[1]))
                    if not self.route: self.trigger_count+=1
                    if previous_side is not None and previous_side!=side: self.switch_count+=1
                    self.route=route; self.side=side; self.blocker_id=str(observation.target_ids[index])
                    reason="replanned"
                else:
                    self.route=[]; self.side=None; self.blocker_id=None
                    self.failure_count+=1; reason="no_valid_side"
            elif not route_valid:
                self.route=[]; self.side=None; self.blocker_id=None
                reason="invalidated"
                self.updated_at=now
        if distance<self.policy.guide_goal_disable_m:
            self.route=[]; self.side=None; self.blocker_id=None
        target=self.route[0] if self.route else goal
        info = {"active":bool(self.route),"side":self.side,"blocker_id":self.blocker_id,
           "subgoal_scene_xy":target.tolist(),"route_scene_xy":[p.tolist() for p in self.route],
           "reason":reason,"stalled":stalled,"trigger_count":self.trigger_count,
           "switch_count":self.switch_count,"failure_count":self.failure_count}
        if self.policy.prediction_risk_guide and risk_field is not None:
            info.update(selection="prediction_risk",route_scores=route_scores,
                        route_preview_is_executed_control=False)
        return target.copy(), info
