"""Current v2 reports; explicit reporting_v1 retains historical tooling."""
import argparse
from pathlib import Path
from Trajectory.v2.reporting import generate_run_output, plot_selection, compare
from Trajectory.v2.contract import REPORT_ROOT
SELECTION_PATH = REPORT_ROOT / "plot_selection_internal_val.json"

def selection_for(dataset):
    import json
    from Trajectory.common.artifacts import write_json
    import numpy as np
    records=[]
    for i in plot_selection(dataset):
        kind=int(dataset.inputs["agent_type"][i])
        moving=bool(np.linalg.norm(dataset.inputs["target_history_xy"][i,-1]-dataset.inputs["target_history_xy"][i,0])>=.75)
        records.append({"sample_id":str(dataset.sample_id[i]),"scene_name":str(dataset.scene_name[i]),
                        "agent_type":kind,"moving":moving,
                        "group":f"{'vehicle' if kind==0 else 'pedestrian'}_{'moving' if moving else 'stationary'}"})
    value={"seed":20260801,"split":dataset.split,"sample_ids_sha256":dataset.sample_ids_sha256,
           "rule":"two_per_class_and_motion_state_where_available_no_prediction_selection","samples":records}
    if SELECTION_PATH.exists() and json.loads(SELECTION_PATH.read_text()) != value:
        raise ValueError("V2 plot selection changed")
    write_json(SELECTION_PATH,value)
    return value

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    print(generate_run_output(parser.parse_args().run))
