def decide_driver_state(emotion, behavior):

    if behavior == "ABNORMAL":
        return {
            "driver_status": "IMPAIRED",
            "vehicle_action": "⚠️ SLOW DOWN VEHICLE"
        }
    else:
        return {
            "driver_status": "SAFE",
            "vehicle_action": "Normal Driving"
        }
