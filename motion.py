import numpy as np


def calculate_heading(vx, vy, min_speed=5.0):
    speed = np.hypot(vx, vy)

    if speed < min_speed:
        return None

    return float(np.degrees(np.arctan2(vy, vx)))


def calculate_angle_difference(previous_heading, current_heading):
    if previous_heading is None or current_heading is None:
        return None

    return (current_heading - previous_heading + 180) % 360 - 180


def calculate_motion(previous_velocity, current_velocity, dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid time difference.")

    previous_vx, previous_vy = previous_velocity
    current_vx, current_vy = current_velocity

    previous_speed = np.hypot(previous_vx, previous_vy)
    current_speed = np.hypot(current_vx, current_vy)

    ax = (current_vx - previous_vx) / dt
    ay = (current_vy - previous_vy) / dt

    acceleration = np.hypot(ax, ay)
    speed_change = (current_speed - previous_speed) / dt

    previous_heading = calculate_heading(previous_vx, previous_vy)
    current_heading = calculate_heading(current_vx, current_vy)

    heading_change = calculate_angle_difference(
        previous_heading,
        current_heading
    )

    angular_rate = None

    if heading_change is not None:
        angular_rate = heading_change / dt

    return {
        "speed_px_per_sec": float(current_speed),
        "acceleration_x_px_per_sec2": float(ax),
        "acceleration_y_px_per_sec2": float(ay),
        "acceleration_px_per_sec2": float(acceleration),
        "speed_change_px_per_sec2": float(speed_change),
        "heading_deg": current_heading,
        "heading_change_deg": heading_change,
        "angular_rate_deg_per_sec": angular_rate
    }

def classify_motion(
    motion,
    stationary_threshold=5.0,
    acceleration_threshold=20.0,
    turning_threshold=15.0
):
    speed = motion["speed_px_per_sec"]
    speed_change = motion["speed_change_px_per_sec2"]
    angular_rate = motion["angular_rate_deg_per_sec"]

    if speed < stationary_threshold:
        movement = "stationary"
    elif angular_rate is None:
        movement = "unknown"
    elif abs(angular_rate) > turning_threshold:
        movement = "turning"
    else:
        movement = "straight"

    if speed_change > acceleration_threshold:
        speed_trend = "accelerating"
    elif speed_change < -acceleration_threshold:
        speed_trend = "decelerating"
    else:
        speed_trend = "steady"

    return {
        "movement": movement,
        "speed_trend": speed_trend
    }