import numpy as np


def calculate_motion(previous_velocity, current_velocity, dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid time difference.")

    previous_vx, previous_vy = previous_velocity
    current_vx, current_vy = current_velocity

    # Calculate acceleration along each axis.
    ax = (current_vx - previous_vx) / dt
    ay = (current_vy - previous_vy) / dt

    # Calculate speed and acceleration magnitudes.
    previous_speed = np.hypot(previous_vx, previous_vy)
    current_speed = np.hypot(current_vx, current_vy)
    acceleration = np.hypot(ax, ay)

    # Calculate the rate of change in speed.
    speed_change = (current_speed - previous_speed) / dt

    # Direction of movement in image coordinates.
    heading = None

    if current_speed > 0:
        heading = float(
            np.degrees(np.arctan2(current_vy, current_vx))
        )

    return {
        "speed_px_per_sec": float(current_speed),
        "acceleration_x_px_per_sec2": float(ax),
        "acceleration_y_px_per_sec2": float(ay),
        "acceleration_px_per_sec2": float(acceleration),
        "speed_change_px_per_sec2": float(speed_change),
        "heading_deg": heading
    }