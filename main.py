import cv2  # Import OpenCV library
import mediapipe as mp  # Import MediaPipe library
import time
import numpy as np # Import NumPy library
import winsound # Native Windows sound module (Windows only)

# ----------------------------------------------------
# 1. SETUP: Initialize MediaPipe Tools
# These utility objects are initialized once for efficiency.
# ----------------------------------------------------
# Drawing utilities: Used to draw the lines and dots on the screen.
mp_drawing = mp.solutions.drawing_utils
# Pose module: Contains the pre-trained AI model we will use.
mp_pose = mp.solutions.pose 
# Set the title of the window for the X-button check
WINDOW_TITLE = 'ErgoGuard - Posture Monitor'


# Utility function to calculate the angle between three points (landmarks)
def calculate_angle(a, b, c):
    """
    Calculates the angle between three points (a, b, c) in radians and converts to degrees.
    Point 'b' is the pivot point (the vertex of the angle).
    """
    # Convert points to NumPy arrays for vector math
    a = np.array(a) # First point (e.g., Hip)
    b = np.array(b) # Middle/Pivot point (e.g., Shoulder)
    c = np.array(c) # End point (e.g., Nose)
    
    # Create vectors BA and BC. This centers the calculation on the pivot point B.
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    
    # Normalize the angle to be between -pi and pi
    angle = np.abs(radians*180.0/np.pi)
    
    # Ensure the angle is the acute one (always < 180 degrees)
    if angle > 180.0:
        angle = 360 - angle
        
    return angle


# This function contains the brain of the Ergoguard, with 3D logic (Z-axis) and simplified messages.
def process_posture_frame(frame, results, mp_pose, mp_drawing,
                          is_bad_posture, alert_on, bad_posture_start_time, 
                          alert_duration_threshold, alert_threshold):
    
    # 1. Default variables 
    posture_status = "GOOD POSTURE" # Simplified Status Text
    color = (0, 255, 0) # Green
    posture_angle = 0.0 
    
    # --- Internal Threshold Definition (for the Z-axis) ---
    # A smaller Z value means closer to the camera (protrusion).
    Z_PROTRUSION_THRESHOLD = -0.25 
    
    # 2. The robust detection and calculation block
    try:
        landmarks = results.pose_landmarks.landmark
        
        # --- A. Extract Landmarks (Left side for simplicity) ---
        shoulder_lm = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        ear_lm = landmarks[mp_pose.PoseLandmark.LEFT_EAR.value]
        
        # 1. Coordinates for the 2D Angle (X, Y)
        shoulder = [shoulder_lm.x, shoulder_lm.y]
        ear = [ear_lm.x, ear_lm.y]
        vertical_anchor = [shoulder[0], shoulder[1] + 0.5] 
        
        # 2. Coordinates for the 3D Depth Check (Z)
        shoulder_z = shoulder_lm.z
        ear_z = ear_lm.z
        
        # Calculate the Angle 
        posture_angle = calculate_angle(ear, shoulder, vertical_anchor)
        
        # Calculate Z-Difference for Protrusion: Will be negative when leaning forward
        z_diff = ear_z - shoulder_z 
        
        # --- B. Temporal Logic (Uses dynamic threshold) ---
        threshold = alert_threshold 
        
        # COMBINED BAD POSTURE CHECK (Angle OR Z-Protrusion)
        is_angle_bad = posture_angle < threshold
        is_z_bad = z_diff < Z_PROTRUSION_THRESHOLD
        
        if is_angle_bad or is_z_bad:
            # 1. Posture is currently BAD (or borderline)
            if not is_bad_posture:
                bad_posture_start_time = time.time() # Start the timer
                is_bad_posture = True
                
            time_elapsed = time.time() - bad_posture_start_time
            
            # --- Determine the reason for the bad posture (SIMPLIFIED REASONS) ---
            if is_angle_bad and is_z_bad:
                 reason = "Angle & Distance"
            elif is_angle_bad:
                 reason = "Neck Angle"
            else: # is_z_bad
                 reason = "Too Close" # Z-Protrusion simplified
            
            if time_elapsed >= alert_duration_threshold:
                # A. PERSISTENT ALERT (Red status)
                # SIMPLIFIED RED MESSAGE
                posture_status = "ALERT! ADJUST POSTURE NOW"
                color = (0, 0, 255) 
                alert_on = True 
            else:
                # B. WARNING STATE (Counting, Yellow status)
                time_left = alert_duration_threshold - int(time_elapsed)
                # SIMPLIFIED YELLOW MESSAGE
                posture_status = f"ATTENTION: {reason}. Fix in {time_left}s"
                color = (0, 255, 255) 
                alert_on = False
                
        else:
            # 2. Posture is currently GOOD
            posture_status = "GOOD POSTURE"
            color = (0, 255, 0) 
            is_bad_posture = False 
            alert_on = False
            
        # --- C. Drawing the Status Text on the Frame (SIMPLIFIED TOP LINE) ---
        # Show only the Angle, as Z is technical
        cv2.putText(frame, f'Angle: {int(posture_angle)} degrees', 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.putText(frame, posture_status, 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        
    except Exception as e:
        # Fallback text if detection fails
        cv2.putText(frame, "Detection Failed - Ensure Visibility", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        is_bad_posture = False
        alert_on = False
        posture_angle = 0.0 
        
    # 3. Return the modified flags (necessary for the main loop) and the current angle
    return is_bad_posture, alert_on, bad_posture_start_time, posture_angle


def reproduce_alert_sound():
    # Play a simple BEEP tone: frequency=1000 Hz, duration=200 ms
    # SND_ASYNC (non-blocking) ensures the video stream continues.
    try:
        winsound.Beep(1000, 200) 
        # winsound.PlaySound("SystemExclamation", winsound.SND_ASYNC) # Alternative: Play a Windows System Sound
    except Exception as e:
        # Fails if volume is too low or system error occurs
        print(f"Error playing system sound: {e}")

def main():
    # 1. Access the Webcam
    cap = cv2.VideoCapture(0) # Initialize the webcam

    # Safety check: verify if the camera opened successfully
    if not cap.isOpened():
        print("Error: Could not access the camera.")
        return

    print("Camera initialized.")
    # ----------------------------------------------------
    # 2. AI CONTEXT: The 'with' block for the Pose model
    # ----------------------------------------------------
    with mp_pose.Pose(
        min_detection_confidence=0.5, # Minimum confidence score to detect a person
        min_tracking_confidence=0.5) as pose: # Minimum confidence to keep tracking

        # State variables for the alert timer 
        bad_posture_start_time = 0.0 
        alert_duration_threshold = 5 # Alert after 5 seconds of continuous bad posture
        is_bad_posture = False      
        alert_on = False            
        
        # Calibration Smoothing Variables 
        angle_history = []          # List to store recent angles
        history_size = 30           # Number of frames to average (1 second approx. at 30 FPS)
        
        # Dynamic Calibration Variables 
        alert_threshold_ref = 160.0 # The initial default minimum threshold
        calibration_margin = 5.0    # Margin of error (e.g., 5 degrees tolerance before alert)
        current_posture_angle = 0.0 # Stores the angle calculated in the last frame

        while cap.isOpened():
            success, frame = cap.read() # Read a frame from the webcam

            if not success:
                print("Ignoring empty camera frame.")
                time.sleep(0.1)
                continue
            
            # --- PRE-PROCESSING ---
            frame.flags.writeable = False 
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # --- AI PROCESSING ---
            results = pose.process(frame) # Run the AI model!
            
            # --- POST-PROCESSING ---
            frame.flags.writeable = True 
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) 
            
            # 4. POSTURE CALCULATION 
            is_bad_posture, alert_on, bad_posture_start_time, current_posture_angle = process_posture_frame(
                frame, results, mp_pose, mp_drawing,
                is_bad_posture, alert_on, bad_posture_start_time, alert_duration_threshold,
                alert_threshold_ref
            )
            # --- ANGLE SMOOTHING LOGIC ---
            if current_posture_angle > 0: 
                angle_history.append(current_posture_angle)
                if len(angle_history) > history_size:
                    angle_history.pop(0) # Remove the oldest element

            # 5. AUDIO ALERT CHECK
            if alert_on:
                reproduce_alert_sound()

            # 6. DRAWING THE SKELETON
            mp_drawing.draw_landmarks(
                frame, 
                results.pose_landmarks, 
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2) 
            )

            # ----------------------------------------------------
            # 7. ADD CALIBRATION TEXT (SIMPLIFIED FOR USER)
            # ----------------------------------------------------
            
            # 7a. Calculate the STABLE AVERAGE angle for display
            if len(angle_history) >= history_size:
                stable_avg_angle = np.mean(angle_history)
                display_color = (0, 255, 255) # Yellow: Ready
            else:
                stable_avg_angle = 0.0 
                display_color = (255, 255, 255) # White: Still filling history

            # Calculate the resulting reference angle (Ideal Posture)
            calibrated_ref_angle = stable_avg_angle + calibration_margin
            
            # SIMPLIFIED DISPLAY: Show only the necessary information
            # Line 1: Posture Reference (The ideal posture angle)
            cv2.putText(frame, f'Posture Ref: {int(calibrated_ref_angle)} degrees', 
                        (10, frame.shape[0] - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, display_color, 2, cv2.LINE_AA)
            # Line 2: Instruction
            cv2.putText(frame, f'Press [C] to CALIBRATE', 
                        (10, frame.shape[0] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
            # 7. Display and Exit Checks
            cv2.imshow(WINDOW_TITLE, frame)
            
            
            key = cv2.waitKey(1)# 1ms delay for key press
           # --- Check for 'c' key press for Calibration ---
            if key & 0xFF == ord('c'):
                # Calibration logic: Use the AVERAGE of the recent angles for stability
                if len(angle_history) > 0: 
                    stable_avg_angle = np.mean(angle_history)
                    new_threshold = stable_avg_angle - calibration_margin
                    alert_threshold_ref = max(140.0, new_threshold) 
                    
                    print(f"CALIBRATION SUCCESSFUL: New threshold set to {alert_threshold_ref:.1f} degrees (from Avg Angle {stable_avg_angle:.1f}).")
                    
                    # Optional: Add a temporary screen message for successful calibration
                    cv2.putText(frame, "CALIBRATION SAVED!", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3, cv2.LINE_AA)
                    
                else:
                    print("CALIBRATION FAILED: Angle history is empty.")


            # 8. Window Check
          
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1: # Check if window is closed
                break

    # 9. Resource Cleanup
    cap.release()
    cv2.destroyAllWindows()

# Standard boilerplate to run the main function
if __name__ == "__main__":
    main()