import cv2
import numpy as np
import json
import os
from datetime import datetime
import argparse
import threading
import time
import platform
from collections import Counter

# Sound/Buzzer functionality
try:
    if platform.system() == "Windows":
        import winsound
        SOUND_AVAILABLE = True
    else:
        # For Linux/Mac, try to use system beep or pygame
        try:
            import pygame
            pygame.mixer.init()
            SOUND_AVAILABLE = True
        except ImportError:
            import subprocess
            SOUND_AVAILABLE = True  # Use system beep as fallback
except ImportError:
    SOUND_AVAILABLE = False

class EnhancedMissingPersonDetector:
    def __init__(self):
        # Initialize face and body detectors
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
        self.upper_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')
        
        # Check if cascade files loaded properly
        if self.face_cascade.empty():
            print("Warning: Face cascade not loaded properly")
        if self.body_cascade.empty():
            print("Warning: Body cascade not loaded properly") 
        if self.upper_body_cascade.empty():
            print("Warning: Upper body cascade not loaded properly")
        
        # IMPROVED: Much better color ranges for HSV detection
        self.color_ranges = {
            'red': [[(0, 100, 100), (10, 255, 255)], [(170, 100, 100), (180, 255, 255)]],
            'blue': [[(90, 80, 80), (130, 255, 255)]],
            'green': [[(35, 80, 80), (85, 255, 255)]],
            'yellow': [[(20, 100, 100), (35, 255, 255)]],
            'white': [[(0, 0, 200), (180, 25, 255)]],
            'black': [[(0, 0, 0), (180, 255, 80)]],
            'orange': [[(10, 100, 100), (25, 255, 255)]],
            'purple': [[(125, 80, 80), (155, 255, 255)]],
            'pink': [[(155, 80, 100), (170, 255, 255)]],
            'brown': [[(10, 100, 50), (20, 255, 150)]],
            'gray': [[(0, 0, 80), (180, 25, 200)]],
            'cyan': [[(85, 80, 80), (95, 255, 255)]],
            'magenta': [[(140, 80, 80), (160, 255, 255)]]
        }
        
        # Search criteria
        self.target_color = None
        self.target_age = None
        self.target_height = None
        self.target_gender = None
        self.search_active = False
        
        # Detection variables
        self.last_buzz_time = 0
        self.buzz_cooldown = 1.5  # Reduced cooldown for better responsiveness
        
        # IMPROVED: Detection thresholds
        self.min_detection_area = 800  # Lowered for better detection
        self.max_detection_overlap = 0.5
        
        # Initialize sound system
        self.init_sound_system()
        
        print("Available colors for detection:")
        for color in self.color_ranges.keys():
            print(f"  - {color}")
    
    def init_sound_system(self):
        """Initialize the sound/buzzer system"""
        self.sound_ready = False
        
        if not SOUND_AVAILABLE:
            print("Warning: Sound system not available")
            return
            
        try:
            if platform.system() == "Windows":
                self.sound_ready = True
                print("Sound system ready (Windows)")
            else:
                try:
                    pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
                    self.create_beep_sound()
                    self.sound_ready = True
                    print("Sound system ready (Pygame)")
                except:
                    self.sound_ready = True
                    print("Sound system ready (System beep)")
        except Exception as e:
            print(f"Warning: Could not initialize sound system: {e}")
            self.sound_ready = False
    
    def create_beep_sound(self):
        """Create a beep sound using pygame"""
        if not hasattr(self, 'beep_sound'):
            try:
                duration = 0.5
                sample_rate = 22050
                frames = int(duration * sample_rate)
                arr = np.zeros((frames, 2))
                
                for i in range(frames):
                    wave = 4096 * np.sin(2 * np.pi * 1000 * i / sample_rate)
                    arr[i][0] = wave
                    arr[i][1] = wave
                
                arr = arr.astype(np.int16)
                sound = pygame.sndarray.make_sound(arr)
                self.beep_sound = sound
            except Exception as e:
                print(f"Could not create beep sound: {e}")
                self.beep_sound = None
    
    def play_buzzer(self):
        """Play buzzer sound when person is detected - IMPROVED VERSION"""
        current_time = time.time()
        
        # Check cooldown
        if current_time - self.last_buzz_time < self.buzz_cooldown:
            return
            
        self.last_buzz_time = current_time
        
        # Always print to console
        print("🚨🔊 ALERT: TARGET PERSON DETECTED! 🔊🚨")
        
        if not self.sound_ready:
            return
            
        try:
            if platform.system() == "Windows":
                # Play sound in separate thread to not block
                def play_windows_beep():
                    try:
                        winsound.Beep(1000, 500)
                    except:
                        pass
                threading.Thread(target=play_windows_beep, daemon=True).start()
            else:
                try:
                    if hasattr(self, 'beep_sound') and self.beep_sound:
                        self.beep_sound.play()
                    else:
                        # Try system beep
                        subprocess.run(['echo', '-e', '\a'], check=False)
                except Exception as e:
                    print(f"Beep error: {e}")
                    
        except Exception as e:
            print(f"Sound error: {e}")
    
    def get_user_input(self):
        """Get search criteria from user interactively"""
        print("\n" + "="*60)
        print("ENHANCED MISSING PERSON DETECTION SYSTEM")
        print("="*60)
        
        # Get target color
        while True:
            print("\nAvailable colors:")
            colors = list(self.color_ranges.keys())
            for i, color in enumerate(colors, 1):
                print(f"{i:2d}. {color}")
            
            try:
                color_input = input("\nEnter color name or number (or 'any' for all colors): ").strip().lower()
                
                if color_input == 'any':
                    self.target_color = None
                    print("✓ Searching for any color")
                    break
                elif color_input.isdigit():
                    idx = int(color_input) - 1
                    if 0 <= idx < len(colors):
                        self.target_color = colors[idx]
                        print(f"✓ Searching for: {self.target_color}")
                        break
                    else:
                        print("Invalid number. Please try again.")
                elif color_input in colors:
                    self.target_color = color_input
                    print(f"✓ Searching for: {self.target_color}")
                    break
                else:
                    print("Invalid color. Please choose from the list above.")
            except ValueError:
                print("Invalid input. Please try again.")
        
        # Get target gender
        while True:
            print("\nGender categories:")
            print("1. male")
            print("2. female") 
            print("3. any")
            
            gender_input = input("Enter gender category (name or number): ").strip().lower()
            gender_map = {'1': 'male', '2': 'female', '3': 'any'}
            
            if gender_input in ['male', 'female']:
                self.target_gender = gender_input
                print(f"✓ Searching for gender: {self.target_gender}")
                break
            elif gender_input in gender_map:
                if gender_map[gender_input] == 'any':
                    self.target_gender = None
                    print("✓ Searching for any gender")
                else:
                    self.target_gender = gender_map[gender_input]
                    print(f"✓ Searching for gender: {self.target_gender}")
                break
            elif gender_input == 'any':
                self.target_gender = None
                print("✓ Searching for any gender")
                break
            else:
                print("Invalid gender category. Please try again.")
        
        # Get target age
        while True:
            print("\nAge categories:")
            print("1. child")
            print("2. young_adult") 
            print("3. adult")
            print("4. any")
            
            age_input = input("Enter age category (name or number): ").strip().lower()
            age_map = {'1': 'child', '2': 'young_adult', '3': 'adult', '4': 'any'}
            
            if age_input in ['child', 'young_adult', 'adult']:
                self.target_age = age_input
                print(f"✓ Searching for age: {self.target_age}")
                break
            elif age_input in age_map:
                if age_map[age_input] == 'any':
                    self.target_age = None
                    print("✓ Searching for any age")
                else:
                    self.target_age = age_map[age_input]
                    print(f"✓ Searching for age: {self.target_age}")
                break
            elif age_input == 'any':
                self.target_age = None
                print("✓ Searching for any age")
                break
            else:
                print("Invalid age category. Please try again.")
        
        # Get target height
        while True:
            print("\nHeight categories:")
            print("1. short")
            print("2. medium")
            print("3. tall")
            print("4. any")
            
            height_input = input("Enter height category (name or number): ").strip().lower()
            height_map = {'1': 'short', '2': 'medium', '3': 'tall', '4': 'any'}
            
            if height_input in ['short', 'medium', 'tall']:
                self.target_height = height_input
                print(f"✓ Searching for height: {self.target_height}")
                break
            elif height_input in height_map:
                if height_map[height_input] == 'any':
                    self.target_height = None
                    print("✓ Searching for any height")
                else:
                    self.target_height = height_map[height_input]
                    print(f"✓ Searching for height: {self.target_height}")
                break
            elif height_input == 'any':
                self.target_height = None
                print("✓ Searching for any height")
                break
            else:
                print("Invalid height category. Please try again.")
        
        self.search_active = True
        print(f"\n{'='*60}")
        print("✓ SEARCH CRITERIA ACTIVATED!")
        print(f"{'='*60}")
        print(f"  Color:  {self.target_color or 'any'}")
        print(f"  Gender: {self.target_gender or 'any'}")
        print(f"  Age:    {self.target_age or 'any'}")
        print(f"  Height: {self.target_height or 'any'}")
        print(f"{'='*60}")
        print("\nStarting detection... Press 'r' to reset, 'q' to quit")
    
    def detect_shirt_color(self, image, bbox):
        """IMPROVED: Better color detection using multiple regions and voting"""
        x, y, w, h = bbox
        
        # Use multiple regions for better accuracy
        regions = []
        
        # Region 1: Upper torso (chest area)
        chest_y = y + int(h * 0.2)
        chest_h = int(h * 0.3)
        if chest_y + chest_h <= image.shape[0] and chest_h > 0:
            regions.append(image[chest_y:chest_y + chest_h, x:x + w])
        
        # Region 2: Mid torso
        mid_y = y + int(h * 0.3)
        mid_h = int(h * 0.25)
        if mid_y + mid_h <= image.shape[0] and mid_h > 0:
            regions.append(image[mid_y:mid_y + mid_h, x:x + w])
        
        if not regions:
            return "unknown"
        
        detected_colors = []
        
        for region in regions:
            if region.size == 0:
                continue
                
            # Apply bilateral filter to reduce noise while preserving edges
            region = cv2.bilateralFilter(region, 9, 75, 75)
            
            # Convert to HSV
            hsv_region = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            
            color_scores = {}
            
            for color_name, ranges in self.color_ranges.items():
                total_mask = None
                
                for color_range in ranges:
                    mask = cv2.inRange(hsv_region, np.array(color_range[0]), np.array(color_range[1]))
                    if total_mask is None:
                        total_mask = mask
                    else:
                        total_mask = cv2.bitwise_or(total_mask, mask)
                
                # Clean up mask
                kernel = np.ones((5, 5), np.uint8)
                total_mask = cv2.morphologyEx(total_mask, cv2.MORPH_CLOSE, kernel)
                total_mask = cv2.morphologyEx(total_mask, cv2.MORPH_OPEN, kernel)
                
                color_percentage = (cv2.countNonZero(total_mask) / total_mask.size) * 100
                color_scores[color_name] = color_percentage
            
            # Get top color for this region
            dominant_color = max(color_scores, key=color_scores.get)
            max_percentage = color_scores[dominant_color]
            
            if max_percentage > 10:  # Lowered threshold
                detected_colors.append(dominant_color)
        
        if not detected_colors:
            return "unknown"
        
        # Use voting system - most common color wins
        color_counts = Counter(detected_colors)
        final_color = color_counts.most_common(1)[0][0]
        
        return final_color
    
    def estimate_gender(self, image, bbox, face_bbox=None):
        """IMPROVED: Better gender estimation using aspect ratios and body analysis"""
        x, y, w, h = bbox
        
        if h == 0 or w == 0:
            return "unknown"
        
        # Extract person region
        person_region = image[y:y+h, x:x+w]
        
        if person_region.size == 0:
            return "unknown"
        
        # Convert to grayscale
        gray_person = cv2.cvtColor(person_region, cv2.COLOR_BGR2GRAY)
        
        # Calculate aspect ratio (height/width)
        aspect_ratio = h / w
        
        # Analyze upper body (shoulders)
        upper_third = int(h * 0.33)
        upper_region = gray_person[0:upper_third, :]
        
        # Analyze lower body (hips)
        lower_start = int(h * 0.5)
        lower_region = gray_person[lower_start:, :]
        
        # Calculate width profiles
        upper_width_profile = np.sum(upper_region > 100, axis=0) if upper_region.size > 0 else np.array([])
        lower_width_profile = np.sum(lower_region > 100, axis=0) if lower_region.size > 0 else np.array([])
        
        # Gender scoring system
        gender_score = 0
        
        # Feature 1: Aspect ratio
        # Males tend to be wider in shoulders (lower aspect ratio in upper body)
        if aspect_ratio < 2.2:
            gender_score += 1.5  # More likely male
        elif aspect_ratio > 2.8:
            gender_score -= 1.5  # More likely female
        
        # Feature 2: Shoulder width vs hip width
        if len(upper_width_profile) > 0 and len(lower_width_profile) > 0:
            upper_max_width = np.max(upper_width_profile) if len(upper_width_profile) > 0 else 0
            lower_max_width = np.max(lower_width_profile) if len(lower_width_profile) > 0 else 0
            
            if lower_max_width > 0:
                width_ratio = upper_max_width / lower_max_width
                
                if width_ratio > 1.15:  # Broader shoulders
                    gender_score += 2
                elif width_ratio < 0.95:  # Broader hips
                    gender_score -= 2
        
        # Feature 3: Overall body width relative to height
        body_width_ratio = w / h
        if body_width_ratio > 0.48:  # Wider build
            gender_score += 1
        elif body_width_ratio < 0.38:  # Narrower build
            gender_score -= 1
        
        # Feature 4: Face size relative to body (if face detected)
        if face_bbox is not None:
            fx, fy, fw, fh = face_bbox
            face_body_ratio = fw / w if w > 0 else 0
            
            if face_body_ratio < 0.55:  # Smaller head relative to body
                gender_score += 0.5
            elif face_body_ratio > 0.7:  # Larger head relative to body
                gender_score -= 0.5
        
        # Make final decision with more lenient threshold
        if gender_score > 0.5:
            return "male"
        elif gender_score < -0.5:
            return "female"
        else:
            # Default to male for unknown (slight bias since detection often misses females)
            return "male" if gender_score >= 0 else "female"
    
    def estimate_age_from_face(self, face_region, body_height):
        """IMPROVED: Better age estimation combining face and body size"""
        if face_region.size == 0:
            return "unknown"
            
        gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        face_h, face_w = gray_face.shape
        
        # Feature 1: Skin texture analysis
        laplacian_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()
        
        # Feature 2: Face proportions
        face_ratio = face_w / face_h if face_h > 0 else 1
        
        # Feature 3: Face size
        face_area = face_h * face_w
        
        # Feature 4: Body height (children are shorter)
        # This helps distinguish children from adults
        
        age_score = 0
        
        # Texture analysis (smoother = younger)
        if laplacian_var < 400:
            age_score -= 2  # Very smooth = child
        elif laplacian_var < 800:
            age_score -= 1  # Smooth = young adult
        elif laplacian_var > 1500:
            age_score += 2  # Rough texture = adult
        
        # Face size analysis
        if face_area < 2000:
            age_score -= 2  # Small face = child
        elif face_area < 4000:
            age_score -= 1  # Medium face = young adult
        elif face_area > 6000:
            age_score += 1  # Large face = adult
        
        # Body height correlation
        if body_height < 150:
            age_score -= 2  # Short = likely child
        elif body_height < 250:
            age_score += 0  # Medium height
        else:
            age_score += 1  # Tall = likely adult
        
        # Final classification
        if age_score <= -2:
            return "child"
        elif age_score >= 2:
            return "adult"
        else:
            return "young_adult"
    
    def estimate_height(self, bbox, frame_height):
        """IMPROVED: Better height estimation with more granular thresholds"""
        x, y, w, h = bbox
        
        # Calculate relative height as percentage of frame
        relative_height = (h / frame_height) * 100
        
        # More nuanced thresholds
        if relative_height > 50:
            return "tall"
        elif relative_height > 30:
            return "medium"
        else:
            return "short"
    
    def is_valid_person_detection(self, bbox):
        """IMPROVED: Better validation for person detection"""
        x, y, w, h = bbox
        
        # Check minimum area
        area = w * h
        if area < self.min_detection_area:
            return False
        
        # Check aspect ratio (person should be taller than wide)
        aspect_ratio = h / w if w > 0 else 0
        if aspect_ratio < 1.0 or aspect_ratio > 5.0:  # More lenient range
            return False
        
        # Check minimum dimensions
        if w < 25 or h < 50:  # Lowered thresholds
            return False
            
        return True
    
    def detect_persons(self, frame):
        """IMPROVED: Better person detection with multiple methods"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        all_detections = []
        
        # Method 1: Full body detection
        try:
            bodies = self.body_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.05,  # More sensitive
                minNeighbors=3,    # Lower threshold
                minSize=(30, 60),
                maxSize=(400, 800),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            for body in bodies:
                if self.is_valid_person_detection(body):
                    all_detections.append(('body', body, 0.95))
        except Exception as e:
            print(f"Body detection error: {e}")
        
        # Method 2: Upper body detection with extension
        try:
            upper_bodies = self.upper_body_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(25, 30),
                maxSize=(250, 400),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            for upper_body in upper_bodies:
                x, y, w, h = upper_body
                # Extend to estimate full body
                extended_h = min(int(h * 2.5), frame.shape[0] - y)
                extended_body = (x, y, w, extended_h)
                if self.is_valid_person_detection(extended_body):
                    all_detections.append(('upper_body', extended_body, 0.75))
        except Exception as e:
            print(f"Upper body detection error: {e}")
        
        # Method 3: Face-based detection (extend from face)
        try:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(30, 30)
            )
            for face in faces:
                fx, fy, fw, fh = face
                # Estimate body from face
                estimated_body_w = int(fw * 2.5)
                estimated_body_h = int(fh * 6)
                estimated_x = max(0, fx - int(fw * 0.75))
                estimated_y = fy
                estimated_h = min(estimated_body_h, frame.shape[0] - estimated_y)
                
                estimated_body = (estimated_x, estimated_y, estimated_body_w, estimated_h)
                if self.is_valid_person_detection(estimated_body):
                    all_detections.append(('face_extended', estimated_body, 0.85))
        except Exception as e:
            print(f"Face detection error: {e}")
        
        # Remove overlapping detections
        unique_detections = self.remove_overlapping_detections(all_detections)
        
        detected_persons = []
        for detection_type, (x, y, w, h), confidence in unique_detections:
            person_features = {
                'bbox': (x, y, w, h),
                'detection_method': detection_type,
                'confidence': confidence,
                'shirt_color': 'unknown',
                'height': 'unknown',
                'position': f"({x + w//2}, {y + h//2})",
                'age': 'unknown',
                'gender': 'unknown',
                'has_face': False,
                'face_bbox': None
            }
            
            # Detect features
            try:
                # Shirt color detection
                person_features['shirt_color'] = self.detect_shirt_color(frame, (x, y, w, h))
                
                # Height estimation
                person_features['height'] = self.estimate_height((x, y, w, h), frame.shape[0])
                
                # Face detection for age estimation
                face_search_region = gray[y:y+int(h*0.35), x:x+w]
                if face_search_region.size > 0:
                    faces_in_person = self.face_cascade.detectMultiScale(
                        face_search_region,
                        scaleFactor=1.1,
                        minNeighbors=3,
                        minSize=(15, 15)
                    )
                    
                    if len(faces_in_person) > 0:
                        largest_face = max(faces_in_person, key=lambda f: f[2] * f[3])
                        fx, fy, fw, fh = largest_face
                        
                        global_fy = y + fy
                        global_fx = x + fx
                        
                        face_region = frame[global_fy:global_fy+fh, global_fx:global_fx+fw]
                        if face_region.size > 0:
                            person_features['age'] = self.estimate_age_from_face(face_region, h)
                            person_features['has_face'] = True
                            person_features['face_bbox'] = (fx, fy, fw, fh)
                
                # If no face detected, estimate age from body size
                if person_features['age'] == 'unknown':
                    if h < 200:
                        person_features['age'] = 'child'
                    elif h < 350:
                        person_features['age'] = 'young_adult'
                    else:
                        person_features['age'] = 'adult'
                
                # Gender estimation
                person_features['gender'] = self.estimate_gender(
                    frame, (x, y, w, h), person_features['face_bbox']
                )
                        
            except Exception as e:
                print(f"Feature detection error: {e}")
            
            detected_persons.append(person_features)
        
        return detected_persons
    
    def remove_overlapping_detections(self, detections):
        """Remove overlapping detections with improved IoU calculation"""
        if not detections:
            return []
        
        # Sort by confidence (highest first)
        detections.sort(key=lambda x: x[2], reverse=True)
        
        unique_detections = []
        
        for detection_type, bbox, confidence in detections:
            x1, y1, w1, h1 = bbox
            
            is_duplicate = False
            for existing_type, existing_bbox, existing_conf in unique_detections:
                x2, y2, w2, h2 = existing_bbox
                
                # Calculate IoU
                intersection_x1 = max(x1, x2)
                intersection_y1 = max(y1, y2)
                intersection_x2 = min(x1 + w1, x2 + w2)
                intersection_y2 = min(y1 + h1, y2 + h2)
                
                intersection_area = max(0, intersection_x2 - intersection_x1) * max(0, intersection_y2 - intersection_y1)
                
                area1 = w1 * h1
                area2 = w2 * h2
                union_area = area1 + area2 - intersection_area
                
                if union_area > 0:
                    iou = intersection_area / union_area
                    # Also check overlap percentage relative to smaller box
                    overlap_pct = intersection_area / min(area1, area2)
                    
                    if iou > self.max_detection_overlap or overlap_pct > 0.7:
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                unique_detections.append((detection_type, bbox, confidence))
        
        return unique_detections
    
    def check_match(self, person):
        """IMPROVED: More lenient matching with partial match support"""
        if not self.search_active:
            return False, 0
        
        score = 0
        max_score = 0
        criteria_count = 0
        
        # Count how many criteria are set
        if self.target_color:
            criteria_count += 1
        if self.target_gender:
            criteria_count += 1
        if self.target_age:
            criteria_count += 1
        if self.target_height:
            criteria_count += 1
        
        # Color matching (30 points)
        if self.target_color:
            max_score += 30
            detected_color = person['shirt_color'].lower()
            target_color = self.target_color.lower()
            
            if detected_color == target_color:
                score += 30
            elif detected_color != 'unknown':
                # Partial credit for color detection attempt
                score += 5
        
        # Gender matching (30 points)
        if self.target_gender:
            max_score += 30
            detected_gender = person['gender'].lower()
            target_gender = self.target_gender.lower()
            
            if detected_gender == target_gender:
                score += 30
            elif detected_gender != 'unknown':
                # Partial credit for gender detection attempt
                score += 5
        
        # Age matching (25 points)
        if self.target_age:
            max_score += 25
            detected_age = person['age'].lower()
            target_age = self.target_age.lower()
            
            if detected_age == target_age:
                score += 25
            elif detected_age != 'unknown':
                # Adjacent age categories get partial credit
                if (target_age == 'young_adult' and detected_age in ['child', 'adult']) or \
                   (target_age == 'child' and detected_age == 'young_adult') or \
                   (target_age == 'adult' and detected_age == 'young_adult'):
                    score += 10
                else:
                    score += 3
        
        # Height matching (15 points)
        if self.target_height:
            max_score += 15
            detected_height = person['height'].lower()
            target_height = self.target_height.lower()
            
            if detected_height == target_height:
                score += 15
            elif detected_height != 'unknown':
                # Adjacent height categories get partial credit
                if (target_height == 'medium' and detected_height in ['short', 'tall']) or \
                   (target_height == 'short' and detected_height == 'medium') or \
                   (target_height == 'tall' and detected_height == 'medium'):
                    score += 7
                else:
                    score += 2
        
        # If no criteria set, any detection is a match
        if max_score == 0:
            return True, 100
        
        match_percentage = (score / max_score * 100) if max_score > 0 else 0
        
        # IMPROVED: More lenient threshold
        # If 3+ criteria, need 50% match
        # If 2 criteria, need 55% match
        # If 1 criterion, need 70% match
        if criteria_count >= 3:
            threshold = 50
        elif criteria_count == 2:
            threshold = 55
        else:
            threshold = 70
        
        is_match = match_percentage >= threshold
        
        return is_match, match_percentage
    
    def draw_detections(self, frame, detected_persons):
        """Draw detection results with enhanced visualization"""
        result_frame = frame.copy()
        
        # Draw search criteria banner
        if self.search_active:
            # Create semi-transparent overlay for criteria
            overlay = result_frame.copy()
            cv2.rectangle(overlay, (0, 0), (result_frame.shape[1], 60), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, result_frame, 0.4, 0, result_frame)
            
            criteria_text = f"SEARCH: Color={self.target_color or 'ANY'} | Gender={self.target_gender or 'ANY'} | Age={self.target_age or 'ANY'} | Height={self.target_height or 'ANY'}"
            cv2.putText(result_frame, criteria_text, (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(result_frame, "Status: ACTIVE - Searching for target...", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        matches = 0
        
        for person in detected_persons:
            x, y, w, h = person['bbox']
            is_match, match_score = self.check_match(person)
            
            # Choose visualization based on match
            if is_match:
                color = (0, 0, 255)  # Red for matches
                thickness = 4
                matches += 1
                label_bg = (0, 0, 200)
            else:
                color = (0, 255, 0)  # Green for detections
                thickness = 2
                label_bg = (0, 150, 0)
            
            # Draw bounding box
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), color, thickness)
            
            # Draw corner markers for matches
            if is_match:
                corner_len = 20
                cv2.line(result_frame, (x, y), (x + corner_len, y), (255, 255, 0), 3)
                cv2.line(result_frame, (x, y), (x, y + corner_len), (255, 255, 0), 3)
                cv2.line(result_frame, (x + w, y), (x + w - corner_len, y), (255, 255, 0), 3)
                cv2.line(result_frame, (x + w, y), (x + w, y + corner_len), (255, 255, 0), 3)
                cv2.line(result_frame, (x, y + h), (x + corner_len, y + h), (255, 255, 0), 3)
                cv2.line(result_frame, (x, y + h), (x, y + h - corner_len), (255, 255, 0), 3)
                cv2.line(result_frame, (x + w, y + h), (x + w - corner_len, y + h), (255, 255, 0), 3)
                cv2.line(result_frame, (x + w, y + h), (x + w, y + h - corner_len), (255, 255, 0), 3)
            
            # Draw face box
            if person['has_face'] and person['face_bbox']:
                fx, fy, fw, fh = person['face_bbox']
                face_color = (255, 0, 255) if is_match else (255, 200, 0)
                cv2.rectangle(result_frame, (x + fx, y + fy), 
                            (x + fx + fw, y + fy + fh), face_color, 2)
            
            # Prepare information
            info_lines = []
            if is_match:
                info_lines.append(f">>> MATCH {match_score:.0f}% <<<")
            
            info_lines.extend([
                f"Color: {person['shirt_color']}",
                f"Gender: {person['gender']}",
                f"Age: {person['age']}",
                f"Height: {person['height']}"
            ])
            
            # Draw information with background
            start_y = max(20, y - len(info_lines) * 22 - 10)
            
            for i, line in enumerate(info_lines):
                text_y = start_y + i * 22
                
                # Choose colors
                if is_match and i == 0:
                    text_color = (255, 255, 255)
                    bg_color = (0, 0, 200)
                else:
                    text_color = (255, 255, 255)
                    bg_color = label_bg
                
                # Get text size
                (text_width, text_height), baseline = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                
                # Draw background
                cv2.rectangle(result_frame, 
                            (x, text_y - text_height - 4), 
                            (x + text_width + 8, text_y + baseline), 
                            bg_color, -1)
                
                # Draw text
                cv2.putText(result_frame, line, (x + 4, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
        
        # Draw statistics bar at bottom
        stats_bg = result_frame.copy()
        cv2.rectangle(stats_bg, (0, result_frame.shape[0] - 50), 
                     (result_frame.shape[1], result_frame.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(stats_bg, 0.7, result_frame, 0.3, 0, result_frame)
        
        stats_text = f"Detections: {len(detected_persons)} | Matches: {matches}"
        if matches > 0:
            stats_text += " | STATUS: TARGET FOUND! 🚨"
            stats_color = (0, 0, 255)
        else:
            stats_color = (255, 255, 255)
        
        cv2.putText(result_frame, stats_text, (10, result_frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, stats_color, 2)
        
        return result_frame, matches
    
    def run_detection(self, video_path=None):
        """Main detection loop"""
        # Initialize video capture
        if video_path is None or video_path == '0':
            cap = cv2.VideoCapture(0)
            print("Using webcam...")
        else:
            if not os.path.exists(video_path):
                print(f"Error: Video file '{video_path}' not found!")
                return
            cap = cv2.VideoCapture(video_path)
            print(f"Using video file: {video_path}")
        
        if not cap.isOpened():
            print("Error: Could not open video source")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height}, FPS: {fps:.2f}")
        if frame_count_total > 0:
            print(f"Total frames: {frame_count_total}")
        
        frame_count = 0
        total_matches = 0
        paused = False
        
        print("\n" + "="*60)
        print("CONTROLS")
        print("="*60)
        print("  r - Set/Reset search criteria")
        print("  s - Save current frame")
        print("  SPACE - Pause/Resume")
        print("  b - Test buzzer")
        print("  q - Quit")
        print("="*60)
        print("\nPress 'r' to set search criteria and start detection...")
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("\nEnd of video or failed to read frame")
                    break
                
                frame_count += 1
                
                # Resize if too large
                if frame.shape[0] > 720:
                    scale = 720 / frame.shape[0]
                    new_width = int(frame.shape[1] * scale)
                    frame = cv2.resize(frame, (new_width, 720))
                
                # Detect persons
                detected_persons = self.detect_persons(frame)
                
                # Draw results
                result_frame, matches = self.draw_detections(frame, detected_persons)
                
                # Handle matches
                if matches > 0 and self.search_active:
                    total_matches += matches
                    print(f"🚨 Frame {frame_count}: FOUND {matches} MATCHING PERSON(S)!")
                    self.play_buzzer()
                
                # Add frame info
                frame_info = f"Frame: {frame_count}"
                if frame_count_total > 0:
                    progress = (frame_count / frame_count_total) * 100
                    frame_info += f"/{frame_count_total} ({progress:.1f}%)"
                
                cv2.putText(result_frame, frame_info, (result_frame.shape[1] - 300, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display
                cv2.imshow('Enhanced Missing Person Detection', result_frame)
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('r'):
                print("\nPausing for search criteria input...")
                paused = True
                cv2.waitKey(100)
                self.get_user_input()
                paused = False
            elif key == ord('s'):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"detection_{frame_count}_{timestamp}.jpg"
                cv2.imwrite(filename, result_frame)
                print(f"Saved: {filename}")
            elif key == ord(' '):
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"\n{status}")
            elif key == ord('b'):
                print("\nTesting buzzer...")
                self.play_buzzer()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final summary
        print("\n" + "="*60)
        print("DETECTION SUMMARY")
        print("="*60)
        print(f"Total frames processed: {frame_count}")
        print(f"Total matches found: {total_matches}")
        if self.search_active:
            print(f"\nSearch Criteria:")
            print(f"  Color:  {self.target_color or 'any'}")
            print(f"  Gender: {self.target_gender or 'any'}")
            print(f"  Age:    {self.target_age or 'any'}")
            print(f"  Height: {self.target_height or 'any'}")
        print("="*60)

def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Missing Person Detection System v2.0'
    )
    parser.add_argument('--input', type=str, 
                       help='Input video file path (use 0 for webcam)')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("ENHANCED MISSING PERSON DETECTION SYSTEM v2.0")
    print("Featuring: Improved Algorithms & Accurate Detection")
    print("="*60 + "\n")
    
    # Create detector
    detector = EnhancedMissingPersonDetector()
    
    # Run detection
    detector.run_detection(args.input)

if __name__ == "__main__":
    main()