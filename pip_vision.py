import cv2
import numpy as np

def analyze_pips_inventory(image_path):
    # 1. Load the image
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # 2. Preprocessing
    # Convert to grayscale
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    
    # 3. Define Region of Interest (ROI)
    # Assuming inventory is in the bottom 25% of the screen
    h, w = gray.shape
    roi_top = int(h * 0.75)
    roi_gray = gray[roi_top:h, 0:w]
    roi_color = original_img[roi_top:h, 0:w] # For visualization later
    
    # 4. Thresholding
    # Convert to binary (black and white) to make shapes stand out
    # Changed to simple binary threshold
    _, thresh = cv2.threshold(roi_gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 5. Find Tile Contours (The containers)
    # RETR_EXTERNAL gets only the outer boundaries (the tile shapes)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2. CHAIN_APPROX_SIMPLE)
    
    inventory = []
    
    print(f"Scanning bottom 25% of screen...")

    # Loop through found contours to identify valid tiles
    for i, contour in enumerate(contours):
        # Get bounding box of the tile
        x, y, cw, ch = cv2.boundingRect(contour)
        
        # Extract the individual ROI to count dots inside it
        tile_roi = thresh[y:y+ch, x:x+cw]
        
        # 6. Count Pips inside this tile
        # Use RETR_LIST to get all contours, we will filter by area
        tile_contours, _ = cv2.findContours(tile_roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        # Prepare to split counts (Top/Bottom or Left/Right)
        count_a = 0
        count_b = 0
        
        # Determine orientation (Vertical or Horizontal)
        is_vertical = ch > cw
        midpoint = ch // 2 if is_vertical else cw // 2

        for j, tc in enumerate(tile_contours):
            # Filter by area to remove noise and the tile box itself
            area = cv2.contourArea(tc)
            
            # Debug: Adjust these thresholds if pips are being ignored or noise is still counted
            if area < 10: # Ignore tiny noise dots
                continue
            if area > (cw * ch) * 0.25: # Ignore the outer border of the domino itself
                continue

            # Calculate centroid of the pip to determine position
            M = cv2.moments(tc)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                # Shift contour coordinates to match the main image for drawing
                shifted_contour = tc + (x, y)

                # Check which half the pip falls into
                if is_vertical:
                    if cY < midpoint:
                        count_a += 1 # Top
                        # Draw Red for Top
                        cv2.drawContours(roi_color, [shifted_contour], -1, (0, 0, 255), -1)
                    else:
                        count_b += 1 # Bottom
                        # Draw Blue for Bottom
                        cv2.drawContours(roi_color, [shifted_contour], -1, (255, 0, 0), -1)
                else:
                    if cX < midpoint:
                        count_a += 1 # Left
                        # Draw Red for Left
                        cv2.drawContours(roi_color, [shifted_contour], -1, (0, 0, 255), -1)
                    else:
                        count_b += 1 # Right
                        # Draw Blue for Right
                        cv2.drawContours(roi_color, [shifted_contour], -1, (255, 0, 0), -1)
        
        domino_value = (count_a, count_b)
        
        inventory.append({
            "id": i,
            "pips": domino_value,
            "position": (x, y)
        })
        
        # Draw visualization (Green box for tile, label with count)
        cv2.rectangle(roi_color, (x, y), (x + cw, y + ch), (0, 255, 0), 2)
        
        # Draw divider line for visual debug
        if is_vertical:
            cv2.line(roi_color, (x, y + midpoint), (x + cw, y + midpoint), (255, 255, 0), 1)
        else:
            cv2.line(roi_color, (x + midpoint, y), (x + midpoint, y + ch), (255, 255, 0), 1)

        label = f"{count_a}|{count_b}"
        cv2.putText(roi_color, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Sort inventory by X position so it reads Left -> Right
    inventory.sort(key=lambda k: k['position'][0])
    
    # Output results
    results = [item['pips'] for item in inventory]
    print(f"Detected Inventory: {results}")
    
    # Show the "Computer Vision" view
    cv2.imshow("Detected Inventory", roi_color)
    cv2.imshow("Binary Threshold (Debug)", thresh)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return results

if __name__ == "__main__":
    filename = input("Enter the screenshot filename (e.g., screenshot.png): ")
    analyze_pips_inventory(filename)
